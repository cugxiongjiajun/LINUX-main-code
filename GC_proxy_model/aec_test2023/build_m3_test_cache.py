#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_m3_test_cache.py

把 05_geoschem_dataset.py 所使用的逐日 GEOS-Chem NetCDF 数据预转换为
NumPy .npy memmap 缓存。缓存保存原始 float32 数值，不改变单位、变量顺序、
归一化统计或训练标签定义。

设计原则
--------
1. state 按唯一 (file, time_index) 去重；相邻 t->t+1 样本共享状态切片。
2. met3d/met2d 按输入时刻去重。
3. emission3d/emission2d 按 HEMCO (file, time_index) 去重，避免月排放逐小时重复。
4. 样本到缓存切片的映射写入 samples.csv。
5. 大数组使用 np.lib.format.open_memmap 逐切片写入，不要求一次装入内存。
6. 缓存保持 raw float32；归一化仍由 02 的训练集 NPZ 在 05c 中完成。
7. manifest.json 记录文件哈希、变量顺序、网格、形状和构建参数。

本版用于 v5 AEC 独立测试。state 只保留索引及 schema，便于
16_build_aec_cache.py 对齐同一时刻的 AEC。3D forcing 只保存前 37 层；
归一化元数据仍保留原始层数，供 v5 从原训练统计中取对应 37 层。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import logging
import math
import os
import shutil
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import netCDF4 as nc
import numpy as np


CACHE_FORMAT_VERSION = "geoschem_memmap_cache_v1"
GROUP_ORDER = (
    "state",
    "met3d",
    "met2d",
    "emission3d",
    "emission2d",
)
MODE_GROUPS: Mapping[str, Tuple[str, ...]] = {
    "m1": ("state",),
    "m2": ("state", "met3d", "met2d"),
    "m3": ("state", "met3d", "met2d", "emission3d", "emission2d"),
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def import_python_module(path: Path, module_name: str):
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Python 脚本不存在：{path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法导入：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def human_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    number = float(value)
    for unit in units:
        if number < 1024.0 or unit == units[-1]:
            return f"{number:.2f} {unit}"
        number /= 1024.0
    return f"{number:.2f} TiB"


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    temp.replace(path)


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("不能为负")
    return number


def ref_key(path: Path, time_index: int) -> Tuple[str, int]:
    return (str(path.resolve()), int(time_index))


def add_unique(
    mapping: "OrderedDict[Tuple[str, int], int]",
    path: Path,
    time_index: int,
) -> int:
    key = ref_key(path, time_index)
    existing = mapping.get(key)
    if existing is not None:
        return existing
    index = len(mapping)
    mapping[key] = index
    return index


def build_reference_maps(records: Sequence[Any], input_mode: str):
    references: Dict[str, OrderedDict] = {
        name: OrderedDict() for name in MODE_GROUPS[input_mode]
    }
    sample_rows: List[Dict[str, object]] = []

    for position, record in enumerate(records):
        row: Dict[str, object] = {
            "cache_sample_index": position,
            "sample_id": record.sample_id,
            "split": record.split,
            "input_time_utc": record.input_time_utc,
            "target_time_utc": record.target_time_utc,
            "input_hour": record.input_hour,
            "input_month_key": record.input_month_key,
            "is_cross_day": record.is_cross_day,
            "is_cross_month": record.is_cross_month,
        }
        row["state_input_id"] = add_unique(
            references["state"], record.input_path, record.input_time_index
        )
        row["state_target_id"] = add_unique(
            references["state"], record.target_path, record.target_time_index
        )

        if input_mode in {"m2", "m3"}:
            row["met3d_id"] = add_unique(
                references["met3d"], record.input_path, record.input_time_index
            )
            row["met2d_id"] = add_unique(
                references["met2d"], record.input_path, record.input_time_index
            )

        if input_mode == "m3":
            if record.hemco_path is None or record.hemco_time_index is None:
                raise ValueError(f"样本 {record.sample_id} 缺少 HEMCO 引用")
            row["emission3d_id"] = add_unique(
                references["emission3d"],
                record.hemco_path,
                record.hemco_time_index,
            )
            row["emission2d_id"] = add_unique(
                references["emission2d"],
                record.hemco_path,
                record.hemco_time_index,
            )
        sample_rows.append(row)
    return references, sample_rows


def group_spatial_shape(group: Any, grid_shape: Tuple[int, int, int]) -> Tuple[int, ...]:
    lev, lat, lon = grid_shape
    if group.is_3d:
        return (group.n_channels, lev, lat, lon)
    return (group.n_channels, lat, lon)


def validate_and_convert_raw(
    raw: np.ma.MaskedArray,
    *,
    key: str,
    missing_policy: str,
) -> np.ndarray:
    masked = np.ma.asarray(raw)
    values = np.asarray(masked.filled(np.nan), dtype=np.float32)
    invalid = ~np.isfinite(values)
    count = int(np.count_nonzero(invalid))
    if count:
        if missing_policy == "error":
            raise ValueError(
                f"{key} 含 {count}/{values.size} 个缺测或非有限值"
            )
        values[invalid] = 0.0
    return np.ascontiguousarray(values, dtype=np.float32)


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError(f"不能写空 CSV：{path}")
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(str(key))
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_cache(args: argparse.Namespace) -> Dict[str, object]:
    started = time.perf_counter()
    dataset_module = import_python_module(
        args.dataset_script, "geoschem_dataset_05_cache_builder"
    )

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if any(output_dir.iterdir()):
            if not args.overwrite:
                raise FileExistsError(
                    f"输出目录非空：{output_dir}；覆盖请加 --overwrite"
                )
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    incomplete_marker = output_dir / ".INCOMPLETE"
    incomplete_marker.write_text(utc_now_iso(), encoding="utf-8")

    # 使用 05 完成索引解析、归一化元数据读取和 schema 检查。
    source = dataset_module.GEOSChemHourlyDataset(
        index_csv=args.index_csv,
        normalization_npz=args.normalization_npz,
        data_dir=args.data_dir,
        split=args.split,
        input_mode=args.input_mode,
        target_kind="delta",
        dtype=__import__("torch").float32,
        sample_stride=args.sample_stride,
        max_samples=args.max_samples,
        max_open_files=args.max_open_files,
        missing_policy=args.missing_policy,
        validate_files=not args.no_validate_files,
        validate_schema=not args.no_validate_schema,
    )

    try:
        references, sample_rows = build_reference_maps(
            source.records, args.input_mode
        )
        group_shapes: Dict[str, Tuple[int, ...]] = {}
        group_bytes: Dict[str, int] = {}
        total_bytes = 0
        for name in MODE_GROUPS[args.input_mode]:
            group = source.normalization[name]
            shape = (len(references[name]),) + group_spatial_shape(
                group, source.grid.shape
            )
            if name.endswith("3d"):
                if shape[2] < 37:
                    raise ValueError(f"{name} 的原始层数不足 37")
                shape = (shape[0], shape[1], 37, *shape[3:])
            nbytes = 0 if name == "state" else math.prod(shape) * np.dtype(np.float32).itemsize
            group_shapes[name] = shape
            group_bytes[name] = nbytes
            total_bytes += nbytes

        logging.info("样本数               : %d", len(sample_rows))
        logging.info("输入模式             : %s", args.input_mode.upper())
        logging.info("网格 [lev,lat,lon]  : %s", source.grid.shape)
        for name in MODE_GROUPS[args.input_mode]:
            logging.info(
                "%-18s unique=%d shape=%s size=%s",
                name,
                len(references[name]),
                group_shapes[name],
                human_bytes(group_bytes[name]),
            )
        logging.info("预计缓存总大小       : %s", human_bytes(total_bytes))

        free_bytes = shutil.disk_usage(output_dir).free
        logging.info("目标磁盘可用空间     : %s", human_bytes(free_bytes))
        required_with_margin = int(total_bytes * 1.05)
        if free_bytes < required_with_margin and not args.ignore_free_space:
            raise OSError(
                f"可用空间 {human_bytes(free_bytes)} 小于预计需求（含5%余量）"
                f" {human_bytes(required_with_margin)}；确认后可加 --ignore-free-space"
            )

        if args.dry_run:
            incomplete_marker.unlink(missing_ok=True)
            return {
                "status": "DRY_RUN",
                "samples": len(sample_rows),
                "estimated_bytes": total_bytes,
                "groups": {name: list(shape) for name, shape in group_shapes.items()},
            }

        np.save(output_dir / "lev.npy", np.asarray(source.grid.lev, dtype=np.float64))
        np.save(output_dir / "lat.npy", np.asarray(source.grid.lat, dtype=np.float64))
        np.save(output_dir / "lon.npy", np.asarray(source.grid.lon, dtype=np.float64))
        write_csv(output_dir / "samples.csv", sample_rows)

        for group_name in MODE_GROUPS[args.input_mode]:
            refs = references[group_name]
            ref_rows = [
                {
                    "cache_index": cache_index,
                    "source_path": key[0],
                    "time_index": key[1],
                }
                for key, cache_index in refs.items()
            ]
            write_csv(output_dir / f"refs_{group_name}.csv", ref_rows)
            if group_name == "state":
                continue

            array_path = output_dir / f"{group_name}.npy"
            mmap = np.lib.format.open_memmap(
                array_path,
                mode="w+",
                dtype=np.float32,
                shape=group_shapes[group_name],
            )
            group = source.normalization[group_name]
            expected_dims = dataset_module.EXPECTED_DIMS[group_name]
            total = len(ref_rows)
            group_start = time.perf_counter()

            for cache_index, ((path_text, time_index), mapped_index) in enumerate(
                refs.items()
            ):
                if cache_index != mapped_index:
                    raise RuntimeError("内部缓存索引不连续")
                path = Path(path_text)
                ds = source._cache.get(path)
                raw = source._read_stack(
                    ds,
                    path,
                    int(time_index),
                    group,
                    expected_dims,
                )
                if group_name.endswith("3d"):
                    raw = raw[:, :37]
                values = validate_and_convert_raw(
                    raw,
                    key=f"{group_name}[{cache_index}]/{path.name}:{time_index}",
                    missing_policy=args.missing_policy,
                )
                mmap[cache_index] = values

                completed = cache_index + 1
                if completed % args.flush_every == 0 or completed == total:
                    mmap.flush()
                if (
                    completed == 1
                    or completed % args.log_interval == 0
                    or completed == total
                ):
                    elapsed = time.perf_counter() - group_start
                    rate = completed / max(elapsed, 1.0e-9)
                    remaining = (total - completed) / max(rate, 1.0e-9)
                    logging.info(
                        "%s %d/%d | %.3f slice/s | ETA %.1f min",
                        group_name,
                        completed,
                        total,
                        rate,
                        remaining / 60.0,
                    )
            mmap.flush()
            del mmap

        groups_meta: Dict[str, object] = {}
        for name in MODE_GROUPS[args.input_mode]:
            group = source.normalization[name]
            groups_meta[name] = {
                "array_file": None if name == "state" else f"{name}.npy",
                "refs_file": f"refs_{name}.csv",
                "shape": list(group_shapes[name]),
                "dtype": "float32",
                "nbytes": group_bytes[name],
                "channels": group.n_channels,
                "levels": group.n_levels,
                "variables": list(group.names),
                "units": list(group.units),
                "transforms": list(group.transforms),
                "storage": "references_only" if name == "state" else "raw_physical_values",
            }

        manifest: Dict[str, object] = {
            "format_version": CACHE_FORMAT_VERSION,
            "status": "COMPLETE",
            "created_at_utc": utc_now_iso(),
            "elapsed_seconds": time.perf_counter() - started,
            "input_mode_built": args.input_mode,
            "available_groups": [name for name in MODE_GROUPS[args.input_mode] if name != "state"],
            "split": args.split,
            "samples": len(sample_rows),
            "time_start": sample_rows[0]["input_time_utc"],
            "time_end": sample_rows[-1]["target_time_utc"],
            "grid_shape": list(source.grid.shape),
            "coordinate_files": {
                "lev": "lev.npy",
                "lat": "lat.npy",
                "lon": "lon.npy",
            },
            "samples_file": "samples.csv",
            "groups": groups_meta,
            "total_array_bytes": total_bytes,
            "source": {
                "dataset_script": str(args.dataset_script.resolve()),
                "dataset_script_sha256": sha256_file(args.dataset_script.resolve()),
                "index_csv": str(args.index_csv.resolve()),
                "index_csv_sha256": sha256_file(args.index_csv.resolve()),
                "normalization_npz": str(args.normalization_npz.resolve()),
                "normalization_npz_sha256": sha256_file(args.normalization_npz.resolve()),
                "data_dir": str(args.data_dir.resolve()),
                "sample_stride": args.sample_stride,
                "max_samples": args.max_samples,
                "missing_policy": args.missing_policy,
            },
        }
        atomic_write_json(output_dir / "manifest.json", manifest)
        incomplete_marker.unlink(missing_ok=True)
        logging.info("缓存构建完成：%s", output_dir)
        return manifest
    finally:
        source.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把 GEOS-Chem NetCDF 预转换为去重的 .npy memmap 缓存。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    script_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--dataset-script",
        type=Path,
        default=script_dir / "05_geoschem_dataset.py",
    )
    parser.add_argument("--index-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--normalization-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("train", "val", "test", "all"), required=True
    )
    parser.add_argument("--input-mode", choices=("m1", "m2", "m3"), default="m1")
    parser.add_argument("--sample-stride", type=positive_int, default=1)
    parser.add_argument("--max-samples", type=positive_int, default=None)
    parser.add_argument("--max-open-files", type=positive_int, default=8)
    parser.add_argument("--missing-policy", choices=("error", "zero"), default="error")
    parser.add_argument("--flush-every", type=positive_int, default=8)
    parser.add_argument("--log-interval", type=positive_int, default=24)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ignore-free-space", action="store_true")
    parser.add_argument("--no-validate-files", action="store_true")
    parser.add_argument("--no-validate-schema", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.split != "test" or args.input_mode != "m3":
        parser.error("This builder requires --split test --input-mode m3")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    try:
        manifest = build_cache(args)
        print("\n========== GEOS-Chem Memmap Cache ==========")
        print(f"状态                : {manifest.get('status', 'COMPLETE')}")
        print(f"split               : {args.split}")
        print(f"输入模式            : {args.input_mode.upper()}")
        print(f"样本数              : {manifest.get('samples')}")
        print(f"输出目录            : {args.output_dir.resolve()}")
        if "total_array_bytes" in manifest:
            print(f"数组大小            : {human_bytes(int(manifest['total_array_bytes']))}")
        elif "estimated_bytes" in manifest:
            print(f"预计数组大小        : {human_bytes(int(manifest['estimated_bytes']))}")
        print("============================================")
        return 0
    except Exception:
        logging.exception("memmap 缓存构建失败")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

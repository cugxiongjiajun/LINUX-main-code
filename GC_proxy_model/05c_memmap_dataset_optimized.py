#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05c_memmap_dataset.py

读取 05b_build_memmap_cache.py 生成的 .npy memmap 缓存，并返回与
05_geoschem_dataset.py 相同的 PyTorch 样本字典。

兼容性
------
本模块故意导出同名接口：
    GEOSChemHourlyDataset
    make_dataloader

因此现有 07_train_m1.py 可以直接切换后端：

    --dataset-script ./05c_memmap_dataset.py
    --data-dir /path/to/cache_root

cache_root 下应包含 train/、val/、test/ 子目录；每个子目录由 05b 构建。
训练 DataLoader 收到 shuffle=True 时，本模块默认采用“按日块随机”采样：
随机打乱日期、日期内部保持逐小时顺序，以兼顾随机性与连续 I/O。

缓存保存 raw float32；本模块仍使用训练 normalization NPZ 执行与 05 相同的
state/delta/met/emission 变换与 z-score，不改变科学定义。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import random
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info, default_collate


CACHE_FORMAT_VERSION = "geoschem_memmap_cache_v1"
MODE_GROUPS: Mapping[str, Tuple[str, ...]] = {
    "m1": ("state",),
    "m2": ("state", "met3d", "met2d"),
    "m3": ("state", "met3d", "met2d", "emission3d", "emission2d"),
}
MODE_RANK = {"m1": 1, "m2": 2, "m3": 3}
VALID_TARGET_KINDS = {"delta", "state", "both"}
VALID_MISSING_POLICIES = {"error", "zero"}
PathLike = Union[str, Path]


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


def resolve_cache_dir(root: Path, split: str) -> Path:
    root = root.resolve()
    if (root / "manifest.json").is_file():
        return root
    candidate = root / split
    if (candidate / "manifest.json").is_file():
        return candidate.resolve()
    raise FileNotFoundError(
        f"未找到缓存 manifest：{root / 'manifest.json'} 或 "
        f"{candidate / 'manifest.json'}"
    )


@dataclass(frozen=True)
class GridInfo:
    lev: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (int(self.lev.size), int(self.lat.size), int(self.lon.size))


class DayBlockSampler(Sampler[int]):
    """随机打乱日期块，块内保持原始逐小时顺序。"""

    def __init__(self, day_keys: Sequence[str], seed: int = 42) -> None:
        self.seed = int(seed)
        self.iteration = 0
        blocks: "OrderedDict[str, List[int]]" = OrderedDict()
        for index, key in enumerate(day_keys):
            blocks.setdefault(str(key), []).append(index)
        if not blocks:
            raise ValueError("DayBlockSampler 没有样本")
        self.blocks = list(blocks.values())
        self.length = sum(len(block) for block in self.blocks)

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.iteration)
        order = list(range(len(self.blocks)))
        rng.shuffle(order)
        self.iteration += 1
        for block_index in order:
            yield from self.blocks[block_index]

    def __len__(self) -> int:
        return self.length


class GEOSChemMemmapDataset(Dataset):
    """与 05 的 GEOSChemHourlyDataset 返回接口兼容的 memmap Dataset。"""

    def __init__(
        self,
        index_csv: PathLike,
        normalization_npz: PathLike,
        *,
        data_dir: Optional[PathLike] = None,
        split: str = "all",
        input_mode: str = "m3",
        target_kind: str = "delta",
        dtype: torch.dtype = torch.float32,
        sample_stride: int = 1,
        max_samples: Optional[int] = None,
        max_open_files: int = 8,
        missing_policy: str = "error",
        input_clip: Optional[float] = None,
        target_clip: Optional[float] = None,
        return_metadata: bool = False,
        return_raw_state: bool = False,
        return_raw_target: bool = False,
        validate_files: bool = True,
        validate_schema: bool = True,
    ) -> None:
        super().__init__()
        del max_open_files  # 保留兼容参数；memmap 不使用 NetCDF 文件句柄缓存。

        input_mode = input_mode.lower()
        target_kind = target_kind.lower()
        missing_policy = missing_policy.lower()
        if input_mode not in MODE_GROUPS:
            raise ValueError(f"input_mode 必须为 {sorted(MODE_GROUPS)}")
        if target_kind not in VALID_TARGET_KINDS:
            raise ValueError(f"target_kind 必须为 {sorted(VALID_TARGET_KINDS)}")
        if missing_policy not in VALID_MISSING_POLICIES:
            raise ValueError(
                f"missing_policy 必须为 {sorted(VALID_MISSING_POLICIES)}"
            )
        if sample_stride <= 0:
            raise ValueError("sample_stride 必须为正整数")
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples 必须为正整数或 None")
        for label, value in (("input_clip", input_clip), ("target_clip", target_clip)):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{label} 必须为有限正数或 None")
        if not isinstance(dtype, torch.dtype):
            raise TypeError("dtype 必须为 torch.dtype")
        if data_dir is None:
            raise ValueError("memmap Dataset 要求 data_dir 指向缓存根目录")

        self.index_csv = Path(index_csv).resolve()
        self.normalization_npz = Path(normalization_npz).resolve()
        self.cache_dir = resolve_cache_dir(Path(data_dir), split)
        self.data_dir = self.cache_dir
        self.split = split
        self.input_mode = input_mode
        self.target_kind = target_kind
        self.dtype = dtype
        self.missing_policy = missing_policy
        self.input_clip = input_clip
        self.target_clip = target_clip
        self.return_metadata = bool(return_metadata)
        self.return_raw_state = bool(return_raw_state)
        self._return_raw_state = bool(return_raw_state)
        self.return_raw_target = bool(return_raw_target)

        manifest_path = self.cache_dir / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("format_version") != CACHE_FORMAT_VERSION:
            raise ValueError(
                f"缓存格式={self.manifest.get('format_version')}，"
                f"预期={CACHE_FORMAT_VERSION}"
            )
        if self.manifest.get("status") != "COMPLETE":
            raise ValueError(f"缓存状态不是 COMPLETE：{self.cache_dir}")
        manifest_split = str(self.manifest.get("split"))
        if split != "all" and manifest_split not in {split, "all"}:
            raise ValueError(
                f"请求 split={split}，缓存 split={manifest_split}"
            )
        built_mode = str(self.manifest.get("input_mode_built", "m1")).lower()
        if MODE_RANK[built_mode] < MODE_RANK[input_mode]:
            raise ValueError(
                f"缓存只构建到 {built_mode.upper()}，不能提供 {input_mode.upper()}"
            )
        available = set(self.manifest.get("available_groups", []))
        missing_groups = set(MODE_GROUPS[input_mode]) - available
        if missing_groups:
            raise ValueError(f"缓存缺少变量组：{sorted(missing_groups)}")

        source_meta = self.manifest.get("source", {})
        if validate_files:
            if not self.index_csv.is_file():
                raise FileNotFoundError(f"索引不存在：{self.index_csv}")
            if not self.normalization_npz.is_file():
                raise FileNotFoundError(
                    f"归一化文件不存在：{self.normalization_npz}"
                )
            expected_index_hash = source_meta.get("index_csv_sha256")
            if expected_index_hash and sha256_file(self.index_csv) != expected_index_hash:
                raise ValueError("当前 index CSV 与缓存构建时不一致")
            expected_norm_hash = source_meta.get("normalization_npz_sha256")
            if expected_norm_hash and sha256_file(self.normalization_npz) != expected_norm_hash:
                raise ValueError("当前 normalization NPZ 与缓存构建时不一致")

        source_script = Path(
            str(source_meta.get("dataset_script", self.cache_dir / "05_geoschem_dataset.py"))
        )
        if not source_script.is_file():
            source_script = Path(__file__).resolve().parent / "05_geoschem_dataset.py"
        self._source_module = import_python_module(
            source_script, f"geoschem_dataset_05_memmap_{id(self)}"
        )

        # 必须先创建 NormalizationBundle，再建立 fast-path 常量缓存。
        requested_groups = list(MODE_GROUPS[self.input_mode])
        if self.target_kind in {"delta", "both"}:
            requested_groups.append("delta_state")
        self.normalization = self._source_module.NormalizationBundle(
            self.normalization_npz,
            groups=requested_groups,
        )

        lev = np.load(self.cache_dir / "lev.npy")
        lat = np.load(self.cache_dir / "lat.npy")
        lon = np.load(self.cache_dir / "lon.npy")
        self.grid = GridInfo(
            lev=np.asarray(lev, dtype=np.float64),
            lat=np.asarray(lat, dtype=np.float64),
            lon=np.asarray(lon, dtype=np.float64),
        )
        if validate_schema:
            expected_grid = tuple(int(x) for x in self.manifest["grid_shape"])
            if self.grid.shape != expected_grid:
                raise ValueError(
                    f"坐标网格={self.grid.shape}，manifest={expected_grid}"
                )
            if self.normalization.lev.size > 0 and not np.allclose(
                self.grid.lev,
                self.normalization.lev,
                rtol=0.0,
                atol=1.0e-10,
            ):
                raise ValueError("缓存 lev 与 normalization NPZ 不一致")

        table = pd.read_csv(self.cache_dir / "samples.csv")
        if len(table) != int(self.manifest["samples"]):
            raise ValueError("samples.csv 行数与 manifest 不一致")
        selected = np.arange(0, len(table), sample_stride, dtype=np.int64)
        if max_samples is not None:
            selected = selected[:max_samples]
        if selected.size == 0:
            raise ValueError("筛选后没有缓存样本")
        self._table = table.iloc[selected].reset_index(drop=True)
        self._arrays: Dict[str, np.memmap] = {}
        self._array_paths = {
            name: self.cache_dir / str(self.manifest["groups"][name]["array_file"])
            for name in MODE_GROUPS[self.input_mode]
        }

        # __getitem__ 热路径不再逐样本构造 pandas Series。
        self._sample_ids = self._table["sample_id"].astype(str).to_numpy(copy=True)
        self._state_input_ids = self._table["state_input_id"].to_numpy(
            dtype=np.int64, copy=True
        )
        self._state_target_ids = self._table["state_target_id"].to_numpy(
            dtype=np.int64, copy=True
        )
        self._group_ids: Dict[str, np.ndarray] = {}
        for group_name in MODE_GROUPS[self.input_mode]:
            column = f"{group_name}_id"
            if column in self._table.columns:
                self._group_ids[group_name] = self._table[column].to_numpy(
                    dtype=np.int64, copy=True
                )

        self._fast_norm: Dict[str, Dict[str, object]] = {}
        self._build_fast_norm_cache()
        self.n_state_channels = self.normalization["state"].n_channels
        self.n_delta_channels = self.normalization["delta_state"].n_channels

    def _build_fast_norm_cache(self) -> None:
        """缓存 float32 广播常量，避免每个样本重复构造视图。"""
        for group_name in self.normalization.groups:
            group = self.normalization[group_name]
            if group.is_3d:
                mean = np.ascontiguousarray(
                    group.mean[:, :, None, None], dtype=np.float32
                )
                std = np.ascontiguousarray(
                    group.safe_std[:, :, None, None], dtype=np.float32
                )
                scale = np.ascontiguousarray(
                    group.transform_scale[:, :, None, None], dtype=np.float32
                )
            else:
                mean = np.ascontiguousarray(
                    group.mean[:, 0, None, None], dtype=np.float32
                )
                std = np.ascontiguousarray(
                    group.safe_std[:, 0, None, None], dtype=np.float32
                )
                scale = np.ascontiguousarray(
                    group.transform_scale[:, 0, None, None], dtype=np.float32
                )
            transforms = tuple(group.transforms)
            self._fast_norm[group_name] = {
                "mean": mean,
                "std": std,
                "scale": scale,
                "transforms": transforms,
                "all_none": all(value == "none" for value in transforms),
            }

    def __len__(self) -> int:
        return len(self._table)

    def __getstate__(self) -> Dict[str, object]:
        state = self.__dict__.copy()
        state["_arrays"] = {}
        return state

    def _array(self, name: str) -> np.memmap:
        array = self._arrays.get(name)
        if array is None:
            array = np.load(self._array_paths[name], mmap_mode="r")
            expected = tuple(int(x) for x in self.manifest["groups"][name]["shape"])
            if tuple(array.shape) != expected or array.dtype != np.float32:
                raise ValueError(
                    f"{name} 缓存 shape/dtype={array.shape}/{array.dtype}，"
                    f"预期={expected}/float32"
                )
            self._arrays[name] = array
        return array

    def close(self) -> None:
        self._arrays.clear()

    def reset_cache(self) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def day_keys(self) -> List[str]:
        return self._table["input_time_utc"].astype(str).str.slice(0, 10).tolist()


    # ── Fast float32‑only paths ────────────────────────────────────────
    # Memmap cache data is already validated clean float32, so we skip
    # masked_float() and float64 copies for the common path.

    def _fast_to_tensor(
        self, data: np.ndarray, *, key: str, clip: Optional[float],
    ) -> torch.Tensor:
        if not data.flags.c_contiguous:
            data = np.ascontiguousarray(data)
        if clip is not None:
            np.clip(data, -clip, clip, out=data if data.flags.writeable else None)
        return torch.from_numpy(data)

    def _fast_normalize(
        self, group_name: str, raw: np.ndarray, *,
        key: str, clip: Optional[float],
    ) -> torch.Tensor:
        """Float32 z‑score when all transforms are 'none'.
        Falls back to encode_numpy for groups with asinh."""
        cache = self._fast_norm[group_name]
        if bool(cache["all_none"]):
            source = raw.astype(np.float32, copy=False)
            normed = np.empty_like(source, dtype=np.float32)
            np.subtract(source, cache["mean"], out=normed)
            np.divide(normed, cache["std"], out=normed)
        else:
            normed = self.normalization.encode_numpy(group_name, raw)
        return self._fast_to_tensor(np.asarray(normed), key=key, clip=clip)

    def _raw(self, group_name: str, cache_id: int) -> np.ndarray:
        values = np.asarray(self._array(group_name)[int(cache_id)])
        if values.dtype != np.float32:
            values = np.asarray(values, dtype=np.float32)
        return values

    def _to_tensor(
        self,
        data: Union[np.ndarray, np.ma.MaskedArray],
        *,
        key: str,
        clip: Optional[float],
    ) -> torch.Tensor:
        if isinstance(data, np.ndarray) and data.dtype == np.float32 and data.flags.c_contiguous:
            return self._fast_to_tensor(data, key=key, clip=clip)
        masked = self._source_module.masked_float(data)
        values = np.asarray(masked.filled(np.nan), dtype=np.float64)
        invalid = ~np.isfinite(values)
        invalid_count = int(np.count_nonzero(invalid))
        if invalid_count:
            if self.missing_policy == "error":
                raise ValueError(
                    f"{key} 含 {invalid_count}/{values.size} 个缺测或非有限值"
                )
            values[invalid] = 0.0
        if clip is not None:
            np.clip(values, -clip, clip, out=values)
        tensor = torch.from_numpy(np.ascontiguousarray(values))
        return tensor.to(dtype=self.dtype)

    def _normalize(
        self,
        group_name: str,
        raw: np.ndarray,
        *,
        key: str,
        clip: Optional[float],
    ) -> torch.Tensor:
        if isinstance(raw, np.ndarray) and raw.dtype == np.float32:
            cache = self._fast_norm.get(group_name)
            if cache is not None and bool(cache["all_none"]):
                return self._fast_normalize(group_name, raw, key=key, clip=clip)
        normalized = self.normalization.encode_numpy(group_name, raw)
        return self._to_tensor(normalized, key=key, clip=clip)

    def __getitem__(self, index: int) -> Dict[str, object]:
        position = int(index)
        sample_id = str(self._sample_ids[position])
        state_raw = self._raw("state", int(self._state_input_ids[position]))
        target_raw = self._raw("state", int(self._state_target_ids[position]))

        output: Dict[str, object] = {
            "state": self._normalize(
                "state",
                state_raw,
                key=f"{sample_id}/state",
                clip=self.input_clip,
            )
        }
        if self.target_kind in {"delta", "both"}:
            # float32 subtraction (no float64 copies)
            delta_raw = np.empty_like(state_raw, dtype=np.float32)
            np.subtract(target_raw, state_raw, out=delta_raw)
            output["target_delta"] = self._normalize(
                "delta_state",
                delta_raw,
                key=f"{sample_id}/target_delta",
                clip=self.target_clip,
            )
        if self.target_kind in {"state", "both"}:
            output["target_state"] = self._normalize(
                "state",
                target_raw,
                key=f"{sample_id}/target_state",
                clip=self.target_clip,
            )

        if self.input_mode in {"m2", "m3"}:
            for group_name in ("met3d", "met2d"):
                raw = self._raw(
                    group_name, int(self._group_ids[group_name][position])
                )
                output[group_name] = self._normalize(
                    group_name,
                    raw,
                    key=f"{sample_id}/{group_name}",
                    clip=self.input_clip,
                )
        if self.input_mode == "m3":
            for group_name in ("emission3d", "emission2d"):
                raw = self._raw(
                    group_name, int(self._group_ids[group_name][position])
                )
                output[group_name] = self._normalize(
                    group_name,
                    raw,
                    key=f"{sample_id}/{group_name}",
                    clip=self.input_clip,
                )

        if self.return_raw_state:
            output["raw_state"] = self._to_tensor(
                state_raw, key=f"{sample_id}/raw_state", clip=None
            )
        if self.return_raw_target:
            output["raw_target_state"] = self._to_tensor(
                target_raw, key=f"{sample_id}/raw_target_state", clip=None
            )
        if self.return_metadata:
            row = self._table.iloc[position]
            output["metadata"] = {
                "sample_id": sample_id,
                "split": str(row["split"]),
                "input_time_utc": str(row["input_time_utc"]),
                "target_time_utc": str(row["target_time_utc"]),
                "input_hour": int(row["input_hour"]),
                "input_month_key": str(row["input_month_key"]),
                "is_cross_day": int(row["is_cross_day"]),
                "is_cross_month": int(row["is_cross_month"]),
                "cache_dir": str(self.cache_dir),
            }
        return output

    def area_weights(self, normalized: bool = True) -> torch.Tensor:
        weights = np.cos(np.deg2rad(self.grid.lat)).astype(np.float64)
        weights = np.maximum(weights, 0.0)
        array = np.broadcast_to(
            weights[:, None], (self.grid.lat.size, self.grid.lon.size)
        ).copy()
        if normalized:
            mean = float(np.mean(array))
            if mean <= 0:
                raise ValueError("面积权重均值非正")
            array /= mean
        return torch.as_tensor(array, dtype=self.dtype)

    def summary(self) -> Dict[str, object]:
        first = self._table.iloc[0]
        last = self._table.iloc[-1]
        return {
            "backend": "numpy_memmap",
            "cache_dir": str(self.cache_dir),
            "index_csv": str(self.index_csv),
            "normalization_npz": str(self.normalization_npz),
            "split": self.split,
            "input_mode": self.input_mode,
            "target_kind": self.target_kind,
            "samples": len(self),
            "time_start": str(first["input_time_utc"]),
            "time_end": str(last["target_time_utc"]),
            "grid_shape": list(self.grid.shape),
            "dtype": str(self.dtype),
            "sampling_when_shuffle_true": "day-block",
            "groups": {
                name: {
                    "channels": self.normalization[name].n_channels,
                    "levels": self.normalization[name].n_levels,
                    "variables": list(self.normalization[name].names),
                }
                for name in self.normalization.groups
            },
        }


# 与 05/07 约定的类名保持一致。
GEOSChemHourlyDataset = GEOSChemMemmapDataset


def seed_worker(worker_id: int) -> None:
    worker_info = get_worker_info()
    if worker_info is None:
        return
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    dataset = worker_info.dataset
    if hasattr(dataset, "reset_cache"):
        dataset.reset_cache()


def make_dataloader(
    dataset: GEOSChemMemmapDataset,
    *,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: Optional[bool] = None,
    drop_last: bool = False,
    prefetch_factor: int = 2,
    seed: int = 42,
) -> DataLoader:
    if batch_size <= 0:
        raise ValueError("batch_size 必须为正整数")
    if num_workers < 0:
        raise ValueError("num_workers 不能为负")
    if prefetch_factor <= 0:
        raise ValueError("prefetch_factor 必须为正整数")
    if persistent_workers is None:
        persistent_workers = num_workers > 0
    if num_workers == 0 and persistent_workers:
        raise ValueError("num_workers=0 时不能启用 persistent_workers")

    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = DayBlockSampler(dataset.day_keys(), seed=seed) if shuffle else None
    kwargs: Dict[str, object] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": False,
        "sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
        "worker_init_fn": seed_worker,
        "generator": generator,
        "persistent_workers": bool(persistent_workers),
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**kwargs)


def finite_summary(tensor: torch.Tensor) -> str:
    finite = torch.isfinite(tensor)
    if not bool(finite.all()):
        return f"shape={tuple(tensor.shape)} nonfinite={int((~finite).sum())}"
    return (
        f"shape={tuple(tensor.shape)} dtype={tensor.dtype} "
        f"min={float(tensor.min()):.6g} max={float(tensor.max()):.6g}"
    )


def compare_backends(
    cache_dataset: GEOSChemMemmapDataset,
    *,
    netcdf_script: Path,
    netcdf_data_dir: Path,
    samples: int,
    seed: int,
) -> Dict[str, float]:
    """按 sample_id 对齐 NetCDF 与 cache，并比较随机样本。

    cache 可以只包含完整索引的一部分，例如使用 05b 的 --max-samples、
    --sample-stride，或后续在 05c 中再次限制样本数。因此不能要求两个
    Dataset 的长度相等，也不能假定 cache 下标等于完整 NetCDF 下标。
    """
    module = import_python_module(netcdf_script, "geoschem_dataset_05_compare")
    reference = module.GEOSChemHourlyDataset(
        index_csv=cache_dataset.index_csv,
        normalization_npz=cache_dataset.normalization_npz,
        data_dir=netcdf_data_dir,
        split=cache_dataset.split,
        input_mode=cache_dataset.input_mode,
        target_kind=cache_dataset.target_kind,
        dtype=cache_dataset.dtype,
        max_open_files=4,
        missing_policy=cache_dataset.missing_policy,
        input_clip=cache_dataset.input_clip,
        target_clip=cache_dataset.target_clip,
        validate_files=True,
        validate_schema=True,
    )
    try:
        reference_by_sample_id: Dict[str, int] = {}

        for reference_index, record in enumerate(reference.records):
            sample_id = str(record.sample_id)

            if sample_id in reference_by_sample_id:
                raise ValueError(
                    f"NetCDF Dataset 中 sample_id 重复：{sample_id}"
                )

            reference_by_sample_id[sample_id] = reference_index

        cache_sample_ids = (
            cache_dataset._table["sample_id"].astype(str).tolist()
        )

        missing_ids = [
            sample_id
            for sample_id in cache_sample_ids
            if sample_id not in reference_by_sample_id
        ]

        if missing_ids:
            preview = ", ".join(missing_ids[:5])
            raise ValueError(
                f"cache 中有 {len(missing_ids)} 个 sample_id "
                f"不在 NetCDF Dataset 中；示例：{preview}"
            )

        rng = np.random.default_rng(seed)
        count = min(samples, len(cache_dataset))

        cache_indices = rng.choice(
            len(cache_dataset),
            size=count,
            replace=False,
        )

        maxima: Dict[str, float] = {}

        for cache_index in cache_indices.tolist():
            sample_id = cache_sample_ids[cache_index]
            reference_index = reference_by_sample_id[sample_id]

            left = reference[reference_index]
            right = cache_dataset[cache_index]

            tensor_keys = sorted(
                key
                for key, value in left.items()
                if isinstance(value, torch.Tensor)
            )

            for key in tensor_keys:
                if key not in right:
                    raise KeyError(
                        f"cache 样本 {sample_id} 缺少张量 {key}"
                    )

                a = left[key]
                b = right[key]

                if a.shape != b.shape or a.dtype != b.dtype:
                    raise ValueError(
                        f"样本 {sample_id}/{key} shape/dtype 不一致："
                        f"{a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
                    )

                diff = float(torch.max(torch.abs(a - b)).item())
                maxima[key] = max(maxima.get(key, 0.0), diff)

        return maxima
    finally:
        reference.close()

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


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="检查 GEOS-Chem .npy memmap Dataset，并可与 NetCDF 后端比较。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--index-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="缓存根目录")
    parser.add_argument("--normalization-npz", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="train")
    parser.add_argument("--input-mode", choices=("m1", "m2", "m3"), default="m1")
    parser.add_argument("--target-kind", choices=("delta", "state", "both"), default="delta")
    parser.add_argument("--max-samples", type=positive_int, default=None)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--num-workers", type=nonnegative_int, default=0)
    parser.add_argument("--benchmark-batches", type=positive_int, default=2)
    parser.add_argument("--return-metadata", action="store_true")
    parser.add_argument("--compare-netcdf-script", type=Path, default=None)
    parser.add_argument("--netcdf-data-dir", type=Path, default=None)
    parser.add_argument("--compare-samples", type=positive_int, default=20)
    parser.add_argument("--compare-atol", type=float, default=1.0e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    dataset = GEOSChemMemmapDataset(
        index_csv=args.index_csv,
        normalization_npz=args.normalization_npz,
        data_dir=args.data_dir,
        split=args.split,
        input_mode=args.input_mode,
        target_kind=args.target_kind,
        max_samples=args.max_samples,
        return_metadata=args.return_metadata,
    )
    try:
        loader = make_dataloader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=False,
            persistent_workers=args.num_workers > 0,
            seed=args.seed,
        )
        print("\n========== GEOS-Chem Memmap Dataset ==========")
        for key, value in dataset.summary().items():
            if key != "groups":
                print(f"{key:<22}: {value}")
        for batch_index, batch in enumerate(loader, start=1):
            print(f"\n--- batch {batch_index} ---")
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    print(f"{key:<22}: {finite_summary(value)}")
                elif key == "metadata":
                    print("metadata              : included")
            if batch_index >= args.benchmark_batches:
                break

        if args.compare_netcdf_script is not None:
            if args.netcdf_data_dir is None:
                raise ValueError("比较 NetCDF 时必须提供 --netcdf-data-dir")
            maxima = compare_backends(
                dataset,
                netcdf_script=args.compare_netcdf_script,
                netcdf_data_dir=args.netcdf_data_dir,
                samples=args.compare_samples,
                seed=args.seed,
            )
            print("\n--- NetCDF vs memmap 最大绝对差 ---")
            failed = False
            for key, value in maxima.items():
                print(f"{key:<22}: {value:.9g}")
                if value > args.compare_atol:
                    failed = True
            if failed:
                raise RuntimeError(
                    f"至少一个张量最大绝对差超过 {args.compare_atol}"
                )
            print("数值一致性           : PASS")
        print("==============================================")
        return 0
    except Exception:
        logging.exception("memmap Dataset 检查失败")
        return 1
    finally:
        dataset.close()


if __name__ == "__main__":
    raise SystemExit(main())

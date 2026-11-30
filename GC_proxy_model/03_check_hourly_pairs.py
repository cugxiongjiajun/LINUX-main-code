#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_check_hourly_pairs.py

对逐小时样本索引与归一化统计进行端到端抽样检查。

检查内容：
1. CSV 的 input/target 严格相差 1 小时；
2. CSV 时间与 NetCDF time 坐标一致；
3. 同日、跨日、跨月样本均能正确读取；
4. input、target、HEMCO 的网格坐标一致；
5. 状态、气象、排放变量存在且维度正确；
6. delta_state = X(t+1)-X(t)；
7. NPZ 中变量顺序、统计形状、safe_std、transform_scale 合法；
8. 归一化与反归一化可逆；
9. 汇总缺测率、零值率、负值率和数值范围。

本脚本不训练模型，也不重新写大型 NetCDF。
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import netCDF4 as nc
import numpy as np
import pandas as pd


REQUIRED_INDEX_COLUMNS = {
    "sample_id", "split", "input_time_utc", "target_time_utc",
    "lead_hours", "input_file", "input_time_index",
    "target_file", "target_time_index", "hemco_mode",
    "hemco_file", "hemco_time_index", "is_cross_day",
    "is_cross_month",
}

VALID_GROUPS = {
    "state", "delta_state", "met3d", "met2d",
    "emission3d", "emission2d",
}

DEFAULT_GROUPS = (
    "state,delta_state,met3d,met2d,emission3d,emission2d"
)

EXPECTED_DIMS = {
    "state": ("time", "lev", "lat", "lon"),
    "delta_state": ("time", "lev", "lat", "lon"),
    "met3d": ("time", "lev", "lat", "lon"),
    "met2d": ("time", "lat", "lon"),
    "emission3d": ("time", "lev", "lat", "lon"),
    "emission2d": ("time", "lat", "lon"),
}

NONNEGATIVE_MET_VARS = {
    "Met_SPHU", "Met_PMID", "Met_QL", "Met_QI", "Met_CLDF",
    "Met_BXHEIGHT", "Met_DELPDRY", "Met_PBLH", "Met_PRECTOT",
    "Met_FRLAND", "Met_FROCEAN",
}


@dataclass(frozen=True)
class NormGroup:
    name: str
    names: Tuple[str, ...]
    units: Tuple[str, ...]
    transforms: Tuple[str, ...]
    transform_scale: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    safe_std: np.ndarray
    p01: np.ndarray
    p50: np.ndarray
    p99: np.ndarray

    @property
    def n_levels(self) -> int:
        return int(self.mean.shape[1])


@dataclass
class Issue:
    severity: str
    code: str
    message: str
    sample_id: str = ""
    group: str = ""
    variable: str = ""

    def as_dict(self) -> Dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "sample_id": self.sample_id,
            "group": self.group,
            "variable": self.variable,
        }


def parse_groups(value: str) -> List[str]:
    groups = [x.strip() for x in value.split(",") if x.strip()]
    unknown = sorted(set(groups) - VALID_GROUPS)
    if unknown:
        raise argparse.ArgumentTypeError(
            f"未知 groups={unknown}；可选 {sorted(VALID_GROUPS)}"
        )
    if not groups:
        raise argparse.ArgumentTypeError("groups 不能为空")
    return groups


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="抽样检查 GEOS-Chem 逐小时 t->t+1 样本及归一化。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--index-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--normalization-npz", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--groups", type=parse_groups,
        default=parse_groups(DEFAULT_GROUPS),
    )
    parser.add_argument("--num-random", type=int, default=4)
    parser.add_argument(
        "--sample-id", action="append", default=[],
        help="额外指定 sample_id，可重复使用",
    )
    parser.add_argument("--no-first-last", action="store_true")
    parser.add_argument("--no-cross-day", action="store_true")
    parser.add_argument("--no-cross-month", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--max-missing-warning", type=float, default=0.0)
    parser.add_argument("--roundtrip-atol", type=float, default=1.0e-12)
    parser.add_argument("--roundtrip-rtol", type=float, default=1.0e-6)
    parser.add_argument("--negative-tolerance", type=float, default=-1.0e-20)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def resolve_path(value: object, data_dir: Path) -> Path:
    path = Path(str(value))
    return (path if path.is_absolute() else data_dir / path).resolve()


def masked_float(data: np.ndarray) -> np.ma.MaskedArray:
    masked = np.ma.asarray(data)
    values = np.asarray(masked.filled(np.nan), dtype=np.float64)
    mask = np.ma.getmaskarray(masked) | ~np.isfinite(values)
    return np.ma.array(values, mask=mask, copy=False)


def validate_output(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"输出已存在：{path}；覆盖请加 --overwrite")


def write_csv(path: Path, frame: pd.DataFrame, overwrite: bool) -> None:
    validate_output(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def write_json(path: Path, payload: Mapping[str, object], overwrite: bool) -> None:
    validate_output(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def utc_timestamp(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def cftime_timestamp(value: object) -> pd.Timestamp:
    return pd.Timestamp(
        datetime(
            int(value.year), int(value.month), int(value.day),
            int(value.hour), int(value.minute), int(value.second),
            int(getattr(value, "microsecond", 0)),
        ),
        tz="UTC",
    )


def load_index(index_csv: Path, data_dir: Path, split: str) -> pd.DataFrame:
    if not index_csv.is_file():
        raise FileNotFoundError(f"索引不存在：{index_csv}")
    df = pd.read_csv(index_csv)
    missing = REQUIRED_INDEX_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"索引缺少字段：{sorted(missing)}")

    if split != "all":
        df = df[df["split"].astype(str) == split].copy()
        if df.empty:
            raise ValueError(f"索引中没有 split={split!r}")
    else:
        df = df.copy()

    df["_input_dt"] = pd.to_datetime(
        df["input_time_utc"], errors="raise", utc=True
    )
    df["_target_dt"] = pd.to_datetime(
        df["target_time_utc"], errors="raise", utc=True
    )
    hours = (
        df["_target_dt"] - df["_input_dt"]
    ).dt.total_seconds() / 3600.0
    if not np.allclose(hours.to_numpy(), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("索引中存在非严格一小时样本")
    if df["sample_id"].duplicated().any():
        raise ValueError("索引中的 sample_id 不唯一")

    df["_input_path"] = [
        resolve_path(x, data_dir) for x in df["input_file"]
    ]
    df["_target_path"] = [
        resolve_path(x, data_dir) for x in df["target_file"]
    ]

    hemco_paths: List[Optional[Path]] = []
    for mode, value in zip(
        df["hemco_mode"].fillna("").astype(str),
        df["hemco_file"].fillna("").astype(str),
    ):
        if mode.lower() == "omit" or value == "":
            hemco_paths.append(None)
        else:
            hemco_paths.append(resolve_path(value, data_dir))
    df["_hemco_path"] = hemco_paths

    all_paths = set(df["_input_path"]) | set(df["_target_path"])
    all_paths |= {p for p in hemco_paths if p is not None}
    missing_paths = [str(p) for p in all_paths if not p.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "索引引用的文件不存在，例如：\n"
            + "\n".join(sorted(missing_paths)[:20])
        )

    return df.sort_values(
        ["_input_dt", "_target_dt"], kind="stable"
    ).reset_index(drop=True)


def load_normalization(
    path: Path, requested: Sequence[str]
) -> Tuple[Dict[str, NormGroup], Dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(f"归一化 NPZ 不存在：{path}")

    groups: Dict[str, NormGroup] = {}
    meta: Dict[str, object] = {}
    with np.load(path, allow_pickle=False) as z:
        for group in requested:
            required = [
                f"{group}_{key}" for key in (
                    "names", "units", "transform", "transform_scale",
                    "mean", "std", "safe_std", "p01", "p50", "p99",
                )
            ]
            missing = [key for key in required if key not in z.files]
            if missing:
                raise KeyError(f"NPZ 缺少：{missing}")

            names = tuple(z[f"{group}_names"].astype(str).tolist())
            units = tuple(z[f"{group}_units"].astype(str).tolist())
            transforms = tuple(z[f"{group}_transform"].astype(str).tolist())
            arrays = {
                key: np.asarray(z[f"{group}_{key}"], dtype=np.float64)
                for key in (
                    "transform_scale", "mean", "std", "safe_std",
                    "p01", "p50", "p99",
                )
            }
            shape = arrays["mean"].shape
            if len(shape) != 2 or shape[0] != len(names):
                raise ValueError(
                    f"{group}_mean 形状应为 [channel,level]，实际 {shape}"
                )
            for key, arr in arrays.items():
                if arr.shape != shape:
                    raise ValueError(
                        f"{group}_{key} 形状 {arr.shape}，预期 {shape}"
                    )
            if len(set(names)) != len(names):
                raise ValueError(f"{group}_names 有重复变量")
            if len(units) != len(names) or len(transforms) != len(names):
                raise ValueError(f"{group} 字符串元数据长度不一致")
            if not np.all(np.isfinite(arrays["mean"])):
                raise ValueError(f"{group}_mean 含非有限值")
            if (
                not np.all(np.isfinite(arrays["safe_std"]))
                or np.any(arrays["safe_std"] <= 0)
            ):
                raise ValueError(f"{group}_safe_std 必须为有限正值")
            if (
                not np.all(np.isfinite(arrays["transform_scale"]))
                or np.any(arrays["transform_scale"] <= 0)
            ):
                raise ValueError(f"{group}_transform_scale 必须为有限正值")

            groups[group] = NormGroup(
                name=group,
                names=names,
                units=units,
                transforms=transforms,
                transform_scale=arrays["transform_scale"],
                mean=arrays["mean"],
                std=arrays["std"],
                safe_std=arrays["safe_std"],
                p01=arrays["p01"],
                p50=arrays["p50"],
                p99=arrays["p99"],
            )

        for key in (
            "format_version", "source_index_csv", "data_dir",
            "split", "state_time_scope", "std_definition",
        ):
            if key in z.files:
                value = z[key].astype(str).tolist()
                meta[key] = value[0] if len(value) == 1 else value
        if "lev" in z.files:
            meta["lev"] = np.asarray(z["lev"], dtype=float).tolist()

    return groups, meta


def choose_samples(
    df: pd.DataFrame, args: argparse.Namespace
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    chosen: Dict[int, List[str]] = {}

    def add(index: int, reason: str) -> None:
        chosen.setdefault(int(index), [])
        if reason not in chosen[int(index)]:
            chosen[int(index)].append(reason)

    if not args.no_first_last:
        add(int(df.index[0]), "first")
        add(int(df.index[-1]), "last")

    if not args.no_cross_day:
        cross = df.index[
            pd.to_numeric(df["is_cross_day"], errors="coerce")
            .fillna(0).astype(int).eq(1)
        ]
        if len(cross):
            add(int(cross[0]), "cross_day")

    if not args.no_cross_month:
        cross = df.index[
            pd.to_numeric(df["is_cross_month"], errors="coerce")
            .fillna(0).astype(int).eq(1)
        ]
        if len(cross):
            add(int(cross[0]), "cross_month")

    for sample_id in args.sample_id:
        match = df.index[df["sample_id"].astype(str) == sample_id]
        if len(match) == 0:
            raise ValueError(f"没有 sample_id={sample_id!r}")
        add(int(match[0]), "explicit")

    if args.num_random < 0:
        raise ValueError("--num-random 不能小于 0")
    remaining = np.asarray(
        [int(i) for i in df.index if int(i) not in chosen],
        dtype=np.int64,
    )
    if args.num_random and remaining.size:
        rng = np.random.default_rng(args.seed)
        selected = rng.choice(
            remaining,
            size=min(args.num_random, remaining.size),
            replace=False,
        )
        for index in selected.tolist():
            add(int(index), "random")

    if not chosen:
        raise RuntimeError("没有选择任何样本")

    out = df.loc[sorted(chosen)].copy()
    out["_selection_reason"] = [
        ",".join(chosen[int(i)]) for i in out.index
    ]
    out = out.sort_values(
        ["_input_dt", "_target_dt"], kind="stable"
    ).reset_index(drop=True)
    reason_map = {
        str(row["sample_id"]): str(row["_selection_reason"]).split(",")
        for _, row in out.iterrows()
    }
    return out, reason_map


def decode_time(
    ds: nc.Dataset, time_index: int, path: Path
) -> pd.Timestamp:
    if "time" not in ds.variables:
        raise KeyError(f"{path.name} 中没有 time")
    var = ds.variables["time"]
    if not 0 <= time_index < len(var):
        raise IndexError(
            f"{path.name} time_index={time_index} 越界，长度={len(var)}"
        )
    units = getattr(var, "units", None)
    if not units:
        raise ValueError(f"{path.name}/time 没有 units")
    value = nc.num2date(
        var[time_index],
        units=units,
        calendar=getattr(var, "calendar", "standard"),
    )
    return cftime_timestamp(value)


def read_coords(ds: nc.Dataset, path: Path) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for name in ("lev", "lat", "lon"):
        if name not in ds.variables:
            raise KeyError(f"{path.name} 缺少坐标 {name}")
        out[name] = np.asarray(ds.variables[name][:], dtype=np.float64)
    return out


def compare_coords(
    left: Mapping[str, np.ndarray],
    right: Mapping[str, np.ndarray],
    sample_id: str,
    labels: Tuple[str, str],
    issues: List[Issue],
) -> None:
    for name in ("lev", "lat", "lon"):
        a, b = np.asarray(left[name]), np.asarray(right[name])
        if a.shape != b.shape:
            issues.append(Issue(
                "ERROR", "COORD_SHAPE_MISMATCH",
                f"{labels[0]} 与 {labels[1]} 的 {name} 形状："
                f"{a.shape} vs {b.shape}",
                sample_id=sample_id,
            ))
        elif not np.allclose(a, b, rtol=0.0, atol=1e-10):
            issues.append(Issue(
                "ERROR", "COORD_VALUE_MISMATCH",
                f"{labels[0]} 与 {labels[1]} 的 {name} 最大差="
                f"{float(np.nanmax(np.abs(a-b)))}",
                sample_id=sample_id,
            ))


def read_stack(
    ds: nc.Dataset,
    path: Path,
    time_index: int,
    group: NormGroup,
    expected_dims: Tuple[str, ...],
) -> np.ma.MaskedArray:
    arrays: List[np.ma.MaskedArray] = []
    spatial_shape: Optional[Tuple[int, ...]] = None

    for name in group.names:
        if name not in ds.variables:
            raise KeyError(f"{path.name} 缺少变量 {name}")
        var = ds.variables[name]
        if tuple(var.dimensions) != expected_dims:
            raise ValueError(
                f"{path.name}/{name} 维度={var.dimensions}，"
                f"预期={expected_dims}"
            )
        if not 0 <= time_index < var.shape[0]:
            raise IndexError(f"{path.name}/{name} 时间下标越界")
        data = masked_float(var[time_index, ...])
        if spatial_shape is None:
            spatial_shape = tuple(data.shape)
        elif tuple(data.shape) != spatial_shape:
            raise ValueError(
                f"{path.name}/{name} 空间形状={data.shape}，"
                f"预期={spatial_shape}"
            )
        arrays.append(data)

    stacked = np.ma.stack(arrays, axis=0)
    if expected_dims == ("time", "lev", "lat", "lon"):
        if stacked.ndim != 4:
            raise ValueError(f"{group.name} 应为 [C,L,Y,X]，实际={stacked.shape}")
        if stacked.shape[1] != group.n_levels:
            raise ValueError(
                f"{group.name} 数据层数={stacked.shape[1]}，"
                f"统计层数={group.n_levels}"
            )
    else:
        if stacked.ndim != 3:
            raise ValueError(f"{group.name} 应为 [C,Y,X]，实际={stacked.shape}")
        if group.n_levels != 1:
            raise ValueError(f"{group.name} 二维变量统计第二维应为 1")
    return stacked


def transform(
    raw: np.ma.MaskedArray, group: NormGroup, is_3d: bool
) -> np.ma.MaskedArray:
    raw = masked_float(raw)
    out = np.ma.empty(raw.shape, dtype=np.float64)
    out.mask = np.ma.getmaskarray(raw).copy()
    for c, name in enumerate(group.transforms):
        if name == "none":
            out[c] = raw[c]
        elif name == "asinh":
            scale = (
                group.transform_scale[c, :, None, None]
                if is_3d else float(group.transform_scale[c, 0])
            )
            out[c] = np.ma.arcsinh(raw[c] / scale)
        else:
            raise ValueError(
                f"{group.name}/{group.names[c]} 未知 transform={name!r}"
            )
    return out


def inverse_transform(
    value: np.ma.MaskedArray, group: NormGroup, is_3d: bool
) -> np.ma.MaskedArray:
    value = masked_float(value)
    out = np.ma.empty(value.shape, dtype=np.float64)
    out.mask = np.ma.getmaskarray(value).copy()
    for c, name in enumerate(group.transforms):
        if name == "none":
            out[c] = value[c]
        elif name == "asinh":
            scale = (
                group.transform_scale[c, :, None, None]
                if is_3d else float(group.transform_scale[c, 0])
            )
            out[c] = np.ma.sinh(value[c]) * scale
        else:
            raise ValueError(f"未知 transform={name!r}")
    return out


def normalize_roundtrip(
    raw: np.ma.MaskedArray, group: NormGroup, is_3d: bool
) -> Tuple[np.ma.MaskedArray, np.ma.MaskedArray]:
    transformed = transform(raw, group, is_3d)
    if is_3d:
        mean = group.mean[:, :, None, None]
        safe_std = group.safe_std[:, :, None, None]
    else:
        mean = group.mean[:, 0, None, None]
        safe_std = group.safe_std[:, 0, None, None]
    normalized = (transformed - mean) / safe_std
    recovered = inverse_transform(
        normalized * safe_std + mean, group, is_3d
    )
    return normalized, recovered


def channel_summary(
    raw: np.ma.MaskedArray,
    normalized: np.ma.MaskedArray,
    recovered: np.ma.MaskedArray,
    atol: float,
    rtol: float,
) -> Dict[str, object]:
    raw = masked_float(raw)
    normalized = masked_float(normalized)
    recovered = masked_float(recovered)

    values = raw.compressed().astype(np.float64)
    norm_values = normalized.compressed().astype(np.float64)
    total = int(raw.size)
    valid = int(values.size)
    missing = total - valid

    if valid == 0:
        return {
            "total_count": total, "valid_count": 0,
            "missing_count": missing,
            "missing_fraction": missing / total if total else None,
            "raw_min": None, "raw_max": None,
            "raw_mean": None, "raw_std": None,
            "zero_fraction": None, "negative_fraction": None,
            "normalized_min": None, "normalized_max": None,
            "normalized_mean": None, "normalized_std": None,
            "roundtrip_max_abs_error": None,
            "roundtrip_max_rel_error": None,
            "roundtrip_violation_fraction": None,
        }

    raw_full = np.asarray(raw.filled(np.nan), dtype=np.float64)
    rec_full = np.asarray(recovered.filled(np.nan), dtype=np.float64)
    mask = np.isfinite(raw_full) & np.isfinite(rec_full)
    abs_error = np.abs(rec_full[mask] - raw_full[mask])
    tolerance = atol + rtol * np.abs(raw_full[mask])
    relative = abs_error / np.maximum(
        np.abs(raw_full[mask]), np.finfo(np.float64).tiny
    )

    return {
        "total_count": total,
        "valid_count": valid,
        "missing_count": missing,
        "missing_fraction": missing / total,
        "raw_min": float(np.min(values)),
        "raw_max": float(np.max(values)),
        "raw_mean": float(np.mean(values)),
        "raw_std": float(np.std(values, ddof=0)),
        "zero_fraction": float(np.mean(values == 0.0)),
        "negative_fraction": float(np.mean(values < 0.0)),
        "normalized_min": float(np.min(norm_values)),
        "normalized_max": float(np.max(norm_values)),
        "normalized_mean": float(np.mean(norm_values)),
        "normalized_std": float(np.std(norm_values, ddof=0)),
        "roundtrip_max_abs_error": (
            float(np.max(abs_error)) if abs_error.size else 0.0
        ),
        "roundtrip_max_rel_error": (
            float(np.max(relative)) if relative.size else 0.0
        ),
        "roundtrip_violation_fraction": (
            float(np.mean(abs_error > tolerance))
            if abs_error.size else 0.0
        ),
    }


def summarize_group(
    sample_id: str,
    split: str,
    role: str,
    raw: np.ma.MaskedArray,
    group: NormGroup,
    args: argparse.Namespace,
    issues: List[Issue],
) -> List[Dict[str, object]]:
    is_3d = EXPECTED_DIMS[group.name] == (
        "time", "lev", "lat", "lon"
    )
    normalized, recovered = normalize_roundtrip(raw, group, is_3d)
    rows: List[Dict[str, object]] = []

    for c, variable in enumerate(group.names):
        stats = channel_summary(
            raw[c], normalized[c], recovered[c],
            args.roundtrip_atol, args.roundtrip_rtol,
        )
        row = {
            "sample_id": sample_id,
            "split": split,
            "role": role,
            "group": group.name,
            "variable": variable,
            "units": group.units[c],
            "transform": group.transforms[c],
            "data_shape": "x".join(str(x) for x in raw[c].shape),
            "training_p01_min_across_levels": (
                float(np.nanmin(group.p01[c]))
                if np.isfinite(group.p01[c]).any() else None
            ),
            "training_p99_max_across_levels": (
                float(np.nanmax(group.p99[c]))
                if np.isfinite(group.p99[c]).any() else None
            ),
        }
        row.update(stats)
        rows.append(row)

        missing_fraction = stats["missing_fraction"]
        if (
            missing_fraction is not None
            and float(missing_fraction) > args.max_missing_warning
        ):
            issues.append(Issue(
                "WARNING", "MISSING_VALUES",
                f"缺测率={missing_fraction}，阈值={args.max_missing_warning}",
                sample_id, group.name, variable,
            ))

        violation = stats["roundtrip_violation_fraction"]
        if violation is not None and float(violation) > 0:
            issues.append(Issue(
                "ERROR", "ROUNDTRIP_FAILED",
                f"反归一化超出容差，违规比例={violation}，"
                f"最大绝对误差={stats['roundtrip_max_abs_error']}",
                sample_id, group.name, variable,
            ))

        should_nonnegative = (
            group.name in {"state", "emission3d", "emission2d"}
            or (
                group.name in {"met3d", "met2d"}
                and variable in NONNEGATIVE_MET_VARS
            )
        )
        raw_min = stats["raw_min"]
        if (
            should_nonnegative and raw_min is not None
            and float(raw_min) < args.negative_tolerance
        ):
            issues.append(Issue(
                "WARNING", "UNEXPECTED_NEGATIVE",
                f"理论非负变量最小值={raw_min}，"
                f"容许下限={args.negative_tolerance}",
                sample_id, group.name, variable,
            ))

    return rows


def check_time_match(
    actual: pd.Timestamp,
    expected: pd.Timestamp,
    sample_id: str,
    role: str,
    path: Path,
    time_index: int,
    issues: List[Issue],
) -> None:
    if actual != expected:
        issues.append(Issue(
            "ERROR", "TIME_MISMATCH",
            f"{role} CSV={expected.isoformat()}，"
            f"NetCDF {path.name}[{time_index}]={actual.isoformat()}",
            sample_id=sample_id,
        ))


def sample_report_row(
    row: pd.Series,
    input_nc_time: Optional[pd.Timestamp],
    target_nc_time: Optional[pd.Timestamp],
    status: str,
    message: str,
) -> Dict[str, object]:
    return {
        "sample_id": str(row["sample_id"]),
        "split": str(row["split"]),
        "selection_reason": str(row["_selection_reason"]),
        "input_time_csv": str(row["input_time_utc"]),
        "target_time_csv": str(row["target_time_utc"]),
        "input_time_netcdf": (
            input_nc_time.isoformat() if input_nc_time is not None else ""
        ),
        "target_time_netcdf": (
            target_nc_time.isoformat() if target_nc_time is not None else ""
        ),
        "input_file": str(row["input_file"]),
        "input_time_index": int(row["input_time_index"]),
        "target_file": str(row["target_file"]),
        "target_time_index": int(row["target_time_index"]),
        "hemco_mode": str(row["hemco_mode"]),
        "hemco_file": (
            "" if pd.isna(row["hemco_file"]) else str(row["hemco_file"])
        ),
        "hemco_time_index": (
            "" if pd.isna(row["hemco_time_index"])
            else int(row["hemco_time_index"])
        ),
        "is_cross_day": int(row["is_cross_day"]),
        "is_cross_month": int(row["is_cross_month"]),
        "status": status,
        "message": message,
    }


def check_one_sample(
    row: pd.Series,
    groups: Mapping[str, NormGroup],
    args: argparse.Namespace,
    issues: List[Issue],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    sample_id = str(row["sample_id"])
    split = str(row["split"])
    input_path = Path(row["_input_path"])
    target_path = Path(row["_target_path"])
    input_index = int(row["input_time_index"])
    target_index = int(row["target_time_index"])
    input_expected = utc_timestamp(row["_input_dt"])
    target_expected = utc_timestamp(row["_target_dt"])

    input_nc_time: Optional[pd.Timestamp] = None
    target_nc_time: Optional[pd.Timestamp] = None
    variable_rows: List[Dict[str, object]] = []

    logging.info(
        "检查 %s：%s -> %s（%s）",
        sample_id, input_expected, target_expected,
        row["_selection_reason"],
    )

    datasets: Dict[Path, nc.Dataset] = {}
    try:
        for path in {input_path, target_path}:
            datasets[path] = nc.Dataset(path, "r")

        input_ds = datasets[input_path]
        target_ds = datasets[target_path]

        input_nc_time = decode_time(input_ds, input_index, input_path)
        target_nc_time = decode_time(target_ds, target_index, target_path)

        check_time_match(
            input_nc_time, input_expected, sample_id,
            "input", input_path, input_index, issues,
        )
        check_time_match(
            target_nc_time, target_expected, sample_id,
            "target", target_path, target_index, issues,
        )

        actual_hours = (
            target_nc_time - input_nc_time
        ).total_seconds() / 3600.0
        if not math.isclose(actual_hours, 1.0, abs_tol=1e-12):
            issues.append(Issue(
                "ERROR", "NETCDF_LEAD_NOT_ONE_HOUR",
                f"NetCDF 真实间隔={actual_hours} 小时",
                sample_id=sample_id,
            ))

        input_coords = read_coords(input_ds, input_path)
        target_coords = read_coords(target_ds, target_path)
        compare_coords(
            input_coords, target_coords, sample_id,
            ("input", "target"), issues,
        )

        state_input: Optional[np.ma.MaskedArray] = None
        state_target: Optional[np.ma.MaskedArray] = None

        if "state" in groups or "delta_state" in groups:
            state_spec = (
                groups["state"] if "state" in groups
                else groups["delta_state"]
            )
            state_input = read_stack(
                input_ds, input_path, input_index,
                state_spec, EXPECTED_DIMS["state"],
            )
            state_target = read_stack(
                target_ds, target_path, target_index,
                state_spec, EXPECTED_DIMS["state"],
            )
            if state_input.shape != state_target.shape:
                raise ValueError(
                    f"状态 input/target 形状不一致："
                    f"{state_input.shape} vs {state_target.shape}"
                )

        if "state" in groups:
            assert state_input is not None and state_target is not None
            variable_rows.extend(summarize_group(
                sample_id, split, "input",
                state_input, groups["state"], args, issues,
            ))
            variable_rows.extend(summarize_group(
                sample_id, split, "target",
                state_target, groups["state"], args, issues,
            ))

        if "delta_state" in groups:
            assert state_input is not None and state_target is not None
            delta = np.ma.asarray(state_target) - np.ma.asarray(state_input)
            variable_rows.extend(summarize_group(
                sample_id, split, "target_minus_input",
                delta, groups["delta_state"], args, issues,
            ))

        if "met3d" in groups:
            data = read_stack(
                input_ds, input_path, input_index,
                groups["met3d"], EXPECTED_DIMS["met3d"],
            )
            variable_rows.extend(summarize_group(
                sample_id, split, "input",
                data, groups["met3d"], args, issues,
            ))

        if "met2d" in groups:
            data = read_stack(
                input_ds, input_path, input_index,
                groups["met2d"], EXPECTED_DIMS["met2d"],
            )
            variable_rows.extend(summarize_group(
                sample_id, split, "input",
                data, groups["met2d"], args, issues,
            ))

        if "emission3d" in groups or "emission2d" in groups:
            hemco_path_obj = row["_hemco_path"]
            if hemco_path_obj is None:
                raise ValueError("请求检查排放，但该样本没有 HEMCO 文件")
            hemco_path = Path(hemco_path_obj)
            if pd.isna(row["hemco_time_index"]):
                raise ValueError("请求检查排放，但 hemco_time_index 为空")
            hemco_index = int(row["hemco_time_index"])

            if hemco_path in datasets:
                hemco_ds = datasets[hemco_path]
                close_hemco = False
            else:
                hemco_ds = nc.Dataset(hemco_path, "r")
                close_hemco = True

            try:
                hemco_coords = read_coords(hemco_ds, hemco_path)
                compare_coords(
                    input_coords, hemco_coords, sample_id,
                    ("input", "HEMCO"), issues,
                )

                if "emission3d" in groups:
                    data = read_stack(
                        hemco_ds, hemco_path, hemco_index,
                        groups["emission3d"],
                        EXPECTED_DIMS["emission3d"],
                    )
                    variable_rows.extend(summarize_group(
                        sample_id, split, "input_forcing",
                        data, groups["emission3d"], args, issues,
                    ))

                if "emission2d" in groups:
                    data = read_stack(
                        hemco_ds, hemco_path, hemco_index,
                        groups["emission2d"],
                        EXPECTED_DIMS["emission2d"],
                    )
                    variable_rows.extend(summarize_group(
                        sample_id, split, "input_forcing",
                        data, groups["emission2d"], args, issues,
                    ))
            finally:
                if close_hemco:
                    hemco_ds.close()

        errors = [
            x for x in issues
            if x.sample_id == sample_id and x.severity == "ERROR"
        ]
        warnings = [
            x for x in issues
            if x.sample_id == sample_id and x.severity == "WARNING"
        ]
        status = "FAIL" if errors else "WARN" if warnings else "PASS"
        return (
            sample_report_row(
                row, input_nc_time, target_nc_time, status,
                f"errors={len(errors)}, warnings={len(warnings)}",
            ),
            variable_rows,
        )

    except Exception as exc:
        logging.exception("样本 %s 检查异常：%s", sample_id, exc)
        issues.append(Issue(
            "ERROR", "SAMPLE_EXCEPTION", str(exc),
            sample_id=sample_id,
        ))
        return (
            sample_report_row(
                row, input_nc_time, target_nc_time, "FAIL", str(exc)
            ),
            variable_rows,
        )
    finally:
        for dataset in datasets.values():
            dataset.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    if not 0 <= args.max_missing_warning <= 1:
        raise ValueError("--max-missing-warning 必须在 [0,1]")
    if args.roundtrip_atol < 0 or args.roundtrip_rtol < 0:
        raise ValueError("roundtrip 容差不能为负")

    index_csv = args.index_csv.resolve()
    npz_path = args.normalization_npz.resolve()
    data_dir = (
        args.data_dir.resolve()
        if args.data_dir is not None else index_csv.parent
    )

    index = load_index(index_csv, data_dir, args.split)
    norm_groups, norm_meta = load_normalization(npz_path, args.groups)
    selected, reason_map = choose_samples(index, args)

    if "state" in norm_groups and "delta_state" in norm_groups:
        if norm_groups["state"].names != norm_groups["delta_state"].names:
            raise ValueError(
                "state_names 与 delta_state_names 变量顺序不一致"
            )

    logging.info("索引样本数：%d", len(index))
    logging.info("本次抽查样本数：%d", len(selected))
    logging.info("groups：%s", args.groups)

    issues: List[Issue] = []
    sample_rows: List[Dict[str, object]] = []
    variable_rows: List[Dict[str, object]] = []
    started = datetime.now()

    for _, row in selected.iterrows():
        sample_row, values = check_one_sample(
            row, norm_groups, args, issues
        )
        sample_rows.append(sample_row)
        variable_rows.extend(values)

    elapsed = datetime.now() - started
    sample_df = pd.DataFrame(sample_rows)
    variable_df = pd.DataFrame(variable_rows)
    issue_df = pd.DataFrame([x.as_dict() for x in issues])
    if issue_df.empty:
        issue_df = pd.DataFrame(columns=[
            "severity", "code", "message",
            "sample_id", "group", "variable",
        ])

    error_count = sum(x.severity == "ERROR" for x in issues)
    warning_count = sum(x.severity == "WARNING" for x in issues)
    overall = (
        "FAIL" if error_count else
        "WARN" if warning_count else
        "PASS"
    )
    status_counts = (
        sample_df["status"].value_counts().to_dict()
        if not sample_df.empty else {}
    )

    code_counts: Dict[str, int] = {}
    severity_counts: Dict[str, int] = {}
    for issue in issues:
        code_counts[issue.code] = code_counts.get(issue.code, 0) + 1
        severity_counts[issue.severity] = (
            severity_counts.get(issue.severity, 0) + 1
        )

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else npz_path.parent / "pair_checks"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output_prefix:
        prefix = args.output_prefix
    else:
        name = index_csv.stem
        if name.startswith("sample_index_"):
            name = name[len("sample_index_"):]
        prefix = f"hourly_pair_check_{name}_{args.split}"

    samples_path = output_dir / f"{prefix}.samples.csv"
    variables_path = output_dir / f"{prefix}.variables.csv"
    issues_path = output_dir / f"{prefix}.issues.csv"
    summary_path = output_dir / f"{prefix}.summary.json"

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": Path(__file__).name,
        "overall_status": overall,
        "source_index_csv": str(index_csv),
        "normalization_npz": str(npz_path),
        "data_dir": str(data_dir),
        "selected_split": args.split,
        "index_sample_count": int(len(index)),
        "checked_sample_count": int(len(selected)),
        "checked_sample_ids": selected["sample_id"].astype(str).tolist(),
        "selection_reasons": reason_map,
        "groups_checked": list(args.groups),
        "normalization_metadata": norm_meta,
        "sample_status_counts": {
            str(k): int(v) for k, v in status_counts.items()
        },
        "error_count": int(error_count),
        "warning_count": int(warning_count),
        "issue_counts_by_code": dict(sorted(code_counts.items())),
        "issue_counts_by_severity": dict(sorted(severity_counts.items())),
        "thresholds": {
            "max_missing_warning": args.max_missing_warning,
            "roundtrip_atol": args.roundtrip_atol,
            "roundtrip_rtol": args.roundtrip_rtol,
            "negative_tolerance": args.negative_tolerance,
        },
        "time_semantics": (
            "00:30 等时间戳表示逐小时平均窗口中心；"
            "00:30 -> 01:30 是严格一小时样本。"
        ),
        "outputs": {
            "samples_csv": str(samples_path),
            "variables_csv": str(variables_path),
            "issues_csv": str(issues_path),
            "summary_json": str(summary_path),
        },
        "elapsed_seconds": elapsed.total_seconds(),
    }

    for path in (
        samples_path, variables_path, issues_path, summary_path
    ):
        validate_output(path, args.overwrite)

    write_csv(samples_path, sample_df, overwrite=True)
    write_csv(variables_path, variable_df, overwrite=True)
    write_csv(issues_path, issue_df, overwrite=True)
    write_json(summary_path, summary, overwrite=True)

    print("\n========== 逐小时样本检查完成 ==========")
    print(f"索引样本数          : {len(index)}")
    print(f"本次抽查样本数      : {len(selected)}")
    print(f"样本状态            : {status_counts}")
    print(f"ERROR               : {error_count}")
    print(f"WARNING             : {warning_count}")
    print(f"总体状态            : {overall}")
    print(f"样本报告            : {samples_path}")
    print(f"变量报告            : {variables_path}")
    print(f"问题报告            : {issues_path}")
    print(f"摘要                : {summary_path}")
    print(f"运行时间            : {elapsed}")
    print("========================================")

    if error_count:
        return 1
    if args.strict and warning_count:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        logging.error("用户中断")
        raise SystemExit(130)
    except Exception as exc:
        logging.exception("逐小时样本检查失败：%s", exc)
        raise SystemExit(1)

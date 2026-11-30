#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_geoschem_dataset.py

把 01 生成的逐小时样本索引、每日 GEOS-Chem NetCDF 和 02 生成的训练集
归一化 NPZ 封装为 PyTorch Dataset/DataLoader。

默认任务：

    X(t), M(t), E(t) -> ΔX(t)
    ΔX(t) = X(t+1) - X(t)

模型最终重建：

    X_pred(t+1) = X(t) + ΔX_pred(t)

支持三种输入方案：

    M1: state
    M2: state + met3d + met2d
    M3: state + met3d + met2d + emission3d + emission2d

核心设计：
1. 变量名与通道顺序只从 normalization NPZ 读取，不在 Dataset 中另写一套。
2. 三维变量保持 [channel, lev, lat, lon]；二维变量保持 [channel, lat, lon]。
3. 不在 CPU Dataset 中把二维场广播到 47 层，避免显著增加内存和 I/O。
4. 状态、气象和标签使用训练统计做 z-score；排放先按 NPZ 指定的
   none/asinh 变换，再做 z-score。
5. NetCDF 文件句柄使用每个 DataLoader worker 独立的 LRU 缓存。
6. Linux fork、spawn 和单进程模式下均避免跨进程共享已打开的 NetCDF 句柄。
7. 默认发现缺测或非有限值即报错；也可选择把归一化后的无效值填为 0。
8. 提供 NumPy/Torch 的归一化与反归一化接口，供训练和 rollout 使用。

依赖：
    Python >= 3.9
    numpy
    pandas
    netCDF4
    torch
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import netCDF4 as nc
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info


# =============================================================================
# 1. 常量
# =============================================================================

REQUIRED_INDEX_COLUMNS = {
    "sample_id",
    "split",
    "input_time_utc",
    "target_time_utc",
    "lead_hours",
    "input_file",
    "input_time_index",
    "target_file",
    "target_time_index",
    "hemco_mode",
    "hemco_file",
    "hemco_time_index",
    "input_hour",
    "input_month_key",
    "is_cross_day",
    "is_cross_month",
}

EXPECTED_DIMS: Mapping[str, Tuple[str, ...]] = {
    "state": ("time", "lev", "lat", "lon"),
    "delta_state": ("time", "lev", "lat", "lon"),
    "met3d": ("time", "lev", "lat", "lon"),
    "met2d": ("time", "lat", "lon"),
    "emission3d": ("time", "lev", "lat", "lon"),
    "emission2d": ("time", "lat", "lon"),
}

INPUT_MODE_GROUPS: Mapping[str, Tuple[str, ...]] = {
    "m1": ("state",),
    "m2": ("state", "met3d", "met2d"),
    "m3": (
        "state",
        "met3d",
        "met2d",
        "emission3d",
        "emission2d",
    ),
}

VALID_TARGET_KINDS = {"delta", "state", "both"}
VALID_MISSING_POLICIES = {"error", "zero"}

PathLike = Union[str, Path]
ArrayLike = Union[np.ndarray, np.ma.MaskedArray]


# =============================================================================
# 2. 数据结构
# =============================================================================

@dataclass(frozen=True)
class GroupStats:
    """一个归一化变量组的元数据和统计量。"""

    name: str
    names: Tuple[str, ...]
    units: Tuple[str, ...]
    transforms: Tuple[str, ...]
    transform_scale: np.ndarray
    mean: np.ndarray
    safe_std: np.ndarray

    @property
    def n_channels(self) -> int:
        return len(self.names)

    @property
    def n_levels(self) -> int:
        return int(self.mean.shape[1])

    @property
    def is_3d(self) -> bool:
        return self.n_levels > 1


@dataclass(frozen=True)
class SampleRecord:
    """索引 CSV 中一个样本的轻量、可序列化表示。"""

    sample_id: str
    split: str
    input_time_utc: str
    target_time_utc: str
    input_path: Path
    input_time_index: int
    target_path: Path
    target_time_index: int
    hemco_mode: str
    hemco_path: Optional[Path]
    hemco_time_index: Optional[int]
    input_hour: int
    input_month_key: str
    is_cross_day: int
    is_cross_month: int


@dataclass(frozen=True)
class GridInfo:
    lev: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (int(self.lev.size), int(self.lat.size), int(self.lon.size))


# =============================================================================
# 3. 通用函数
# =============================================================================

def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def resolve_path(value: object, data_dir: Path) -> Path:
    path = Path(str(value))
    return (path if path.is_absolute() else data_dir / path).resolve()



def masked_float(data: ArrayLike) -> np.ma.MaskedArray:
    """统一处理 NetCDF masked array、NaN 和 Inf。"""
    masked = np.ma.asarray(data)
    values = np.asarray(masked.filled(np.nan), dtype=np.float64)
    mask = np.ma.getmaskarray(masked) | ~np.isfinite(values)
    return np.ma.array(values, mask=mask, copy=False)


def finite_summary(tensor: torch.Tensor) -> Dict[str, object]:
    values = tensor.detach()
    finite = torch.isfinite(values)
    count = int(values.numel())
    valid = int(finite.sum().item())
    if valid == 0:
        return {
            "shape": list(values.shape),
            "dtype": str(values.dtype),
            "valid": 0,
            "total": count,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
        }
    selected = values[finite].to(torch.float64)
    return {
        "shape": list(values.shape),
        "dtype": str(values.dtype),
        "valid": valid,
        "total": count,
        "min": float(selected.min().item()),
        "max": float(selected.max().item()),
        "mean": float(selected.mean().item()),
        "std": float(selected.std(unbiased=False).item()),
    }


def parse_optional_positive_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("裁剪阈值必须为有限正数")
    return number


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


# =============================================================================
# 4. 归一化统计
# =============================================================================

class NormalizationBundle:
    """
    读取并验证 02_compute_normalization_stats.py 生成的 NPZ。

    Dataset 内部使用 NumPy 接口；训练和 rollout 可使用 Torch 接口。
    """

    META_KEYS = (
        "format_version",
        "source_index_csv",
        "data_dir",
        "split",
        "state_time_scope",
        "std_definition",
        "lev_long_name",
        "lev_units",
        "lev_positive",
    )

    def __init__(self, path: PathLike, groups: Iterable[str]) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"归一化 NPZ 不存在：{self.path}")

        requested = tuple(dict.fromkeys(str(x) for x in groups))
        if not requested:
            raise ValueError("至少需要一个归一化 group")

        self.groups: Dict[str, GroupStats] = {}
        self.metadata: Dict[str, object] = {}
        self.lev = np.asarray([], dtype=np.float64)
        self._torch_stats_cache: Dict[Tuple[str, str, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        with np.load(self.path, allow_pickle=False) as z:
            for key in self.META_KEYS:
                if key in z.files:
                    value = z[key].astype(str).tolist()
                    self.metadata[key] = value[0] if len(value) == 1 else value
            if "lev" in z.files:
                self.lev = np.asarray(z["lev"], dtype=np.float64)

            for group_name in requested:
                self.groups[group_name] = self._load_group(z, group_name)

        self._validate_cross_group_consistency()

    @staticmethod
    def _load_group(z: Mapping[str, np.ndarray], name: str) -> GroupStats:
        required = [
            f"{name}_{key}"
            for key in (
                "names",
                "units",
                "transform",
                "transform_scale",
                "mean",
                "safe_std",
            )
        ]
        missing = [key for key in required if key not in z]
        if missing:
            raise KeyError(f"归一化 NPZ 缺少：{missing}")

        names = tuple(np.asarray(z[f"{name}_names"]).astype(str).tolist())
        units = tuple(np.asarray(z[f"{name}_units"]).astype(str).tolist())
        transforms = tuple(
            np.asarray(z[f"{name}_transform"]).astype(str).tolist()
        )
        scale = np.asarray(z[f"{name}_transform_scale"], dtype=np.float64)
        mean = np.asarray(z[f"{name}_mean"], dtype=np.float64)
        safe_std = np.asarray(z[f"{name}_safe_std"], dtype=np.float64)

        if mean.ndim != 2 or mean.shape[0] != len(names):
            raise ValueError(
                f"{name}_mean 应为 [channel,level]，实际 {mean.shape}"
            )
        for label, array in (("transform_scale", scale), ("safe_std", safe_std)):
            if array.shape != mean.shape:
                raise ValueError(
                    f"{name}_{label} 形状={array.shape}，预期={mean.shape}"
                )
        if len(names) == 0:
            raise ValueError(f"{name}_names 为空")
        if len(set(names)) != len(names):
            raise ValueError(f"{name}_names 存在重复变量")
        if len(units) != len(names) or len(transforms) != len(names):
            raise ValueError(f"{name} 字符串元数据长度不一致")
        if not np.all(np.isfinite(mean)):
            raise ValueError(f"{name}_mean 含非有限值")
        if not np.all(np.isfinite(safe_std)) or np.any(safe_std <= 0):
            raise ValueError(f"{name}_safe_std 必须全部为有限正值")
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError(f"{name}_transform_scale 必须全部为有限正值")

        allowed = {"none", "asinh"}
        unknown = sorted(set(transforms) - allowed)
        if unknown:
            raise ValueError(f"{name} 出现未知 transform：{unknown}")
        if name not in {"emission3d", "emission2d"} and set(transforms) != {"none"}:
            raise ValueError(
                f"当前 Dataset 预期非排放组 transform=none，"
                f"但 {name}={sorted(set(transforms))}"
            )

        return GroupStats(
            name=name,
            names=names,
            units=units,
            transforms=transforms,
            transform_scale=scale,
            mean=mean,
            safe_std=safe_std,
        )

    def _validate_cross_group_consistency(self) -> None:
        state = self.groups.get("state")
        delta = self.groups.get("delta_state")
        if state is not None and delta is not None:
            if state.names != delta.names:
                raise ValueError(
                    "state_names 与 delta_state_names 顺序不一致"
                )
            if state.mean.shape != delta.mean.shape:
                raise ValueError(
                    "state 与 delta_state 的 [channel,level] 形状不一致"
                )

        for name in ("state", "delta_state", "met3d", "emission3d"):
            group = self.groups.get(name)
            if group is not None and self.lev.size > 0:
                if group.n_levels != self.lev.size:
                    raise ValueError(
                        f"{name} 层数={group.n_levels}，lev 长度={self.lev.size}"
                    )
        for name in ("met2d", "emission2d"):
            group = self.groups.get(name)
            if group is not None and group.n_levels != 1:
                raise ValueError(f"{name} 的统计第二维必须为 1")

    def __getstate__(self) -> Dict[str, object]:
        state = self.__dict__.copy()
        state["_torch_stats_cache"] = {}
        return state

    def __contains__(self, name: str) -> bool:
        return name in self.groups

    def __getitem__(self, name: str) -> GroupStats:
        return self.groups[name]

    @staticmethod
    def _numpy_views(group: GroupStats, ndim: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if group.is_3d:
            if ndim != 4:
                raise ValueError(
                    f"{group.name} 数据应为 [C,L,Y,X]，实际 ndim={ndim}"
                )
            return (
                group.mean[:, :, None, None],
                group.safe_std[:, :, None, None],
                group.transform_scale[:, :, None, None],
            )
        if ndim != 3:
            raise ValueError(
                f"{group.name} 数据应为 [C,Y,X]，实际 ndim={ndim}"
            )
        return (
            group.mean[:, 0, None, None],
            group.safe_std[:, 0, None, None],
            group.transform_scale[:, 0, None, None],
        )

    def encode_numpy(self, name: str, raw: ArrayLike) -> np.ma.MaskedArray:
        group = self.groups[name]
        data = masked_float(raw)
        if data.shape[0] != group.n_channels:
            raise ValueError(
                f"{name} 通道数={data.shape[0]}，预期={group.n_channels}"
            )
        mean, safe_std, scale = self._numpy_views(group, data.ndim)

        transformed = np.ma.empty(data.shape, dtype=np.float64)
        transformed.mask = np.ma.getmaskarray(data).copy()
        for channel, transform_name in enumerate(group.transforms):
            if transform_name == "none":
                transformed[channel] = data[channel]
            elif transform_name == "asinh":
                transformed[channel] = np.ma.arcsinh(
                    data[channel] / scale[channel]
                )
            else:  # 已在读取时验证；保留防御性分支。
                raise ValueError(
                    f"{name}/{group.names[channel]} 未知 transform={transform_name}"
                )
        return (transformed - mean) / safe_std

    def decode_numpy(self, name: str, normalized: ArrayLike) -> np.ma.MaskedArray:
        group = self.groups[name]
        data = masked_float(normalized)
        if data.shape[0] != group.n_channels:
            raise ValueError(
                f"{name} 通道数={data.shape[0]}，预期={group.n_channels}"
            )
        mean, safe_std, scale = self._numpy_views(group, data.ndim)
        transformed = data * safe_std + mean

        raw = np.ma.empty(data.shape, dtype=np.float64)
        raw.mask = np.ma.getmaskarray(data).copy()
        for channel, transform_name in enumerate(group.transforms):
            if transform_name == "none":
                raw[channel] = transformed[channel]
            elif transform_name == "asinh":
                raw[channel] = (
                    np.ma.sinh(transformed[channel]) * scale[channel]
                )
            else:
                raise ValueError(
                    f"{name}/{group.names[channel]} 未知 transform={transform_name}"
                )
        return raw

    @staticmethod
    def _infer_channel_axis(
        tensor: torch.Tensor, n_channels: int, is_3d: bool
    ) -> int:
        # 优先按约定的无 batch / 有 batch 张量阶数判断，避免 batch_size
        # 恰好等于通道数时误把 batch 轴识别为通道轴。
        if is_3d:
            if tensor.ndim == 4 and tensor.shape[0] == n_channels:
                return 0
            if tensor.ndim == 5 and tensor.shape[1] == n_channels:
                return 1
        else:
            if tensor.ndim == 3 and tensor.shape[0] == n_channels:
                return 0
            if tensor.ndim == 4 and tensor.shape[1] == n_channels:
                return 1

        candidates = [
            axis for axis, size in enumerate(tensor.shape)
            if size == n_channels
        ]
        if not candidates:
            raise ValueError(
                f"无法在形状 {tuple(tensor.shape)} 中找到通道数 {n_channels}"
            )
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(
            f"形状 {tuple(tensor.shape)} 中通道轴存在歧义；"
            "请显式传入 channel_axis"
        )

    def _torch_stats(
        self,
        name: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (name, str(device), str(dtype))
        cached = self._torch_stats_cache.get(key)
        if cached is not None:
            return cached
        group = self.groups[name]
        values = (
            torch.as_tensor(group.mean, device=device, dtype=dtype),
            torch.as_tensor(group.safe_std, device=device, dtype=dtype),
            torch.as_tensor(group.transform_scale, device=device, dtype=dtype),
        )
        self._torch_stats_cache[key] = values
        return values

    @staticmethod
    def _reshape_torch_stats(
        array: torch.Tensor,
        tensor_ndim: int,
        channel_axis: int,
        is_3d: bool,
    ) -> torch.Tensor:
        shape = [1] * tensor_ndim
        shape[channel_axis] = int(array.shape[0])
        if is_3d:
            level_axis = channel_axis + 1
            if level_axis >= tensor_ndim:
                raise ValueError("三维组缺少 level 轴")
            shape[level_axis] = int(array.shape[1])
            return array.reshape(shape)
        return array[:, 0].reshape(shape)

    def encode_tensor(
        self,
        name: str,
        raw: torch.Tensor,
        channel_axis: Optional[int] = None,
    ) -> torch.Tensor:
        group = self.groups[name]
        if channel_axis is None:
            channel_axis = self._infer_channel_axis(raw, group.n_channels, group.is_3d)
        mean, safe_std, scale = self._torch_stats(name, raw.device, raw.dtype)
        mean_v = self._reshape_torch_stats(mean, raw.ndim, channel_axis, group.is_3d)
        std_v = self._reshape_torch_stats(safe_std, raw.ndim, channel_axis, group.is_3d)
        scale_v = self._reshape_torch_stats(scale, raw.ndim, channel_axis, group.is_3d)

        if set(group.transforms) == {"none"}:
            transformed = raw
        elif set(group.transforms) == {"asinh"}:
            transformed = torch.asinh(raw / scale_v)
        else:
            channels: List[torch.Tensor] = []
            for index, transform_name in enumerate(group.transforms):
                piece = raw.select(channel_axis, index)
                scale_piece = scale_v.select(channel_axis, index)
                if transform_name == "none":
                    channels.append(piece)
                elif transform_name == "asinh":
                    channels.append(torch.asinh(piece / scale_piece))
                else:
                    raise ValueError(f"未知 transform={transform_name}")
            transformed = torch.stack(channels, dim=channel_axis)
        return (transformed - mean_v) / std_v

    def decode_tensor(
        self,
        name: str,
        normalized: torch.Tensor,
        channel_axis: Optional[int] = None,
    ) -> torch.Tensor:
        group = self.groups[name]
        if channel_axis is None:
            channel_axis = self._infer_channel_axis(
                normalized, group.n_channels, group.is_3d
            )
        mean, safe_std, scale = self._torch_stats(
            name, normalized.device, normalized.dtype
        )
        mean_v = self._reshape_torch_stats(
            mean, normalized.ndim, channel_axis, group.is_3d
        )
        std_v = self._reshape_torch_stats(
            safe_std, normalized.ndim, channel_axis, group.is_3d
        )
        scale_v = self._reshape_torch_stats(
            scale, normalized.ndim, channel_axis, group.is_3d
        )
        transformed = normalized * std_v + mean_v

        if set(group.transforms) == {"none"}:
            return transformed
        if set(group.transforms) == {"asinh"}:
            return torch.sinh(transformed) * scale_v

        channels: List[torch.Tensor] = []
        for index, transform_name in enumerate(group.transforms):
            piece = transformed.select(channel_axis, index)
            scale_piece = scale_v.select(channel_axis, index)
            if transform_name == "none":
                channels.append(piece)
            elif transform_name == "asinh":
                channels.append(torch.sinh(piece) * scale_piece)
            else:
                raise ValueError(f"未知 transform={transform_name}")
        return torch.stack(channels, dim=channel_axis)

    def reconstruct_next_state_tensor(
        self,
        state_normalized: torch.Tensor,
        delta_normalized: torch.Tensor,
        channel_axis: Optional[int] = None,
    ) -> torch.Tensor:
        """把归一化 X(t) 和归一化 ΔX 还原为原始量纲 X(t+1)。"""
        state = self.decode_tensor(
            "state", state_normalized, channel_axis=channel_axis
        )
        delta = self.decode_tensor(
            "delta_state", delta_normalized, channel_axis=channel_axis
        )
        return state + delta

    def summary(self) -> Dict[str, object]:
        return {
            "path": str(self.path),
            "metadata": self.metadata,
            "lev_count": int(self.lev.size),
            "groups": {
                name: {
                    "channels": group.n_channels,
                    "levels": group.n_levels,
                    "variables": list(group.names),
                    "transforms": sorted(set(group.transforms)),
                }
                for name, group in self.groups.items()
            },
        }


# =============================================================================
# 5. NetCDF 句柄缓存
# =============================================================================

class NetCDFFileCache:
    """每个进程独立的只读 NetCDF LRU 文件句柄缓存。"""

    def __init__(self, max_open_files: int) -> None:
        if max_open_files <= 0:
            raise ValueError("max_open_files 必须为正整数")
        self.max_open_files = int(max_open_files)
        self._datasets: "OrderedDict[Path, nc.Dataset]" = OrderedDict()
        self._owner_pid = os.getpid()

    def _reset_if_process_changed(self) -> None:
        current = os.getpid()
        if current != self._owner_pid:
            # fork 后子进程不能继续复用父进程已经打开的 HDF5/NetCDF 句柄。
            self.close()
            self._owner_pid = current

    def get(self, path: Path) -> nc.Dataset:
        self._reset_if_process_changed()
        key = path.resolve()
        dataset = self._datasets.pop(key, None)
        if dataset is not None:
            self._datasets[key] = dataset
            return dataset

        dataset = nc.Dataset(str(key), mode="r")
        self._datasets[key] = dataset
        while len(self._datasets) > self.max_open_files:
            _, oldest = self._datasets.popitem(last=False)
            oldest.close()
        return dataset

    def close(self) -> None:
        while self._datasets:
            _, dataset = self._datasets.popitem(last=False)
            try:
                dataset.close()
            except Exception:
                pass

    def __len__(self) -> int:
        return len(self._datasets)


# =============================================================================
# 6. 索引读取
# =============================================================================

def load_records(
    index_csv: Path,
    data_dir: Path,
    split: str,
    require_hemco: bool,
    sample_stride: int,
    max_samples: Optional[int],
    validate_files: bool,
) -> List[SampleRecord]:
    if not index_csv.is_file():
        raise FileNotFoundError(f"索引不存在：{index_csv}")
    if sample_stride <= 0:
        raise ValueError("sample_stride 必须为正整数")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples 必须为正整数")

    table = pd.read_csv(index_csv)
    missing = REQUIRED_INDEX_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(f"索引缺少字段：{sorted(missing)}")

    if split != "all":
        table = table[table["split"].astype(str) == split].copy()
        if table.empty:
            raise ValueError(f"索引中没有 split={split!r}")
    else:
        table = table.copy()

    table["_input_dt"] = pd.to_datetime(
        table["input_time_utc"], errors="raise", utc=True
    )
    table["_target_dt"] = pd.to_datetime(
        table["target_time_utc"], errors="raise", utc=True
    )
    lead = (
        table["_target_dt"] - table["_input_dt"]
    ).dt.total_seconds() / 3600.0
    if not np.allclose(lead.to_numpy(), 1.0, rtol=0.0, atol=1e-12):
        examples = table.loc[
            ~np.isclose(lead, 1.0, rtol=0.0, atol=1e-12),
            ["sample_id", "input_time_utc", "target_time_utc"],
        ].head()
        raise ValueError(
            "索引中存在非严格一小时样本，例如：\n"
            + examples.to_string(index=False)
        )
    if table["sample_id"].astype(str).duplicated().any():
        raise ValueError("索引中的 sample_id 不唯一")

    table = table.sort_values(
        ["_input_dt", "_target_dt"], kind="stable"
    ).iloc[::sample_stride]
    if max_samples is not None:
        table = table.iloc[:max_samples]
    table = table.reset_index(drop=True)
    if table.empty:
        raise ValueError("筛选后没有样本")

    records: List[SampleRecord] = []
    unique_paths: set[Path] = set()

    for row in table.itertuples(index=False):
        row_map = row._asdict()
        input_path = resolve_path(row_map["input_file"], data_dir)
        target_path = resolve_path(row_map["target_file"], data_dir)
        mode = str(row_map["hemco_mode"]).strip().lower()
        hemco_value = row_map["hemco_file"]
        hemco_path: Optional[Path]
        hemco_index: Optional[int]

        if mode == "omit" or pd.isna(hemco_value) or str(hemco_value).strip() == "":
            hemco_path = None
            hemco_index = None
        else:
            hemco_path = resolve_path(hemco_value, data_dir)
            index_value = row_map["hemco_time_index"]
            if pd.isna(index_value):
                raise ValueError(
                    f"样本 {row_map['sample_id']} 有 HEMCO 文件但时间下标为空"
                )
            hemco_index = int(index_value)

        if require_hemco and hemco_path is None:
            raise ValueError(
                f"M3 需要排放，但样本 {row_map['sample_id']} 的 hemco_mode={mode}"
            )

        records.append(
            SampleRecord(
                sample_id=str(row_map["sample_id"]),
                split=str(row_map["split"]),
                input_time_utc=str(row_map["input_time_utc"]),
                target_time_utc=str(row_map["target_time_utc"]),
                input_path=input_path,
                input_time_index=int(row_map["input_time_index"]),
                target_path=target_path,
                target_time_index=int(row_map["target_time_index"]),
                hemco_mode=mode,
                hemco_path=hemco_path,
                hemco_time_index=hemco_index,
                input_hour=int(row_map["input_hour"]),
                input_month_key=str(row_map["input_month_key"]),
                is_cross_day=int(row_map["is_cross_day"]),
                is_cross_month=int(row_map["is_cross_month"]),
            )
        )
        unique_paths.add(input_path)
        unique_paths.add(target_path)
        if require_hemco and hemco_path is not None:
            unique_paths.add(hemco_path)

    if validate_files:
        missing_paths = sorted(str(path) for path in unique_paths if not path.is_file())
        if missing_paths:
            raise FileNotFoundError(
                "索引引用的文件不存在，例如：\n"
                + "\n".join(missing_paths[:20])
            )

    return records


# =============================================================================
# 7. Dataset
# =============================================================================

class GEOSChemHourlyDataset(Dataset):
    """GEOS-Chem 逐小时 t -> t+1 PyTorch Dataset。"""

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

        input_mode = input_mode.lower()
        target_kind = target_kind.lower()
        missing_policy = missing_policy.lower()
        if input_mode not in INPUT_MODE_GROUPS:
            raise ValueError(
                f"input_mode 必须为 {sorted(INPUT_MODE_GROUPS)}"
            )
        if target_kind not in VALID_TARGET_KINDS:
            raise ValueError(
                f"target_kind 必须为 {sorted(VALID_TARGET_KINDS)}"
            )
        if missing_policy not in VALID_MISSING_POLICIES:
            raise ValueError(
                f"missing_policy 必须为 {sorted(VALID_MISSING_POLICIES)}"
            )
        for label, value in (("input_clip", input_clip), ("target_clip", target_clip)):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{label} 必须为有限正数或 None")
        if not isinstance(dtype, torch.dtype):
            raise TypeError("dtype 必须是 torch.dtype")

        self.index_csv = Path(index_csv).resolve()
        self.normalization_npz = Path(normalization_npz).resolve()
        self.split = split
        self.input_mode = input_mode
        self.target_kind = target_kind
        self.dtype = dtype
        self.max_open_files = int(max_open_files)
        self.missing_policy = missing_policy
        self.input_clip = input_clip
        self.target_clip = target_clip
        self.return_metadata = bool(return_metadata)
        self.return_raw_state = bool(return_raw_state)
        self.return_raw_target = bool(return_raw_target)

        requested_groups: List[str] = list(INPUT_MODE_GROUPS[input_mode])
        if target_kind in {"delta", "both"}:
            requested_groups.append("delta_state")
        # target=state 已经由输入组中的 state 统计覆盖。
        self.normalization = NormalizationBundle(
            self.normalization_npz,
            groups=requested_groups,
        )

        if data_dir is not None:
            self.data_dir = Path(data_dir).resolve()
        else:
            meta_dir = self.normalization.metadata.get("data_dir")
            self.data_dir = (
                Path(str(meta_dir)).resolve()
                if meta_dir
                else self.index_csv.parent.resolve()
            )
        if not self.data_dir.is_dir():
            raise NotADirectoryError(f"数据目录不存在：{self.data_dir}")

        self.records = load_records(
            index_csv=self.index_csv,
            data_dir=self.data_dir,
            split=split,
            require_hemco=input_mode == "m3",
            sample_stride=sample_stride,
            max_samples=max_samples,
            validate_files=validate_files,
        )

        self._cache = NetCDFFileCache(self.max_open_files)
        self.grid = self._inspect_schema() if validate_schema else self._read_grid_only()

    # ------------------------------------------------------------------
    # 生命周期与多进程
    # ------------------------------------------------------------------
    def close(self) -> None:
        self._cache.close()

    def reset_cache(self) -> None:
        self._cache.close()
        self._cache = NetCDFFileCache(self.max_open_files)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self) -> Dict[str, object]:
        state = self.__dict__.copy()
        cache = state.get("_cache")
        if isinstance(cache, NetCDFFileCache):
            cache.close()
        state["_cache"] = NetCDFFileCache(self.max_open_files)
        return state

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------
    def _read_grid_only(self) -> GridInfo:
        first = self.records[0]
        with nc.Dataset(str(first.input_path), mode="r") as ds:
            arrays: Dict[str, np.ndarray] = {}
            for name in ("lev", "lat", "lon"):
                if name not in ds.variables:
                    raise KeyError(f"{first.input_path.name} 缺少坐标 {name}")
                arrays[name] = np.asarray(ds.variables[name][:], dtype=np.float64)
        return GridInfo(
            lev=arrays["lev"], lat=arrays["lat"], lon=arrays["lon"]
        )

    @staticmethod
    def _validate_group_schema(
        ds: nc.Dataset,
        path: Path,
        group: GroupStats,
        expected_dims: Tuple[str, ...],
    ) -> Tuple[int, ...]:
        spatial_shape: Optional[Tuple[int, ...]] = None
        for variable_name in group.names:
            if variable_name not in ds.variables:
                raise KeyError(f"{path.name} 缺少变量 {variable_name}")
            variable = ds.variables[variable_name]
            if tuple(variable.dimensions) != expected_dims:
                raise ValueError(
                    f"{path.name}/{variable_name} 维度={variable.dimensions}，"
                    f"预期={expected_dims}"
                )
            shape = tuple(int(x) for x in variable.shape[1:])
            if spatial_shape is None:
                spatial_shape = shape
            elif shape != spatial_shape:
                raise ValueError(
                    f"{path.name}/{variable_name} 空间形状={shape}，"
                    f"预期={spatial_shape}"
                )
        assert spatial_shape is not None
        return spatial_shape

    @staticmethod
    def _read_coords(ds: nc.Dataset, path: Path) -> GridInfo:
        coords: Dict[str, np.ndarray] = {}
        for name in ("lev", "lat", "lon"):
            if name not in ds.variables:
                raise KeyError(f"{path.name} 缺少坐标 {name}")
            coords[name] = np.asarray(ds.variables[name][:], dtype=np.float64)
        return GridInfo(
            lev=coords["lev"], lat=coords["lat"], lon=coords["lon"]
        )

    @staticmethod
    def _compare_grid(left: GridInfo, right: GridInfo, labels: Tuple[str, str]) -> None:
        for name in ("lev", "lat", "lon"):
            a = np.asarray(getattr(left, name))
            b = np.asarray(getattr(right, name))
            if a.shape != b.shape:
                raise ValueError(
                    f"{labels[0]} 与 {labels[1]} 的 {name} 形状："
                    f"{a.shape} vs {b.shape}"
                )
            if not np.allclose(a, b, rtol=0.0, atol=1e-10):
                raise ValueError(
                    f"{labels[0]} 与 {labels[1]} 的 {name} 坐标不一致"
                )

    def _inspect_schema(self) -> GridInfo:
        first = self.records[0]
        with nc.Dataset(str(first.input_path), mode="r") as input_ds:
            grid = self._read_coords(input_ds, first.input_path)
            for group_name in INPUT_MODE_GROUPS[self.input_mode]:
                if group_name.startswith("emission"):
                    continue
                group = self.normalization[group_name]
                self._validate_group_schema(
                    input_ds,
                    first.input_path,
                    group,
                    EXPECTED_DIMS[group_name],
                )

        with nc.Dataset(str(first.target_path), mode="r") as target_ds:
            target_grid = self._read_coords(target_ds, first.target_path)
            self._compare_grid(grid, target_grid, ("input", "target"))
            self._validate_group_schema(
                target_ds,
                first.target_path,
                self.normalization["state"],
                EXPECTED_DIMS["state"],
            )

        if self.input_mode == "m3":
            assert first.hemco_path is not None
            with nc.Dataset(str(first.hemco_path), mode="r") as hemco_ds:
                hemco_grid = self._read_coords(hemco_ds, first.hemco_path)
                self._compare_grid(grid, hemco_grid, ("input", "HEMCO"))
                for group_name in ("emission3d", "emission2d"):
                    self._validate_group_schema(
                        hemco_ds,
                        first.hemco_path,
                        self.normalization[group_name],
                        EXPECTED_DIMS[group_name],
                    )

        if self.normalization.lev.size > 0:
            if not np.allclose(
                grid.lev,
                self.normalization.lev,
                rtol=0.0,
                atol=1e-10,
            ):
                raise ValueError("NetCDF lev 与 normalization NPZ 的 lev 不一致")
        return grid

    # ------------------------------------------------------------------
    # 读取与张量转换
    # ------------------------------------------------------------------
    @staticmethod
    def _read_stack(
        ds: nc.Dataset,
        path: Path,
        time_index: int,
        group: GroupStats,
        expected_dims: Tuple[str, ...],
    ) -> np.ma.MaskedArray:
        arrays: List[np.ma.MaskedArray] = []
        spatial_shape: Optional[Tuple[int, ...]] = None

        for variable_name in group.names:
            if variable_name not in ds.variables:
                raise KeyError(f"{path.name} 缺少变量 {variable_name}")
            variable = ds.variables[variable_name]
            if tuple(variable.dimensions) != expected_dims:
                raise ValueError(
                    f"{path.name}/{variable_name} 维度={variable.dimensions}，"
                    f"预期={expected_dims}"
                )
            if not 0 <= time_index < variable.shape[0]:
                raise IndexError(
                    f"{path.name}/{variable_name} 时间下标 {time_index} 越界，"
                    f"time={variable.shape[0]}"
                )
            data = masked_float(variable[time_index, ...])
            if spatial_shape is None:
                spatial_shape = tuple(data.shape)
            elif tuple(data.shape) != spatial_shape:
                raise ValueError(
                    f"{path.name}/{variable_name} 空间形状={data.shape}，"
                    f"预期={spatial_shape}"
                )
            arrays.append(data)

        stacked = np.ma.stack(arrays, axis=0)
        if group.is_3d:
            if stacked.ndim != 4:
                raise ValueError(
                    f"{group.name} 应为 [C,L,Y,X]，实际={stacked.shape}"
                )
            if stacked.shape[1] != group.n_levels:
                raise ValueError(
                    f"{group.name} 数据层数={stacked.shape[1]}，"
                    f"统计层数={group.n_levels}"
                )
        else:
            if stacked.ndim != 3:
                raise ValueError(
                    f"{group.name} 应为 [C,Y,X]，实际={stacked.shape}"
                )
        return stacked

    def _to_tensor(
        self,
        data: ArrayLike,
        *,
        key: str,
        clip: Optional[float],
    ) -> torch.Tensor:
        masked = masked_float(data)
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

    def _normalize_to_tensor(
        self,
        group_name: str,
        raw: ArrayLike,
        *,
        key: str,
        clip: Optional[float],
    ) -> torch.Tensor:
        normalized = self.normalization.encode_numpy(group_name, raw)
        return self._to_tensor(normalized, key=key, clip=clip)

    def _raw_to_tensor(self, raw: ArrayLike, *, key: str) -> torch.Tensor:
        return self._to_tensor(raw, key=key, clip=None)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        input_ds = self._cache.get(record.input_path)
        target_ds = self._cache.get(record.target_path)

        state_group = self.normalization["state"]
        state_raw = self._read_stack(
            input_ds,
            record.input_path,
            record.input_time_index,
            state_group,
            EXPECTED_DIMS["state"],
        )
        target_state_raw = self._read_stack(
            target_ds,
            record.target_path,
            record.target_time_index,
            state_group,
            EXPECTED_DIMS["state"],
        )

        output: Dict[str, object] = {
            "state": self._normalize_to_tensor(
                "state",
                state_raw,
                key=f"{record.sample_id}/state",
                clip=self.input_clip,
            )
        }

        if self.target_kind in {"delta", "both"}:
            delta_raw = np.ma.asarray(target_state_raw) - np.ma.asarray(state_raw)
            output["target_delta"] = self._normalize_to_tensor(
                "delta_state",
                delta_raw,
                key=f"{record.sample_id}/target_delta",
                clip=self.target_clip,
            )

        if self.target_kind in {"state", "both"}:
            output["target_state"] = self._normalize_to_tensor(
                "state",
                target_state_raw,
                key=f"{record.sample_id}/target_state",
                clip=self.target_clip,
            )

        if self.input_mode in {"m2", "m3"}:
            for group_name in ("met3d", "met2d"):
                group = self.normalization[group_name]
                raw = self._read_stack(
                    input_ds,
                    record.input_path,
                    record.input_time_index,
                    group,
                    EXPECTED_DIMS[group_name],
                )
                output[group_name] = self._normalize_to_tensor(
                    group_name,
                    raw,
                    key=f"{record.sample_id}/{group_name}",
                    clip=self.input_clip,
                )

        if self.input_mode == "m3":
            if record.hemco_path is None or record.hemco_time_index is None:
                raise ValueError(
                    f"样本 {record.sample_id} 缺少 HEMCO 引用"
                )
            hemco_ds = self._cache.get(record.hemco_path)
            for group_name in ("emission3d", "emission2d"):
                group = self.normalization[group_name]
                raw = self._read_stack(
                    hemco_ds,
                    record.hemco_path,
                    record.hemco_time_index,
                    group,
                    EXPECTED_DIMS[group_name],
                )
                output[group_name] = self._normalize_to_tensor(
                    group_name,
                    raw,
                    key=f"{record.sample_id}/{group_name}",
                    clip=self.input_clip,
                )

        if self.return_raw_state:
            output["raw_state"] = self._raw_to_tensor(
                state_raw, key=f"{record.sample_id}/raw_state"
            )
        if self.return_raw_target:
            output["raw_target_state"] = self._raw_to_tensor(
                target_state_raw,
                key=f"{record.sample_id}/raw_target_state",
            )

        if self.return_metadata:
            output["metadata"] = {
                "sample_id": record.sample_id,
                "split": record.split,
                "input_time_utc": record.input_time_utc,
                "target_time_utc": record.target_time_utc,
                "input_hour": record.input_hour,
                "input_month_key": record.input_month_key,
                "is_cross_day": record.is_cross_day,
                "is_cross_month": record.is_cross_month,
                "hemco_mode": record.hemco_mode,
            }

        return output

    # ------------------------------------------------------------------
    # 训练/评价辅助
    # ------------------------------------------------------------------
    def area_weights(self, normalized: bool = True) -> torch.Tensor:
        """返回 [lat,lon] 的 cos(latitude) 面积权重。"""
        weights = np.cos(np.deg2rad(self.grid.lat)).astype(np.float64)
        weights = np.maximum(weights, 0.0)
        array = np.broadcast_to(weights[:, None], (self.grid.lat.size, self.grid.lon.size)).copy()
        if normalized:
            mean = float(np.mean(array))
            if mean <= 0:
                raise ValueError("面积权重均值非正")
            array /= mean
        return torch.as_tensor(array, dtype=self.dtype)

    def summary(self) -> Dict[str, object]:
        first = self.records[0]
        last = self.records[-1]
        return {
            "index_csv": str(self.index_csv),
            "data_dir": str(self.data_dir),
            "normalization_npz": str(self.normalization_npz),
            "split": self.split,
            "input_mode": self.input_mode,
            "target_kind": self.target_kind,
            "samples": len(self),
            "time_start": first.input_time_utc,
            "time_end": last.target_time_utc,
            "grid_shape": list(self.grid.shape),
            "dtype": str(self.dtype),
            "missing_policy": self.missing_policy,
            "input_clip": self.input_clip,
            "target_clip": self.target_clip,
            "max_open_files_per_process": self.max_open_files,
            "return_metadata": self.return_metadata,
            "return_raw_state": self.return_raw_state,
            "return_raw_target": self.return_raw_target,
            "groups": {
                name: {
                    "channels": group.n_channels,
                    "levels": group.n_levels,
                    "variables": list(group.names),
                    "transforms": sorted(set(group.transforms)),
                }
                for name, group in self.normalization.groups.items()
            },
        }


# =============================================================================
# 8. DataLoader
# =============================================================================

def seed_worker(worker_id: int) -> None:
    """DataLoader worker 随机种子及 NetCDF 缓存初始化。"""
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
    dataset: GEOSChemHourlyDataset,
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
    """为 GEOSChemHourlyDataset 创建参数安全的 DataLoader。"""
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

    kwargs: Dict[str, object] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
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


# =============================================================================
# 9. CLI 自检
# =============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="检查 GEOS-Chem 逐小时 PyTorch Dataset/DataLoader。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--index-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--normalization-npz", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="train",
    )
    parser.add_argument(
        "--input-mode", choices=("m1", "m2", "m3"), default="m3"
    )
    parser.add_argument(
        "--target-kind",
        choices=("delta", "state", "both"),
        default="delta",
    )
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-open-files", type=int, default=8)
    parser.add_argument(
        "--missing-policy", choices=("error", "zero"), default="error"
    )
    parser.add_argument(
        "--input-clip",
        type=parse_optional_positive_float,
        default=None,
        help="对归一化输入做对称裁剪，例如 20；默认不裁剪",
    )
    parser.add_argument(
        "--target-clip",
        type=parse_optional_positive_float,
        default=None,
        help="对归一化标签做对称裁剪；正式实验通常保持不裁剪",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument(
        "--shuffle", action="store_true", help="仅用于检查训练 DataLoader"
    )
    parser.add_argument(
        "--benchmark-batches",
        type=int,
        default=2,
        help="实际读取并打印多少个 batch；0 表示只检查初始化",
    )
    parser.add_argument("--return-metadata", action="store_true")
    parser.add_argument("--return-raw-state", action="store_true")
    parser.add_argument("--return-raw-target", action="store_true")
    parser.add_argument("--no-validate-files", action="store_true")
    parser.add_argument("--no-validate-schema", action="store_true")
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def print_batch_summary(batch_index: int, batch: Mapping[str, object]) -> Dict[str, object]:
    print(f"\n--- batch {batch_index} ---")
    payload: Dict[str, object] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            info = finite_summary(value)
            payload[key] = info
            print(
                f"{key:20s} shape={tuple(value.shape)} "
                f"dtype={value.dtype} min={info['min']} max={info['max']}"
            )
        elif key == "metadata":
            payload[key] = "included"
            print(f"{key:20s} included")
        else:
            payload[key] = str(type(value))
            print(f"{key:20s} type={type(value)}")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    start = datetime.now()

    dataset = GEOSChemHourlyDataset(
        index_csv=args.index_csv,
        normalization_npz=args.normalization_npz,
        data_dir=args.data_dir,
        split=args.split,
        input_mode=args.input_mode,
        target_kind=args.target_kind,
        sample_stride=args.sample_stride,
        max_samples=args.max_samples,
        max_open_files=args.max_open_files,
        missing_policy=args.missing_policy,
        input_clip=args.input_clip,
        target_clip=args.target_clip,
        return_metadata=args.return_metadata,
        return_raw_state=args.return_raw_state,
        return_raw_target=args.return_raw_target,
        validate_files=not args.no_validate_files,
        validate_schema=not args.no_validate_schema,
    )

    summary = dataset.summary()
    batch_summaries: List[Dict[str, object]] = []

    print("\n========== GEOS-Chem Dataset ==========")
    print(f"索引                : {summary['index_csv']}")
    print(f"split               : {summary['split']}")
    print(f"输入模式            : {summary['input_mode'].upper()}")
    print(f"目标                : {summary['target_kind']}")
    print(f"样本数              : {summary['samples']}")
    print(f"网格 [lev,lat,lon]  : {summary['grid_shape']}")
    print(f"时间范围            : {summary['time_start']} -> {summary['time_end']}")
    print(f"dtype               : {summary['dtype']}")
    print(f"缺测策略            : {summary['missing_policy']}")
    print("groups              :")
    for name, group in summary["groups"].items():
        print(
            f"  {name:12s} channels={group['channels']:2d} "
            f"levels={group['levels']:2d} transform={group['transforms']}"
        )

    if args.benchmark_batches > 0:
        loader = make_dataloader(
            dataset,
            batch_size=args.batch_size,
            shuffle=args.shuffle,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            prefetch_factor=args.prefetch_factor,
            seed=args.seed,
        )
        for batch_index, batch in enumerate(loader, start=1):
            batch_summaries.append(print_batch_summary(batch_index, batch))
            if batch_index >= args.benchmark_batches:
                break

    elapsed = datetime.now() - start
    summary["batch_summaries"] = batch_summaries
    summary["elapsed_seconds"] = elapsed.total_seconds()

    if args.summary_json is not None:
        atomic_write_json(args.summary_json.resolve(), summary)
        print(f"摘要 JSON           : {args.summary_json.resolve()}")

    dataset.close()
    print(f"运行时间            : {elapsed}")
    print("=======================================")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        logging.error("用户中断")
        raise SystemExit(130)
    except Exception as exc:
        logging.exception("GEOS-Chem Dataset 检查失败：%s", exc)
        raise SystemExit(1)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_compute_normalization_stats.py

从 01_build_sample_index.py 生成的训练样本索引中，流式计算 GEOS-Chem
机器学习变量的归一化统计量。

核心原则
--------
1. 只使用训练集，避免验证集/测试集信息泄漏。
2. 不把大型 NetCDF 复制到内存；按文件、变量和小时块流式读取。
3. 三维变量按 GEOS-Chem 原生 lev 层分别统计。
4. 状态变量的统计时间范围默认取训练样本中 input 和 target 的并集，
   因而每个训练时刻只统计一次。
5. delta_state 统计使用严格的 X(t+1)-X(t) 样本对。
6. 气象和排放统计只使用模型输入时刻。
7. 均值、标准差、最小值、最大值、缺测率、零值率和负值率为精确流式统计；
   p01/p50/p99 使用有限容量的优先级蓄水池近似。
8. HEMCO 当前是月文件广播数据。默认每月只读取一次，并按该月训练样本数
   加权，所得均值/标准差等价于把同一月排放复制到每个训练小时后再统计。
9. 排放默认使用逐变量、逐层尺度的 asinh 变换：
       E' = asinh(E / scale)
   scale 根据原始排放的近似 p01/p99 和精确 min/max 自动确定。
10. 输出 NPZ（训练代码使用）、CSV（人工检查）和 JSON（元数据摘要）。

当前变量清单与 build_geoschem_hourly_daily.py 保持一致。
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import netCDF4 as nc
import numpy as np
import pandas as pd


# =============================================================================
# 1. 变量清单
# =============================================================================

STATE_VARS: List[str] = [
    "SpeciesConcVV_SO4",
    "SpeciesConcVV_NIT",
    "SpeciesConcVV_NH4",
    "SpeciesConcVV_BCPI",
    "SpeciesConcVV_BCPO",
    "SpeciesConcVV_OCPI",
    "SpeciesConcVV_OCPO",
    "SpeciesConcVV_DST1",
    "SpeciesConcVV_DST2",
    "SpeciesConcVV_DST3",
    "SpeciesConcVV_DST4",
    "SpeciesConcVV_SALA",
    "SpeciesConcVV_SALC",
    "SpeciesConcVV_SO2",
    "SpeciesConcVV_NH3",
    "SpeciesConcVV_HNO3",
    "SpeciesConcVV_NO",
    "SpeciesConcVV_NO2",
]

MET3D_VARS: List[str] = [
    "Met_U",
    "Met_V",
    "Met_OMEGA",
    "Met_T",
    "Met_SPHU",
    "Met_PMID",
    "Met_QL",
    "Met_QI",
    "Met_CLDF",
    "Met_BXHEIGHT",
    "Met_DELPDRY",
]

MET2D_VARS: List[str] = [
    "Met_PBLH",
    "Met_PHIS",
    "Met_TS",
    "Met_SUNCOS",
    "Met_PRECTOT",
    "Met_FRLAND",
    "Met_FROCEAN",
]

EMISSION3D_VARS: List[str] = [
    "EmisSO2_Total",
    "EmisNO_Total",
    "EmisNH3_Total",
    "EmisSO4_Total",
    "EmisBCPI_Total",
    "EmisBCPO_Total",
    "EmisOCPI_Total",
    "EmisOCPO_Total",
    "EmisSOAP_Total",
]

EMISSION2D_VARS: List[str] = [
    "EmisDST1_Total",
    "EmisDST2_Natural",
    "EmisDST3_Natural",
    "EmisDST4_Natural",
    "EmisSALA_Natural",
    "EmisSALC_Natural",
    "EmisDMS_Ocean",
    "EmisSO2_BioBurn",
    "EmisNO_BioBurn",
    "EmisNH3_BioBurn",
    "EmisBCPI_BioBurn",
    "EmisBCPO_BioBurn",
    "EmisOCPI_BioBurn",
    "EmisOCPO_BioBurn",
]

VALID_GROUPS = {
    "state",
    "delta_state",
    "met3d",
    "met2d",
    "emissions",
}

DEFAULT_GROUPS = "state,delta_state,met3d,met2d,emissions"

REQUIRED_INDEX_COLUMNS = {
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
    "input_month_key",
}


# =============================================================================
# 2. 数据结构
# =============================================================================


@dataclass(frozen=True)
class VariableMeta:
    name: str
    units: str
    long_name: str
    dimensions: Tuple[str, ...]
    n_levels: int
    level_axis_block: Optional[int]
    level_axis_record: Optional[int]


class RunningStats:
    """
    使用并行 Welford 合并公式进行精确流式统计。

    每个统计单元可以是：
      - 一个三维变量的某个 lev；
      - 一个二维变量整体。

    std 使用总体标准差：
        sqrt(M2 / N)
    这是归一化最常用的定义，不使用 N-1。
    """

    def __init__(self, n_units: int) -> None:
        self.n_units = int(n_units)
        self.total_count = np.zeros(self.n_units, dtype=np.int64)
        self.valid_count = np.zeros(self.n_units, dtype=np.int64)
        self.mean = np.zeros(self.n_units, dtype=np.float64)
        self.m2 = np.zeros(self.n_units, dtype=np.float64)
        self.minimum = np.full(self.n_units, np.inf, dtype=np.float64)
        self.maximum = np.full(self.n_units, -np.inf, dtype=np.float64)
        self.zero_count = np.zeros(self.n_units, dtype=np.int64)
        self.negative_count = np.zeros(self.n_units, dtype=np.int64)

    @staticmethod
    def _prepare(
        data: np.ndarray,
        level_axis: Optional[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        masked = np.ma.asarray(data)
        values = np.asarray(masked.filled(np.nan), dtype=np.float64)
        mask = np.ma.getmaskarray(masked) | ~np.isfinite(values)

        if level_axis is None:
            return values.reshape(1, -1), mask.reshape(1, -1)

        values = np.moveaxis(values, level_axis, 0)
        mask = np.moveaxis(mask, level_axis, 0)
        return values.reshape(values.shape[0], -1), mask.reshape(mask.shape[0], -1)

    def update(
        self,
        data: np.ndarray,
        *,
        level_axis: Optional[int],
        weight: int = 1,
    ) -> None:
        """
        更新统计。

        weight 表示当前数组在训练输入分布中重复出现多少次。
        对月尺度 HEMCO 排放，weight 等于该月训练样本小时数。
        """
        weight = int(weight)
        if weight <= 0:
            raise ValueError(f"weight 必须为正整数，收到 {weight}")

        values_2d, mask_2d = self._prepare(data, level_axis)
        if values_2d.shape[0] != self.n_units:
            raise ValueError(
                f"统计单元数不一致：预期 {self.n_units}，"
                f"实际 {values_2d.shape[0]}"
            )

        for unit in range(self.n_units):
            all_values = values_2d[unit]
            invalid = mask_2d[unit]

            self.total_count[unit] += int(all_values.size) * weight

            valid = all_values[~invalid]
            if valid.size == 0:
                continue

            batch_count = int(valid.size) * weight
            batch_mean = float(np.mean(valid, dtype=np.float64))
            centered = valid - batch_mean
            batch_m2 = float(np.dot(centered, centered)) * weight

            old_count = int(self.valid_count[unit])
            new_count = old_count + batch_count

            if old_count == 0:
                self.mean[unit] = batch_mean
                self.m2[unit] = batch_m2
            else:
                delta = batch_mean - self.mean[unit]
                self.mean[unit] += delta * (batch_count / new_count)
                self.m2[unit] += (
                    batch_m2
                    + delta * delta * old_count * batch_count / new_count
                )

            self.valid_count[unit] = new_count
            self.minimum[unit] = min(
                self.minimum[unit], float(np.min(valid))
            )
            self.maximum[unit] = max(
                self.maximum[unit], float(np.max(valid))
            )
            self.zero_count[unit] += int(np.count_nonzero(valid == 0.0)) * weight
            self.negative_count[unit] += (
                int(np.count_nonzero(valid < 0.0)) * weight
            )

    def finalize(self, std_floor: float) -> Dict[str, np.ndarray]:
        count = self.valid_count.copy()
        total = self.total_count.copy()

        mean = self.mean.copy()
        variance = np.full(self.n_units, np.nan, dtype=np.float64)
        valid_units = count > 0
        variance[valid_units] = self.m2[valid_units] / count[valid_units]
        variance = np.maximum(variance, 0.0)
        std = np.sqrt(variance)

        minimum = self.minimum.copy()
        maximum = self.maximum.copy()
        minimum[~valid_units] = np.nan
        maximum[~valid_units] = np.nan
        mean[~valid_units] = np.nan

        safe_std = std.copy()
        bad_std = (~np.isfinite(safe_std)) | (safe_std <= std_floor)
        safe_std[bad_std] = 1.0

        missing_count = total - count
        missing_fraction = np.full(self.n_units, np.nan, dtype=np.float64)
        nonempty_total = total > 0
        missing_fraction[nonempty_total] = (
            missing_count[nonempty_total] / total[nonempty_total]
        )

        zero_fraction = np.full(self.n_units, np.nan, dtype=np.float64)
        negative_fraction = np.full(self.n_units, np.nan, dtype=np.float64)
        zero_fraction[valid_units] = (
            self.zero_count[valid_units] / count[valid_units]
        )
        negative_fraction[valid_units] = (
            self.negative_count[valid_units] / count[valid_units]
        )

        return {
            "count": count,
            "total_count": total,
            "missing_count": missing_count,
            "mean": mean,
            "variance": variance,
            "std": std,
            "safe_std": safe_std,
            "min": minimum,
            "max": maximum,
            "missing_fraction": missing_fraction,
            "zero_fraction": zero_fraction,
            "negative_fraction": negative_fraction,
        }


class PriorityReservoir:
    """
    有限容量的近似分位数采样器。

    每次更新先从每个垂直层随机抽取少量空间点，再为候选值生成优先级。
    对 weight > 1 的 HEMCO 月场，使用加权优先级，使训练小时较多的月份
    在蓄水池中具有更高代表性。

    该采样只影响 p01/p50/p99；均值和标准差仍是精确流式统计。
    """

    def __init__(
        self,
        n_units: int,
        capacity: int,
        samples_per_update: int,
        rng: np.random.Generator,
    ) -> None:
        self.n_units = int(n_units)
        self.capacity = int(capacity)
        self.samples_per_update = int(samples_per_update)
        self.rng = rng
        self.values: List[np.ndarray] = [
            np.empty(0, dtype=np.float32) for _ in range(self.n_units)
        ]
        self.scores: List[np.ndarray] = [
            np.empty(0, dtype=np.float64) for _ in range(self.n_units)
        ]

    def update(
        self,
        data: np.ndarray,
        *,
        level_axis: Optional[int],
        weight: int = 1,
    ) -> None:
        if self.capacity <= 0 or self.samples_per_update <= 0:
            return

        weight = int(weight)
        values_2d, mask_2d = RunningStats._prepare(data, level_axis)

        for unit in range(self.n_units):
            valid = values_2d[unit][~mask_2d[unit]]
            if valid.size == 0:
                continue

            sample_n = min(self.samples_per_update, int(valid.size))
            # 有放回采样；空间点远多于 samples_per_update 时重复概率很低，
            # 且比对 91×144 数组反复做无放回 choice 更高效。
            positions = self.rng.integers(
                0, int(valid.size), size=sample_n, endpoint=False
            )
            candidate_values = valid[positions].astype(np.float32, copy=False)

            uniform = np.maximum(
                self.rng.random(sample_n), np.finfo(np.float64).tiny
            )
            # 分数越接近 0，优先级越高。
            candidate_scores = np.log(uniform) / max(weight, 1)

            merged_values = np.concatenate(
                [self.values[unit], candidate_values]
            )
            merged_scores = np.concatenate(
                [self.scores[unit], candidate_scores]
            )

            if merged_values.size > self.capacity:
                keep = np.argpartition(
                    merged_scores, -self.capacity
                )[-self.capacity:]
                merged_values = merged_values[keep]
                merged_scores = merged_scores[keep]

            self.values[unit] = merged_values
            self.scores[unit] = merged_scores

    def finalize(
        self,
        quantiles: Sequence[float] = (0.01, 0.50, 0.99),
    ) -> Dict[str, np.ndarray]:
        labels = [f"p{int(round(q * 100)):02d}" for q in quantiles]
        result = {
            label: np.full(self.n_units, np.nan, dtype=np.float64)
            for label in labels
        }
        sample_count = np.zeros(self.n_units, dtype=np.int64)

        for unit, values in enumerate(self.values):
            sample_count[unit] = values.size
            if values.size == 0:
                continue
            q_values = np.quantile(
                values.astype(np.float64), quantiles, method="linear"
            )
            for label, value in zip(labels, q_values):
                result[label][unit] = float(value)

        result["quantile_sample_count"] = sample_count
        return result


# =============================================================================
# 3. 参数与基础工具
# =============================================================================


def parse_groups(value: str) -> List[str]:
    groups = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(groups) - VALID_GROUPS)
    if unknown:
        raise argparse.ArgumentTypeError(
            f"未知 groups：{unknown}；可选值为 {sorted(VALID_GROUPS)}"
        )
    if not groups:
        raise argparse.ArgumentTypeError("groups 不能为空")
    return groups


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "仅使用训练样本索引，流式计算 GEOS-Chem 状态、增量、气象和"
            "排放的归一化统计量。"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--index-csv",
        type=Path,
        required=True,
        help="01 脚本生成的主索引或 train 子索引 CSV",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=(
            "每日 NetCDF 的根目录；省略时使用 index-csv 所在目录。"
            "索引中的相对路径将相对于此目录解析。"
        ),
    )
    parser.add_argument(
        "--split",
        default="train",
        help=(
            "从索引的 split 列选择哪些行。通常必须为 train；"
            "使用 --split all 可不筛选。"
        ),
    )
    parser.add_argument(
        "--groups",
        type=parse_groups,
        default=parse_groups(DEFAULT_GROUPS),
        help=(
            "逗号分隔：state,delta_state,met3d,met2d,emissions"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录；省略时为 <index目录>/normalization",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="输出文件前缀；省略时根据索引文件名自动生成",
    )
    parser.add_argument(
        "--block-records",
        type=int,
        default=4,
        help="每次从一个变量读取的时间记录数",
    )
    parser.add_argument(
        "--quantile-reservoir",
        type=int,
        default=2048,
        help="每个变量/垂直层用于近似分位数的最大样本数；0 表示关闭",
    )
    parser.add_argument(
        "--quantile-samples-per-update",
        type=int,
        default=32,
        help="每次被选中的时间记录、每层随机抽取的空间点数",
    )
    parser.add_argument(
        "--quantile-stride",
        type=int,
        default=24,
        help="状态/气象/增量每隔多少个时间记录更新一次分位数蓄水池",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="近似分位数随机种子",
    )
    parser.add_argument(
        "--std-floor",
        type=float,
        default=1.0e-30,
        help="std 小于等于该值时 safe_std 设为 1，防止除零",
    )
    parser.add_argument(
        "--emission-transform",
        choices=("asinh", "none"),
        default="asinh",
        help="排放归一化前的变换",
    )
    parser.add_argument(
        "--emission-reference-mode",
        choices=("monthly", "indexed"),
        default="monthly",
        help=(
            "monthly：每月读取一次并按训练小时数加权，适用于当前月 HEMCO "
            "广播数据；indexed：按索引中每个唯一 HEMCO 文件/下标读取，"
            "适用于未来真实逐小时排放。"
        ),
    )
    parser.add_argument(
        "--min-emission-scale",
        type=float,
        default=1.0e-30,
        help="自动 asinh 排放尺度的最小正值",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="仅使用前 N 个筛选后样本，用于小规模试运行",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="只检查索引、文件和首个文件中的变量，不计算统计量",
    )
    parser.add_argument(
        "--allow-missing-variables",
        action="store_true",
        help="跳过缺失变量；默认遇到缺失变量立即停止",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有输出",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="输出详细日志",
    )

    return parser.parse_args(argv)


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def chunked(values: Sequence[int], size: int) -> Iterable[Sequence[int]]:
    if size <= 0:
        raise ValueError("block-records 必须大于 0")
    for start in range(0, len(values), size):
        yield values[start : start + size]


def resolve_path(value: str, data_dir: Path) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = data_dir / path
    return path.resolve()


def read_time_block(var: nc.Variable, indices: Sequence[int]) -> np.ndarray:
    indices_array = np.asarray(indices, dtype=np.int64)
    if indices_array.size == 0:
        raise ValueError("不能读取空时间下标")

    if indices_array.size == 1:
        return var[int(indices_array[0]) : int(indices_array[0]) + 1, ...]

    if np.all(np.diff(indices_array) == 1):
        return var[int(indices_array[0]) : int(indices_array[-1]) + 1, ...]

    return var[indices_array, ...]


def validate_output_path(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"输出已存在：{path}；覆盖请加 --overwrite")


def write_json_atomic(
    path: Path,
    payload: Mapping[str, object],
    overwrite: bool,
) -> None:
    validate_output_path(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def write_csv_atomic(
    path: Path,
    table: pd.DataFrame,
    overwrite: bool,
) -> None:
    validate_output_path(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(temp, index=False)
    temp.replace(path)


def write_npz_atomic(
    path: Path,
    payload: Mapping[str, np.ndarray],
    overwrite: bool,
) -> None:
    validate_output_path(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temp.replace(path)


# =============================================================================
# 4. 索引读取与验证
# =============================================================================


def load_training_index(
    index_csv: Path,
    data_dir: Path,
    split: str,
    max_samples: Optional[int],
    need_emissions: bool,
) -> pd.DataFrame:
    if not index_csv.is_file():
        raise FileNotFoundError(f"索引不存在：{index_csv}")

    table = pd.read_csv(index_csv)
    missing = REQUIRED_INDEX_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(
            f"{index_csv.name} 缺少必要字段：{sorted(missing)}"
        )

    if split != "all":
        table = table[table["split"].astype(str) == split].copy()
        if table.empty:
            available = sorted(
                pd.read_csv(index_csv, usecols=["split"])["split"]
                .astype(str)
                .unique()
                .tolist()
            )
            raise ValueError(
                f"索引中没有 split={split!r}；可用值为 {available}"
            )
    else:
        table = table.copy()
        logging.warning(
            "--split all 会把索引中所有 split 用于统计。正式归一化通常只应使用 train。"
        )

    table["_input_dt"] = pd.to_datetime(
        table["input_time_utc"], errors="raise", utc=True
    )
    table["_target_dt"] = pd.to_datetime(
        table["target_time_utc"], errors="raise", utc=True
    )

    delta_hours = (
        table["_target_dt"] - table["_input_dt"]
    ).dt.total_seconds() / 3600.0
    invalid = ~np.isclose(delta_hours.to_numpy(dtype=float), 1.0)
    if invalid.any():
        examples = table.loc[
            invalid,
            ["input_time_utc", "target_time_utc", "lead_hours"],
        ].head()
        raise ValueError(
            "索引中存在非严格 1 小时样本：\n"
            + examples.to_string(index=False)
        )

    table = table.sort_values(
        ["_input_dt", "_target_dt"], kind="stable"
    ).reset_index(drop=True)

    duplicate_pair = table.duplicated(
        [
            "input_file",
            "input_time_index",
            "target_file",
            "target_time_index",
        ],
        keep=False,
    )
    if duplicate_pair.any():
        examples = table.loc[
            duplicate_pair,
            [
                "input_file",
                "input_time_index",
                "target_file",
                "target_time_index",
            ],
        ].head()
        raise ValueError(
            "索引中存在重复样本：\n" + examples.to_string(index=False)
        )

    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("--max-samples 必须大于 0")
        table = table.head(max_samples).copy()
        logging.warning(
            "当前为试运行：仅使用前 %d 个样本", len(table)
        )

    table["_input_path"] = [
        resolve_path(value, data_dir) for value in table["input_file"]
    ]
    table["_target_path"] = [
        resolve_path(value, data_dir) for value in table["target_file"]
    ]

    if need_emissions:
        hemco_paths: List[Optional[Path]] = []
        for mode, value in zip(
            table["hemco_mode"].astype(str),
            table["hemco_file"].fillna("").astype(str),
        ):
            if mode.lower() == "omit" or not value:
                hemco_paths.append(None)
            else:
                hemco_paths.append(resolve_path(value, data_dir))
        table["_hemco_path"] = hemco_paths

    paths_to_check = set(table["_input_path"]) | set(table["_target_path"])
    if need_emissions:
        paths_to_check |= {
            path for path in table["_hemco_path"] if path is not None
        }

    missing_paths = sorted(
        str(path) for path in paths_to_check if not path.is_file()
    )
    if missing_paths:
        preview = "\n".join(missing_paths[:20])
        suffix = (
            f"\n... 另有 {len(missing_paths) - 20} 个"
            if len(missing_paths) > 20 else ""
        )
        raise FileNotFoundError(
            f"索引引用的文件不存在：\n{preview}{suffix}"
        )

    table["_sample_ordinal"] = np.arange(len(table), dtype=np.int64)
    return table


def build_state_references(table: pd.DataFrame) -> pd.DataFrame:
    inputs = pd.DataFrame(
        {
            "_timestamp": table["_input_dt"],
            "_path": table["_input_path"],
            "_time_index": table["input_time_index"].astype(int),
        }
    )
    targets = pd.DataFrame(
        {
            "_timestamp": table["_target_dt"],
            "_path": table["_target_path"],
            "_time_index": table["target_time_index"].astype(int),
        }
    )

    refs = pd.concat([inputs, targets], ignore_index=True)
    refs = refs.sort_values("_timestamp", kind="stable").reset_index(drop=True)

    # 同一个时间戳只能映射到一个文件/下标。
    for timestamp, group in refs.groupby("_timestamp", sort=False):
        unique_locations = group[["_path", "_time_index"]].drop_duplicates()
        if len(unique_locations) != 1:
            raise ValueError(
                f"时间戳 {timestamp} 映射到多个文件位置：\n"
                + unique_locations.to_string(index=False)
            )

    refs = refs.drop_duplicates(
        ["_timestamp"], keep="first"
    ).reset_index(drop=True)
    refs["_time_key"] = refs["_timestamp"].astype("int64")
    refs["_record_ordinal"] = np.arange(len(refs), dtype=np.int64)
    return refs


def build_input_references(table: pd.DataFrame) -> pd.DataFrame:
    refs = pd.DataFrame(
        {
            "_timestamp": table["_input_dt"],
            "_path": table["_input_path"],
            "_time_index": table["input_time_index"].astype(int),
        }
    )
    refs = refs.drop_duplicates(
        ["_timestamp", "_path", "_time_index"]
    ).sort_values("_timestamp", kind="stable").reset_index(drop=True)
    refs["_time_key"] = refs["_timestamp"].astype("int64")
    refs["_record_ordinal"] = np.arange(len(refs), dtype=np.int64)
    return refs


def build_pair_ordinal(table: pd.DataFrame) -> Dict[Tuple[int, int], int]:
    pair_map: Dict[Tuple[int, int], int] = {}
    for input_dt, target_dt, ordinal in zip(
        table["_input_dt"],
        table["_target_dt"],
        table["_sample_ordinal"],
    ):
        key = (int(input_dt.value), int(target_dt.value))
        if key in pair_map:
            raise ValueError(f"重复时间样本对：{key}")
        pair_map[key] = int(ordinal)
    return pair_map


# =============================================================================
# 5. 变量检查与统计容器
# =============================================================================


def variable_meta(
    ds: nc.Dataset,
    variable_name: str,
    path: Path,
) -> VariableMeta:
    if variable_name not in ds.variables:
        raise KeyError(f"{path.name} 中缺少变量 {variable_name}")

    var = ds.variables[variable_name]
    dims = tuple(var.dimensions)
    if not dims or dims[0] != "time":
        raise ValueError(
            f"{path.name}/{variable_name} 维度应以 time 开头，实际为 {dims}"
        )

    if "lev" in dims:
        level_axis_block = dims.index("lev")
        level_axis_record = dims[1:].index("lev")
        n_levels = len(ds.dimensions["lev"])
    else:
        level_axis_block = None
        level_axis_record = None
        n_levels = 1

    return VariableMeta(
        name=variable_name,
        units=str(getattr(var, "units", "")),
        long_name=str(getattr(var, "long_name", variable_name)),
        dimensions=dims,
        n_levels=n_levels,
        level_axis_block=level_axis_block,
        level_axis_record=level_axis_record,
    )


def ensure_variable_objects(
    ds: nc.Dataset,
    path: Path,
    variable_name: str,
    stats: MutableMapping[str, RunningStats],
    reservoirs: MutableMapping[str, PriorityReservoir],
    metas: MutableMapping[str, VariableMeta],
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> bool:
    if variable_name not in ds.variables:
        if args.allow_missing_variables:
            logging.warning("跳过缺失变量：%s/%s", path.name, variable_name)
            return False
        raise KeyError(f"{path.name} 中缺少变量 {variable_name}")

    current_meta = variable_meta(ds, variable_name, path)

    if variable_name not in metas:
        metas[variable_name] = current_meta
        stats[variable_name] = RunningStats(current_meta.n_levels)
        reservoirs[variable_name] = PriorityReservoir(
            n_units=current_meta.n_levels,
            capacity=args.quantile_reservoir,
            samples_per_update=args.quantile_samples_per_update,
            rng=rng,
        )
    else:
        known = metas[variable_name]
        if (
            current_meta.dimensions != known.dimensions
            or current_meta.n_levels != known.n_levels
        ):
            raise ValueError(
                f"{variable_name} 在不同文件中的维度不一致："
                f"{known.dimensions} vs {current_meta.dimensions}"
            )

    return True


def inspect_first_files(
    table: pd.DataFrame,
    groups: Sequence[str],
) -> None:
    first_daily = Path(table.iloc[0]["_input_path"])
    print(f"\n每日文件检查：{first_daily}")
    with nc.Dataset(first_daily, "r") as ds:
        print(
            "网格：",
            {
                dim: len(ds.dimensions[dim])
                for dim in ("time", "lev", "lat", "lon")
                if dim in ds.dimensions
            },
        )

        requested: List[str] = []
        if "state" in groups or "delta_state" in groups:
            requested += STATE_VARS
        if "met3d" in groups:
            requested += MET3D_VARS
        if "met2d" in groups:
            requested += MET2D_VARS

        for name in requested:
            if name in ds.variables:
                var = ds.variables[name]
                print(
                    f"  OK {name:28s} dims={var.dimensions} "
                    f"units={getattr(var, 'units', '')}"
                )
            else:
                print(f"  MISSING {name}")

    if "emissions" in groups:
        first_hemco = table.iloc[0].get("_hemco_path")
        if first_hemco is None:
            print("\nHEMCO：索引为 omit 或 hemco_file 为空")
        else:
            first_hemco = Path(first_hemco)
            print(f"\nHEMCO 文件检查：{first_hemco}")
            with nc.Dataset(first_hemco, "r") as ds:
                for name in EMISSION3D_VARS + EMISSION2D_VARS:
                    if name in ds.variables:
                        var = ds.variables[name]
                        print(
                            f"  OK {name:28s} dims={var.dimensions} "
                            f"units={getattr(var, 'units', '')}"
                        )
                    else:
                        print(f"  MISSING {name}")


# =============================================================================
# 6. 状态与 delta_state
# =============================================================================


def process_state_and_delta(
    table: pd.DataFrame,
    state_refs: pd.DataFrame,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> Tuple[
    Dict[str, RunningStats],
    Dict[str, PriorityReservoir],
    Dict[str, VariableMeta],
    Dict[str, RunningStats],
    Dict[str, PriorityReservoir],
    Dict[str, VariableMeta],
]:
    state_stats: Dict[str, RunningStats] = {}
    state_q: Dict[str, PriorityReservoir] = {}
    state_meta: Dict[str, VariableMeta] = {}

    delta_stats: Dict[str, RunningStats] = {}
    delta_q: Dict[str, PriorityReservoir] = {}
    delta_meta: Dict[str, VariableMeta] = {}

    want_state = "state" in args.groups
    want_delta = "delta_state" in args.groups
    if not (want_state or want_delta):
        return (
            state_stats, state_q, state_meta,
            delta_stats, delta_q, delta_meta,
        )

    pair_map = build_pair_ordinal(table)
    previous_data: Dict[str, np.ndarray] = {}
    previous_time: Dict[str, int] = {}

    file_groups = list(state_refs.groupby("_path", sort=False))
    for file_number, (path_obj, group) in enumerate(file_groups, start=1):
        path = Path(path_obj)
        group = group.sort_values("_timestamp", kind="stable")
        indices = group["_time_index"].astype(int).tolist()
        time_keys = group["_time_key"].astype(np.int64).tolist()
        ordinals = group["_record_ordinal"].astype(np.int64).tolist()

        logging.info(
            "[state/delta] 文件 %d/%d：%s（%d 个状态时刻）",
            file_number, len(file_groups), path.name, len(indices),
        )

        with nc.Dataset(path, "r") as ds:
            for variable_name in STATE_VARS:
                # State 与 delta 共用同一份元数据，但使用独立统计器。
                if variable_name not in ds.variables:
                    if args.allow_missing_variables:
                        logging.warning(
                            "跳过缺失状态变量：%s/%s",
                            path.name, variable_name,
                        )
                        continue
                    raise KeyError(f"{path.name} 中缺少变量 {variable_name}")

                meta = variable_meta(ds, variable_name, path)

                known_meta = (
                    state_meta.get(variable_name)
                    or delta_meta.get(variable_name)
                )
                if known_meta is not None and (
                    meta.dimensions != known_meta.dimensions
                    or meta.n_levels != known_meta.n_levels
                ):
                    raise ValueError(
                        f"{variable_name} 在不同文件中的维度不一致："
                        f"{known_meta.dimensions} vs {meta.dimensions}"
                    )

                if want_state and variable_name not in state_meta:
                    state_meta[variable_name] = meta
                    state_stats[variable_name] = RunningStats(meta.n_levels)
                    state_q[variable_name] = PriorityReservoir(
                        meta.n_levels,
                        args.quantile_reservoir,
                        args.quantile_samples_per_update,
                        rng,
                    )
                if want_delta and variable_name not in delta_meta:
                    delta_meta[variable_name] = meta
                    delta_stats[variable_name] = RunningStats(meta.n_levels)
                    delta_q[variable_name] = PriorityReservoir(
                        meta.n_levels,
                        args.quantile_reservoir,
                        args.quantile_samples_per_update,
                        rng,
                    )

                var = ds.variables[variable_name]

                for block_positions in chunked(
                    list(range(len(indices))), args.block_records
                ):
                    block_indices = [indices[pos] for pos in block_positions]
                    block = read_time_block(var, block_indices)

                    if want_state:
                        state_stats[variable_name].update(
                            block,
                            level_axis=meta.level_axis_block,
                        )

                    for local_offset, pos in enumerate(block_positions):
                        record = block[local_offset]
                        current_time = int(time_keys[pos])
                        record_ordinal = int(ordinals[pos])

                        if (
                            want_state
                            and args.quantile_reservoir > 0
                            and record_ordinal % args.quantile_stride == 0
                        ):
                            state_q[variable_name].update(
                                record,
                                level_axis=meta.level_axis_record,
                            )

                        if (
                            want_delta
                            and variable_name in previous_data
                        ):
                            key = (
                                int(previous_time[variable_name]),
                                current_time,
                            )
                            pair_ordinal = pair_map.get(key)
                            if pair_ordinal is not None:
                                delta = (
                                    np.ma.asarray(record)
                                    - np.ma.asarray(previous_data[variable_name])
                                )
                                delta_stats[variable_name].update(
                                    delta,
                                    level_axis=meta.level_axis_record,
                                )
                                if (
                                    args.quantile_reservoir > 0
                                    and pair_ordinal % args.quantile_stride == 0
                                ):
                                    delta_q[variable_name].update(
                                        delta,
                                        level_axis=meta.level_axis_record,
                                    )

                        previous_data[variable_name] = np.ma.array(
                            record, copy=True
                        )
                        previous_time[variable_name] = current_time

    return (
        state_stats, state_q, state_meta,
        delta_stats, delta_q, delta_meta,
    )


# =============================================================================
# 7. 气象
# =============================================================================


def process_meteorology(
    input_refs: pd.DataFrame,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> Tuple[
    Dict[str, RunningStats],
    Dict[str, PriorityReservoir],
    Dict[str, VariableMeta],
    Dict[str, RunningStats],
    Dict[str, PriorityReservoir],
    Dict[str, VariableMeta],
]:
    met3d_stats: Dict[str, RunningStats] = {}
    met3d_q: Dict[str, PriorityReservoir] = {}
    met3d_meta: Dict[str, VariableMeta] = {}

    met2d_stats: Dict[str, RunningStats] = {}
    met2d_q: Dict[str, PriorityReservoir] = {}
    met2d_meta: Dict[str, VariableMeta] = {}

    requested_vars: List[str] = []
    if "met3d" in args.groups:
        requested_vars += MET3D_VARS
    if "met2d" in args.groups:
        requested_vars += MET2D_VARS

    if not requested_vars:
        return (
            met3d_stats, met3d_q, met3d_meta,
            met2d_stats, met2d_q, met2d_meta,
        )

    file_groups = list(input_refs.groupby("_path", sort=False))
    for file_number, (path_obj, group) in enumerate(file_groups, start=1):
        path = Path(path_obj)
        group = group.sort_values("_timestamp", kind="stable")
        indices = group["_time_index"].astype(int).tolist()
        ordinals = group["_record_ordinal"].astype(np.int64).tolist()

        logging.info(
            "[meteorology] 文件 %d/%d：%s（%d 个输入时刻）",
            file_number, len(file_groups), path.name, len(indices),
        )

        with nc.Dataset(path, "r") as ds:
            for variable_name in requested_vars:
                is_3d = variable_name in MET3D_VARS
                stats = met3d_stats if is_3d else met2d_stats
                reservoirs = met3d_q if is_3d else met2d_q
                metas = met3d_meta if is_3d else met2d_meta

                available = ensure_variable_objects(
                    ds, path, variable_name,
                    stats, reservoirs, metas,
                    args, rng,
                )
                if not available:
                    continue

                meta = metas[variable_name]
                var = ds.variables[variable_name]

                for block_positions in chunked(
                    list(range(len(indices))), args.block_records
                ):
                    block_indices = [indices[pos] for pos in block_positions]
                    block = read_time_block(var, block_indices)
                    stats[variable_name].update(
                        block,
                        level_axis=meta.level_axis_block,
                    )

                    if args.quantile_reservoir > 0:
                        for local_offset, pos in enumerate(block_positions):
                            ordinal = int(ordinals[pos])
                            if ordinal % args.quantile_stride == 0:
                                reservoirs[variable_name].update(
                                    block[local_offset],
                                    level_axis=meta.level_axis_record,
                                )

    return (
        met3d_stats, met3d_q, met3d_meta,
        met2d_stats, met2d_q, met2d_meta,
    )


# =============================================================================
# 8. HEMCO 排放
# =============================================================================


def build_emission_references(
    table: pd.DataFrame,
    mode: str,
) -> pd.DataFrame:
    if "_hemco_path" not in table.columns:
        raise ValueError("索引未解析 HEMCO 路径")

    omitted = (
        table["hemco_mode"].astype(str).str.lower().eq("omit")
        | table["_hemco_path"].isna()
    )
    if omitted.any():
        examples = table.loc[
            omitted,
            ["input_time_utc", "hemco_mode", "hemco_file"],
        ].head()
        raise ValueError(
            "请求统计 emissions，但部分样本没有 HEMCO：\n"
            + examples.to_string(index=False)
        )

    work = table.copy()
    work["_hemco_index"] = pd.to_numeric(
        work["hemco_time_index"], errors="raise"
    ).astype(int)

    if mode == "monthly":
        rows: List[Dict[str, object]] = []
        for month_key, group in work.groupby(
            "input_month_key", sort=True
        ):
            first = group.iloc[0]
            modes = sorted(
                group["hemco_mode"].astype(str).str.lower().unique().tolist()
            )
            if len(modes) != 1:
                raise ValueError(
                    f"月份 {month_key} 中出现多个 hemco_mode：{modes}"
                )

            rows.append(
                {
                    "_reference_key": str(month_key),
                    "_path": Path(first["_hemco_path"]),
                    "_time_index": int(first["_hemco_index"]),
                    "_weight": int(len(group)),
                    "_hemco_mode": modes[0],
                }
            )
        return pd.DataFrame(rows)

    # indexed：每一个唯一文件/时间下标读取一次，按其在训练索引中出现次数加权。
    grouped = (
        work.groupby(
            ["_hemco_path", "_hemco_index", "hemco_mode"],
            sort=False,
        )
        .size()
        .rename("_weight")
        .reset_index()
    )
    grouped["_reference_key"] = [
        f"{Path(path).name}:{index}"
        for path, index in zip(
            grouped["_hemco_path"], grouped["_hemco_index"]
        )
    ]
    grouped["_path"] = grouped["_hemco_path"]
    grouped["_time_index"] = grouped["_hemco_index"].astype(int)
    grouped["_hemco_mode"] = (
        grouped["hemco_mode"].astype(str).str.lower()
    )
    return grouped[
        [
            "_reference_key",
            "_path",
            "_time_index",
            "_weight",
            "_hemco_mode",
        ]
    ].copy()


def derive_emission_scale(
    raw_final: Mapping[str, np.ndarray],
    raw_quantiles: Mapping[str, np.ndarray],
    minimum_scale: float,
) -> np.ndarray:
    p01 = np.asarray(raw_quantiles["p01"], dtype=np.float64)
    p99 = np.asarray(raw_quantiles["p99"], dtype=np.float64)
    minimum = np.asarray(raw_final["min"], dtype=np.float64)
    maximum = np.asarray(raw_final["max"], dtype=np.float64)

    robust_abs = np.maximum(np.abs(p01), np.abs(p99))
    exact_abs = np.maximum(np.abs(minimum), np.abs(maximum))

    # 主要使用近似 99% 范围，同时至少保留最大绝对值的 1%，避免稀疏
    # 极端排放未进入蓄水池时 scale 变成 0。
    scale = np.maximum(robust_abs, 0.01 * exact_abs)
    scale = np.where(np.isfinite(scale), scale, 0.0)
    scale = np.maximum(scale, minimum_scale)

    # 全零变量使用 1，asinh(0/1)=0；避免使用 1e-30 造成不必要的元数据。
    all_zero = (
        np.isfinite(minimum)
        & np.isfinite(maximum)
        & (minimum == 0.0)
        & (maximum == 0.0)
    )
    scale[all_zero] = 1.0
    return scale


def transform_emission(
    data: np.ndarray,
    meta: VariableMeta,
    scale: np.ndarray,
    transform: str,
) -> np.ndarray:
    if transform == "none":
        return np.ma.asarray(data)

    masked = np.ma.asarray(data)
    if meta.level_axis_record is None:
        return np.ma.arcsinh(masked / float(scale[0]))

    reshape = [1] * masked.ndim
    reshape[meta.level_axis_record] = meta.n_levels
    scale_view = scale.reshape(reshape)
    return np.ma.arcsinh(masked / scale_view)


def process_emissions(
    table: pd.DataFrame,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> Tuple[
    Dict[str, RunningStats],
    Dict[str, PriorityReservoir],
    Dict[str, VariableMeta],
    Dict[str, RunningStats],
    Dict[str, PriorityReservoir],
    Dict[str, VariableMeta],
    Dict[str, RunningStats],
    Dict[str, VariableMeta],
    Dict[str, RunningStats],
    Dict[str, VariableMeta],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
]:
    """
    返回：
      3D raw stats/q/meta
      2D raw stats/q/meta
      3D transformed stats/meta
      2D transformed stats/meta
      3D scale
      2D scale
    """
    e3_raw_stats: Dict[str, RunningStats] = {}
    e3_raw_q: Dict[str, PriorityReservoir] = {}
    e3_meta: Dict[str, VariableMeta] = {}

    e2_raw_stats: Dict[str, RunningStats] = {}
    e2_raw_q: Dict[str, PriorityReservoir] = {}
    e2_meta: Dict[str, VariableMeta] = {}

    e3_trans_stats: Dict[str, RunningStats] = {}
    e2_trans_stats: Dict[str, RunningStats] = {}

    e3_scale: Dict[str, np.ndarray] = {}
    e2_scale: Dict[str, np.ndarray] = {}

    if "emissions" not in args.groups:
        return (
            e3_raw_stats, e3_raw_q, e3_meta,
            e2_raw_stats, e2_raw_q, e2_meta,
            e3_trans_stats, e3_meta,
            e2_trans_stats, e2_meta,
            e3_scale, e2_scale,
        )

    refs = build_emission_references(
        table, args.emission_reference_mode
    )
    logging.info(
        "[emissions] 使用 %d 个唯一排放引用，代表 %d 个训练输入小时",
        len(refs), int(refs["_weight"].sum()),
    )

    # 第一遍：原始排放精确统计 + 近似分位数。
    for ref_number, row in enumerate(
        refs.to_dict(orient="records"), start=1
    ):
        path = Path(row["_path"])
        time_index = int(row["_time_index"])
        weight = int(row["_weight"])

        logging.info(
            "[emissions raw] 引用 %d/%d：%s[%d]，权重=%d",
            ref_number, len(refs), path.name, time_index, weight,
        )

        with nc.Dataset(path, "r") as ds:
            for variable_name in EMISSION3D_VARS + EMISSION2D_VARS:
                is_3d = variable_name in EMISSION3D_VARS
                stats = e3_raw_stats if is_3d else e2_raw_stats
                reservoirs = e3_raw_q if is_3d else e2_raw_q
                metas = e3_meta if is_3d else e2_meta

                available = ensure_variable_objects(
                    ds, path, variable_name,
                    stats, reservoirs, metas,
                    args, rng,
                )
                if not available:
                    continue

                meta = metas[variable_name]
                record = ds.variables[variable_name][time_index, ...]
                stats[variable_name].update(
                    record,
                    level_axis=meta.level_axis_record,
                    weight=weight,
                )
                reservoirs[variable_name].update(
                    record,
                    level_axis=meta.level_axis_record,
                    weight=weight,
                )

    # 根据第一遍结果确定每个变量/层的 asinh scale。
    for variable_name, accumulator in e3_raw_stats.items():
        raw_final = accumulator.finalize(args.std_floor)
        raw_q = e3_raw_q[variable_name].finalize()
        e3_scale[variable_name] = derive_emission_scale(
            raw_final, raw_q, args.min_emission_scale
        )
    for variable_name, accumulator in e2_raw_stats.items():
        raw_final = accumulator.finalize(args.std_floor)
        raw_q = e2_raw_q[variable_name].finalize()
        e2_scale[variable_name] = derive_emission_scale(
            raw_final, raw_q, args.min_emission_scale
        )

    if args.emission_transform == "none":
        # 不需要第二遍。最终 emission 组会直接使用 raw 统计。
        return (
            e3_raw_stats, e3_raw_q, e3_meta,
            e2_raw_stats, e2_raw_q, e2_meta,
            e3_trans_stats, e3_meta,
            e2_trans_stats, e2_meta,
            e3_scale, e2_scale,
        )

    # 第二遍：对 asinh(E/scale) 做精确均值和标准差。
    for variable_name, meta in e3_meta.items():
        e3_trans_stats[variable_name] = RunningStats(meta.n_levels)
    for variable_name, meta in e2_meta.items():
        e2_trans_stats[variable_name] = RunningStats(meta.n_levels)

    for ref_number, row in enumerate(
        refs.to_dict(orient="records"), start=1
    ):
        path = Path(row["_path"])
        time_index = int(row["_time_index"])
        weight = int(row["_weight"])

        logging.info(
            "[emissions transformed] 引用 %d/%d：%s[%d]",
            ref_number, len(refs), path.name, time_index,
        )

        with nc.Dataset(path, "r") as ds:
            for variable_name, meta in e3_meta.items():
                record = ds.variables[variable_name][time_index, ...]
                transformed = transform_emission(
                    record, meta, e3_scale[variable_name],
                    args.emission_transform,
                )
                e3_trans_stats[variable_name].update(
                    transformed,
                    level_axis=meta.level_axis_record,
                    weight=weight,
                )

            for variable_name, meta in e2_meta.items():
                record = ds.variables[variable_name][time_index, ...]
                transformed = transform_emission(
                    record, meta, e2_scale[variable_name],
                    args.emission_transform,
                )
                e2_trans_stats[variable_name].update(
                    transformed,
                    level_axis=meta.level_axis_record,
                    weight=weight,
                )

    return (
        e3_raw_stats, e3_raw_q, e3_meta,
        e2_raw_stats, e2_raw_q, e2_meta,
        e3_trans_stats, e3_meta,
        e2_trans_stats, e2_meta,
        e3_scale, e2_scale,
    )


# =============================================================================
# 9. 输出整理
# =============================================================================


def finalize_group(
    variable_order: Sequence[str],
    stats: Mapping[str, RunningStats],
    reservoirs: Mapping[str, PriorityReservoir],
    metas: Mapping[str, VariableMeta],
    std_floor: float,
    *,
    transform_name: str = "none",
    transform_scales: Optional[Mapping[str, np.ndarray]] = None,
    derived_quantiles: Optional[
        Mapping[str, Mapping[str, np.ndarray]]
    ] = None,
) -> Optional[Dict[str, object]]:
    names = [name for name in variable_order if name in stats]
    if not names:
        return None

    n_levels_set = {metas[name].n_levels for name in names}
    if len(n_levels_set) != 1:
        raise ValueError(
            f"同一输出组内 n_levels 不一致：{n_levels_set}"
        )
    n_levels = next(iter(n_levels_set))

    stat_keys = [
        "count",
        "total_count",
        "missing_count",
        "mean",
        "variance",
        "std",
        "safe_std",
        "min",
        "max",
        "missing_fraction",
        "zero_fraction",
        "negative_fraction",
    ]
    stacked: Dict[str, List[np.ndarray]] = {
        key: [] for key in stat_keys
    }
    q_stacked: Dict[str, List[np.ndarray]] = {
        key: [] for key in (
            "p01", "p50", "p99", "quantile_sample_count"
        )
    }

    scales: List[np.ndarray] = []
    units: List[str] = []
    long_names: List[str] = []
    dimensions: List[str] = []

    for name in names:
        finalized = stats[name].finalize(std_floor)
        for key in stat_keys:
            stacked[key].append(finalized[key])

        if derived_quantiles is not None:
            q_result = derived_quantiles[name]
        else:
            q_result = reservoirs[name].finalize()

        for key in q_stacked:
            q_stacked[key].append(q_result[key])

        if transform_scales is None:
            scales.append(np.ones(n_levels, dtype=np.float64))
        else:
            scales.append(
                np.asarray(transform_scales[name], dtype=np.float64)
            )

        meta = metas[name]
        units.append(meta.units)
        long_names.append(meta.long_name)
        dimensions.append(",".join(meta.dimensions))

    result: Dict[str, object] = {
        "names": np.asarray(names, dtype="U"),
        "units": np.asarray(units, dtype="U"),
        "long_names": np.asarray(long_names, dtype="U"),
        "dimensions": np.asarray(dimensions, dtype="U"),
        "transform": np.asarray(
            [transform_name] * len(names), dtype="U"
        ),
        "transform_scale": np.stack(scales, axis=0),
        "n_levels": n_levels,
    }
    for key, arrays in stacked.items():
        result[key] = np.stack(arrays, axis=0)
    for key, arrays in q_stacked.items():
        result[key] = np.stack(arrays, axis=0)

    return result


def transformed_emission_quantiles(
    variable_order: Sequence[str],
    raw_reservoirs: Mapping[str, PriorityReservoir],
    scales: Mapping[str, np.ndarray],
    transform: str,
) -> Dict[str, Dict[str, np.ndarray]]:
    result: Dict[str, Dict[str, np.ndarray]] = {}
    for name in variable_order:
        if name not in raw_reservoirs:
            continue
        raw_q = raw_reservoirs[name].finalize()
        scale = np.asarray(scales[name], dtype=np.float64)

        transformed: Dict[str, np.ndarray] = {
            "quantile_sample_count": raw_q[
                "quantile_sample_count"
            ].copy()
        }
        for key in ("p01", "p50", "p99"):
            if transform == "asinh":
                transformed[key] = np.arcsinh(raw_q[key] / scale)
            else:
                transformed[key] = raw_q[key].copy()
        result[name] = transformed
    return result


def copy_raw_stats_for_none_transform(
    raw_stats: Mapping[str, RunningStats],
) -> Dict[str, RunningStats]:
    # finalize_group 只调用 finalize，不会修改 accumulator，因此可直接复用。
    return dict(raw_stats)


def add_group_to_npz(
    payload: MutableMapping[str, np.ndarray],
    group_name: str,
    group: Mapping[str, object],
) -> None:
    for key, value in group.items():
        if key == "n_levels":
            payload[f"{group_name}_{key}"] = np.asarray(
                [int(value)], dtype=np.int64
            )
        else:
            payload[f"{group_name}_{key}"] = np.asarray(value)


def group_to_csv_rows(
    group_name: str,
    group: Mapping[str, object],
    lev_values: np.ndarray,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    names = np.asarray(group["names"]).astype(str)
    units = np.asarray(group["units"]).astype(str)
    long_names = np.asarray(group["long_names"]).astype(str)
    dimensions = np.asarray(group["dimensions"]).astype(str)
    transforms = np.asarray(group["transform"]).astype(str)
    scales = np.asarray(group["transform_scale"])
    n_levels = int(group["n_levels"])

    numeric_keys = [
        "count",
        "total_count",
        "missing_count",
        "mean",
        "variance",
        "std",
        "safe_std",
        "min",
        "max",
        "p01",
        "p50",
        "p99",
        "quantile_sample_count",
        "missing_fraction",
        "zero_fraction",
        "negative_fraction",
    ]

    for var_index, name in enumerate(names):
        for level_index in range(n_levels):
            row: Dict[str, object] = {
                "group": group_name,
                "variable": name,
                "level_index": level_index if n_levels > 1 else "",
                "lev_value": (
                    float(lev_values[level_index])
                    if n_levels > 1 and level_index < len(lev_values)
                    else ""
                ),
                "units": units[var_index],
                "long_name": long_names[var_index],
                "source_dimensions": dimensions[var_index],
                "transform": transforms[var_index],
                "transform_scale": float(scales[var_index, level_index]),
            }
            for key in numeric_keys:
                value = np.asarray(group[key])[var_index, level_index]
                if key in {
                    "count",
                    "total_count",
                    "missing_count",
                    "quantile_sample_count",
                }:
                    row[key] = int(value)
                else:
                    row[key] = float(value)
            rows.append(row)
    return rows


def read_lev_coordinate(first_daily_path: Path) -> Tuple[np.ndarray, Dict[str, str]]:
    with nc.Dataset(first_daily_path, "r") as ds:
        if "lev" not in ds.variables:
            raise KeyError(f"{first_daily_path.name} 中没有 lev 坐标")
        lev_var = ds.variables["lev"]
        values = np.asarray(lev_var[:], dtype=np.float64)
        attrs = {
            "long_name": str(getattr(lev_var, "long_name", "")),
            "units": str(getattr(lev_var, "units", "")),
            "positive": str(getattr(lev_var, "positive", "")),
        }
    return values, attrs


# =============================================================================
# 10. 主程序
# =============================================================================


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    if args.block_records <= 0:
        raise ValueError("--block-records 必须大于 0")
    if args.quantile_stride <= 0:
        raise ValueError("--quantile-stride 必须大于 0")
    if args.quantile_reservoir < 0:
        raise ValueError("--quantile-reservoir 不能小于 0")
    if args.quantile_samples_per_update < 0:
        raise ValueError("--quantile-samples-per-update 不能小于 0")
    if args.std_floor < 0:
        raise ValueError("--std-floor 不能小于 0")
    if args.min_emission_scale <= 0:
        raise ValueError("--min-emission-scale 必须大于 0")

    index_csv = args.index_csv.resolve()
    data_dir = (
        args.data_dir.resolve()
        if args.data_dir is not None
        else index_csv.parent
    )

    need_emissions = "emissions" in args.groups
    table = load_training_index(
        index_csv=index_csv,
        data_dir=data_dir,
        split=args.split,
        max_samples=args.max_samples,
        need_emissions=need_emissions,
    )

    logging.info("索引：%s", index_csv)
    logging.info("数据目录：%s", data_dir)
    logging.info("使用样本数：%d", len(table))
    logging.info(
        "训练输入时间范围：%s 至 %s",
        table["_input_dt"].min(),
        table["_input_dt"].max(),
    )
    logging.info("统计 groups：%s", args.groups)

    if args.check_only:
        inspect_first_files(table, args.groups)
        print("\ncheck-only 完成；未计算、未写出统计量。")
        return 0

    rng = np.random.default_rng(args.random_seed)
    state_refs = build_state_references(table)
    input_refs = build_input_references(table)

    start_clock = datetime.now()

    (
        state_stats, state_q, state_meta,
        delta_stats, delta_q, delta_meta,
    ) = process_state_and_delta(
        table, state_refs, args, rng
    )

    (
        met3d_stats, met3d_q, met3d_meta,
        met2d_stats, met2d_q, met2d_meta,
    ) = process_meteorology(
        input_refs, args, rng
    )

    (
        e3_raw_stats, e3_raw_q, e3_meta,
        e2_raw_stats, e2_raw_q, e2_meta,
        e3_trans_stats, _,
        e2_trans_stats, _,
        e3_scale, e2_scale,
    ) = process_emissions(
        table, args, rng
    )

    lev_values, lev_attrs = read_lev_coordinate(
        Path(table.iloc[0]["_input_path"])
    )

    groups: Dict[str, Dict[str, object]] = {}

    state_group = finalize_group(
        STATE_VARS,
        state_stats,
        state_q,
        state_meta,
        args.std_floor,
    )
    if state_group is not None:
        groups["state"] = state_group

    delta_group = finalize_group(
        STATE_VARS,
        delta_stats,
        delta_q,
        delta_meta,
        args.std_floor,
    )
    if delta_group is not None:
        groups["delta_state"] = delta_group

    met3d_group = finalize_group(
        MET3D_VARS,
        met3d_stats,
        met3d_q,
        met3d_meta,
        args.std_floor,
    )
    if met3d_group is not None:
        groups["met3d"] = met3d_group

    met2d_group = finalize_group(
        MET2D_VARS,
        met2d_stats,
        met2d_q,
        met2d_meta,
        args.std_floor,
    )
    if met2d_group is not None:
        groups["met2d"] = met2d_group

    if "emissions" in args.groups:
        e3_raw_group = finalize_group(
            EMISSION3D_VARS,
            e3_raw_stats,
            e3_raw_q,
            e3_meta,
            args.std_floor,
            transform_name="none",
        )
        if e3_raw_group is not None:
            groups["emission3d_raw"] = e3_raw_group

        e2_raw_group = finalize_group(
            EMISSION2D_VARS,
            e2_raw_stats,
            e2_raw_q,
            e2_meta,
            args.std_floor,
            transform_name="none",
        )
        if e2_raw_group is not None:
            groups["emission2d_raw"] = e2_raw_group

        e3_final_stats = (
            e3_raw_stats
            if args.emission_transform == "none"
            else e3_trans_stats
        )
        e2_final_stats = (
            e2_raw_stats
            if args.emission_transform == "none"
            else e2_trans_stats
        )

        e3_derived_q = transformed_emission_quantiles(
            EMISSION3D_VARS,
            e3_raw_q,
            e3_scale,
            args.emission_transform,
        )
        e2_derived_q = transformed_emission_quantiles(
            EMISSION2D_VARS,
            e2_raw_q,
            e2_scale,
            args.emission_transform,
        )

        e3_group = finalize_group(
            EMISSION3D_VARS,
            e3_final_stats,
            e3_raw_q,
            e3_meta,
            args.std_floor,
            transform_name=args.emission_transform,
            transform_scales=(
                e3_scale
                if args.emission_transform == "asinh"
                else None
            ),
            derived_quantiles=e3_derived_q,
        )
        if e3_group is not None:
            groups["emission3d"] = e3_group

        e2_group = finalize_group(
            EMISSION2D_VARS,
            e2_final_stats,
            e2_raw_q,
            e2_meta,
            args.std_floor,
            transform_name=args.emission_transform,
            transform_scales=(
                e2_scale
                if args.emission_transform == "asinh"
                else None
            ),
            derived_quantiles=e2_derived_q,
        )
        if e2_group is not None:
            groups["emission2d"] = e2_group

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else index_csv.parent / "normalization"
    )
    if args.output_prefix is None:
        index_suffix = index_csv.stem
        if index_suffix.startswith("sample_index_"):
            index_suffix = index_suffix[len("sample_index_") :]
        output_prefix = f"normalization_stats_{index_suffix}"
    else:
        output_prefix = args.output_prefix

    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / f"{output_prefix}.npz"
    csv_path = output_dir / f"{output_prefix}.csv"
    json_path = output_dir / f"{output_prefix}.summary.json"

    npz_payload: Dict[str, np.ndarray] = {
        "format_version": np.asarray(["1.0"], dtype="U"),
        "lev": lev_values,
        "lev_long_name": np.asarray(
            [lev_attrs["long_name"]], dtype="U"
        ),
        "lev_units": np.asarray([lev_attrs["units"]], dtype="U"),
        "lev_positive": np.asarray(
            [lev_attrs["positive"]], dtype="U"
        ),
        "source_index_csv": np.asarray([str(index_csv)], dtype="U"),
        "data_dir": np.asarray([str(data_dir)], dtype="U"),
        "split": np.asarray([args.split], dtype="U"),
        "state_time_scope": np.asarray(
            ["union_of_training_input_and_target"], dtype="U"
        ),
        "std_definition": np.asarray(
            ["population_std_ddof_0"], dtype="U"
        ),
    }
    for group_name, group in groups.items():
        add_group_to_npz(npz_payload, group_name, group)

    csv_rows: List[Dict[str, object]] = []
    for group_name, group in groups.items():
        csv_rows.extend(
            group_to_csv_rows(group_name, group, lev_values)
        )
    csv_table = pd.DataFrame(csv_rows)

    elapsed = datetime.now() - start_clock
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": Path(__file__).name,
        "format_version": "1.0",
        "source_index_csv": str(index_csv),
        "data_dir": str(data_dir),
        "selected_split": args.split,
        "selected_groups": list(args.groups),
        "number_of_training_pairs": int(len(table)),
        "number_of_unique_state_times": int(len(state_refs)),
        "number_of_unique_input_times": int(len(input_refs)),
        "input_time_start": str(table["_input_dt"].min()),
        "input_time_end": str(table["_input_dt"].max()),
        "timestamps_note": (
            "源 GEOS-Chem 逐小时平均量以平均窗口中心时刻标记；"
            "例如 00:30 -> 01:30 仍是严格一小时样本。"
        ),
        "state_time_scope": (
            "训练样本 input 与 target 时间记录的并集；"
            "每个训练状态时刻只统计一次。"
        ),
        "delta_definition": "X(t+1) - X(t)",
        "meteorology_scope": "训练样本的 input 时刻",
        "emission_scope": "训练样本的 input 时刻",
        "emission_reference_mode": args.emission_reference_mode,
        "emission_transform": args.emission_transform,
        "emission_monthly_assumption": (
            "monthly 模式假定同一 input_month_key 的 HEMCO 场不随小时变化；"
            "每月读取一次并按该月训练样本数加权。"
            if args.emission_reference_mode == "monthly"
            else "indexed 模式按每个唯一 HEMCO 文件/时间下标统计。"
        ),
        "exact_statistics": [
            "count",
            "total_count",
            "missing_count",
            "mean",
            "variance",
            "population standard deviation",
            "min",
            "max",
            "missing_fraction",
            "zero_fraction",
            "negative_fraction",
        ],
        "approximate_statistics": ["p01", "p50", "p99"],
        "quantile_settings": {
            "reservoir_capacity_per_variable_level": (
                args.quantile_reservoir
            ),
            "spatial_samples_per_selected_record_level": (
                args.quantile_samples_per_update
            ),
            "record_stride": args.quantile_stride,
            "random_seed": args.random_seed,
        },
        "std_floor": args.std_floor,
        "safe_std_rule": (
            "若 std 非有限或 <= std_floor，则 safe_std=1；"
            "否则 safe_std=std。"
        ),
        "groups_written": {
            name: {
                "variables": np.asarray(group["names"])
                .astype(str).tolist(),
                "shape_mean": list(
                    np.asarray(group["mean"]).shape
                ),
                "transform": sorted(
                    set(
                        np.asarray(group["transform"])
                        .astype(str).tolist()
                    )
                ),
            }
            for name, group in groups.items()
        },
        "outputs": {
            "npz": str(npz_path),
            "csv": str(csv_path),
            "summary_json": str(json_path),
        },
        "max_samples": args.max_samples,
        "elapsed_seconds": elapsed.total_seconds(),
        "notes": [
            "归一化参数只应由训练数据计算。",
            "AerosolMass、AOD、AEC 等诊断量当前未纳入模型输入归一化。",
            "state 和 delta_state 均按原生 47 层统计，不做固定高度重采样。",
            "NPZ 供 Dataset/训练代码读取，CSV 供人工检查。",
        ],
    }

    # 先验证全部输出都可写，再依次原子写出。
    for path in (npz_path, csv_path, json_path):
        validate_output_path(path, args.overwrite)

    write_npz_atomic(npz_path, npz_payload, overwrite=True)
    write_csv_atomic(csv_path, csv_table, overwrite=True)
    write_json_atomic(json_path, summary, overwrite=True)

    print("\n========== 归一化统计完成 ==========")
    print(f"训练样本对          : {len(table)}")
    print(f"唯一状态时刻        : {len(state_refs)}")
    print(f"唯一输入时刻        : {len(input_refs)}")
    print(f"输出 groups         : {list(groups)}")
    print(f"NPZ                 : {npz_path}")
    print(f"CSV                 : {csv_path}")
    print(f"摘要                : {json_path}")
    print(f"运行时间            : {elapsed}")
    print("====================================")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        logging.error("用户中断")
        raise SystemExit(130)
    except Exception as exc:
        logging.exception("归一化统计失败：%s", exc)
        raise SystemExit(1)

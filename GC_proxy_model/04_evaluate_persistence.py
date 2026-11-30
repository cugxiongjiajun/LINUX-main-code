#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_evaluate_persistence.py

评估 GEOS-Chem 一小时持续性基线：

    X_pred(t+1) = X(t)

等价于预测：

    delta_X_pred = 0

脚本从 01 生成的样本索引读取 t 与 t+1 状态，从 02 生成的训练集
归一化 NPZ 读取变量顺序及 delta_state_safe_std，流式计算：

- 每变量、每垂直层的 RMSE、MAE、Bias、相关系数和 R²；
- 使用 delta_state_safe_std 标准化后的 NRMSE、NMAE；
- 每变量跨层汇总；
- 全部状态通道的标准化总体指标；
- 每个样本、每个变量的误差指标；
- 按小时、月份、跨日/跨月类型的分组指标。

重要：
- 验证集和测试集必须继续使用训练集生成的 normalization NPZ。
- 默认采用 cos(latitude) 面积权重。
- 原始量纲不同的物种不能直接做有物理意义的总体原始 RMSE，
  因此跨变量总体指标只使用 delta_state_safe_std 标准化误差。
- 本脚本不保存预测场，只保存评价统计，避免产生大型重复数据。
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import netCDF4 as nc
import numpy as np
import pandas as pd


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
    "input_hour",
    "input_month_key",
    "is_cross_day",
    "is_cross_month",
}

EXPECTED_STATE_DIMS = ("time", "lev", "lat", "lon")


@dataclass(frozen=True)
class NormalizationInfo:
    state_names: Tuple[str, ...]
    state_units: Tuple[str, ...]
    delta_names: Tuple[str, ...]
    delta_mean: np.ndarray
    delta_std: np.ndarray
    delta_safe_std: np.ndarray
    lev: np.ndarray
    metadata: Dict[str, object]


class MetricAccumulator:
    """按垂直层累计面积加权误差和相关统计。"""

    def __init__(self, n_levels: int) -> None:
        self.n_levels = int(n_levels)
        self.total_count = np.zeros(n_levels, dtype=np.int64)
        self.valid_count = np.zeros(n_levels, dtype=np.int64)
        self.sum_w = np.zeros(n_levels, dtype=np.float64)

        self.sum_error = np.zeros(n_levels, dtype=np.float64)
        self.sum_abs_error = np.zeros(n_levels, dtype=np.float64)
        self.sum_sq_error = np.zeros(n_levels, dtype=np.float64)

        self.sum_norm_error = np.zeros(n_levels, dtype=np.float64)
        self.sum_norm_abs_error = np.zeros(n_levels, dtype=np.float64)
        self.sum_norm_sq_error = np.zeros(n_levels, dtype=np.float64)

        self.sum_pred = np.zeros(n_levels, dtype=np.float64)
        self.sum_target = np.zeros(n_levels, dtype=np.float64)
        self.sum_pred_sq = np.zeros(n_levels, dtype=np.float64)
        self.sum_target_sq = np.zeros(n_levels, dtype=np.float64)
        self.sum_pred_target = np.zeros(n_levels, dtype=np.float64)

    def update(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
        area_weights: np.ndarray,
        delta_safe_std: np.ndarray,
    ) -> Dict[str, object]:
        """
        prediction/target: [lev, lat, lon]
        area_weights: [lat, lon]
        delta_safe_std: [lev]

        返回当前单个样本、单个变量跨全部层和网格的汇总。
        """
        pred = np.ma.asarray(prediction)
        truth = np.ma.asarray(target)

        pred_values = np.asarray(pred.filled(np.nan), dtype=np.float64)
        truth_values = np.asarray(truth.filled(np.nan), dtype=np.float64)
        invalid = (
            np.ma.getmaskarray(pred)
            | np.ma.getmaskarray(truth)
            | ~np.isfinite(pred_values)
            | ~np.isfinite(truth_values)
        )

        if pred_values.shape != truth_values.shape:
            raise ValueError(
                f"prediction/target 形状不一致："
                f"{pred_values.shape} vs {truth_values.shape}"
            )
        if pred_values.ndim != 3:
            raise ValueError(
                f"状态单变量应为 [lev,lat,lon]，实际 {pred_values.shape}"
            )
        if pred_values.shape[0] != self.n_levels:
            raise ValueError(
                f"数据层数={pred_values.shape[0]}，统计层数={self.n_levels}"
            )
        if area_weights.shape != pred_values.shape[1:]:
            raise ValueError(
                f"面积权重形状={area_weights.shape}，"
                f"空间形状={pred_values.shape[1:]}"
            )
        if delta_safe_std.shape != (self.n_levels,):
            raise ValueError(
                f"delta_safe_std 形状={delta_safe_std.shape}，"
                f"预期={(self.n_levels,)}"
            )

        weights = np.broadcast_to(
            area_weights[None, :, :], pred_values.shape
        ).astype(np.float64, copy=True)
        weights[invalid] = 0.0

        valid = ~invalid
        error = pred_values - truth_values
        error[invalid] = 0.0
        pred_clean = pred_values.copy()
        truth_clean = truth_values.copy()
        pred_clean[invalid] = 0.0
        truth_clean[invalid] = 0.0

        scale = delta_safe_std[:, None, None]
        norm_error = error / scale

        axes = (1, 2)
        self.total_count += np.prod(pred_values.shape[1:], dtype=np.int64)
        self.valid_count += np.sum(valid, axis=axes, dtype=np.int64)

        sum_w = np.sum(weights, axis=axes, dtype=np.float64)
        self.sum_w += sum_w

        self.sum_error += np.sum(weights * error, axis=axes)
        self.sum_abs_error += np.sum(weights * np.abs(error), axis=axes)
        self.sum_sq_error += np.sum(weights * error * error, axis=axes)

        self.sum_norm_error += np.sum(weights * norm_error, axis=axes)
        self.sum_norm_abs_error += np.sum(
            weights * np.abs(norm_error), axis=axes
        )
        self.sum_norm_sq_error += np.sum(
            weights * norm_error * norm_error, axis=axes
        )

        self.sum_pred += np.sum(weights * pred_clean, axis=axes)
        self.sum_target += np.sum(weights * truth_clean, axis=axes)
        self.sum_pred_sq += np.sum(
            weights * pred_clean * pred_clean, axis=axes
        )
        self.sum_target_sq += np.sum(
            weights * truth_clean * truth_clean, axis=axes
        )
        self.sum_pred_target += np.sum(
            weights * pred_clean * truth_clean, axis=axes
        )

        # 当前样本跨层汇总，用于时间分组和 sample-variable 报告。
        total_w = float(np.sum(weights))
        if total_w <= 0:
            return {
                "valid_count": 0,
                "sum_w": 0.0,
                "bias": None,
                "mae": None,
                "rmse": None,
                "normalized_bias": None,
                "normalized_mae": None,
                "normalized_rmse": None,
            }

        return {
            "valid_count": int(np.sum(valid)),
            "sum_w": total_w,
            "bias": float(np.sum(weights * error) / total_w),
            "mae": float(np.sum(weights * np.abs(error)) / total_w),
            "rmse": float(
                np.sqrt(np.sum(weights * error * error) / total_w)
            ),
            "normalized_bias": float(
                np.sum(weights * norm_error) / total_w
            ),
            "normalized_mae": float(
                np.sum(weights * np.abs(norm_error)) / total_w
            ),
            "normalized_rmse": float(
                np.sqrt(
                    np.sum(weights * norm_error * norm_error) / total_w
                )
            ),
        }

    @staticmethod
    def _safe_divide(
        numerator: np.ndarray, denominator: np.ndarray
    ) -> np.ndarray:
        output = np.full_like(numerator, np.nan, dtype=np.float64)
        valid = denominator > 0
        output[valid] = numerator[valid] / denominator[valid]
        return output

    def finalize(self) -> Dict[str, np.ndarray]:
        mean_pred = self._safe_divide(self.sum_pred, self.sum_w)
        mean_target = self._safe_divide(self.sum_target, self.sum_w)

        mse = self._safe_divide(self.sum_sq_error, self.sum_w)
        rmse = np.sqrt(np.maximum(mse, 0.0))
        mae = self._safe_divide(self.sum_abs_error, self.sum_w)
        bias = self._safe_divide(self.sum_error, self.sum_w)

        normalized_mse = self._safe_divide(
            self.sum_norm_sq_error, self.sum_w
        )
        normalized_rmse = np.sqrt(np.maximum(normalized_mse, 0.0))
        normalized_mae = self._safe_divide(
            self.sum_norm_abs_error, self.sum_w
        )
        normalized_bias = self._safe_divide(
            self.sum_norm_error, self.sum_w
        )

        target_second = self._safe_divide(
            self.sum_target_sq, self.sum_w
        )
        pred_second = self._safe_divide(
            self.sum_pred_sq, self.sum_w
        )
        cross_mean = self._safe_divide(
            self.sum_pred_target, self.sum_w
        )

        target_variance = np.maximum(
            target_second - mean_target * mean_target, 0.0
        )
        pred_variance = np.maximum(
            pred_second - mean_pred * mean_pred, 0.0
        )
        target_std = np.sqrt(target_variance)
        pred_std = np.sqrt(pred_variance)

        covariance = cross_mean - mean_pred * mean_target
        correlation = np.full(self.n_levels, np.nan, dtype=np.float64)
        corr_denom = pred_std * target_std
        corr_valid = corr_denom > 0
        correlation[corr_valid] = (
            covariance[corr_valid] / corr_denom[corr_valid]
        )
        correlation = np.clip(correlation, -1.0, 1.0)

        # R² = 1 - SSE / SST，其中 SST 为目标相对其加权均值的平方和。
        sst = self.sum_w * target_variance
        r2 = np.full(self.n_levels, np.nan, dtype=np.float64)
        r2_valid = sst > 0
        r2[r2_valid] = 1.0 - (
            self.sum_sq_error[r2_valid] / sst[r2_valid]
        )

        missing_fraction = np.full(
            self.n_levels, np.nan, dtype=np.float64
        )
        nonempty = self.total_count > 0
        missing_fraction[nonempty] = (
            self.total_count[nonempty] - self.valid_count[nonempty]
        ) / self.total_count[nonempty]

        return {
            "total_count": self.total_count.copy(),
            "valid_count": self.valid_count.copy(),
            "missing_fraction": missing_fraction,
            "sum_w": self.sum_w.copy(),
            "bias": bias,
            "mae": mae,
            "rmse": rmse,
            "normalized_bias": normalized_bias,
            "normalized_mae": normalized_mae,
            "normalized_rmse": normalized_rmse,
            "mean_prediction": mean_pred,
            "mean_target": mean_target,
            "std_prediction": pred_std,
            "std_target": target_std,
            "correlation": correlation,
            "r2": r2,
        }


class AggregateNormalizedMetrics:
    """跨变量/跨层累计无量纲误差。"""

    def __init__(self) -> None:
        self.sum_w = 0.0
        self.sum_error = 0.0
        self.sum_abs_error = 0.0
        self.sum_sq_error = 0.0
        self.valid_count = 0

    def update(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
        area_weights: np.ndarray,
        delta_safe_std: np.ndarray,
    ) -> None:
        pred = np.ma.asarray(prediction)
        truth = np.ma.asarray(target)
        p = np.asarray(pred.filled(np.nan), dtype=np.float64)
        t = np.asarray(truth.filled(np.nan), dtype=np.float64)
        invalid = (
            np.ma.getmaskarray(pred)
            | np.ma.getmaskarray(truth)
            | ~np.isfinite(p)
            | ~np.isfinite(t)
        )

        weights = np.broadcast_to(
            area_weights[None, :, :], p.shape
        ).astype(np.float64, copy=True)
        weights[invalid] = 0.0

        norm_error = (p - t) / delta_safe_std[:, None, None]
        norm_error[invalid] = 0.0

        self.sum_w += float(np.sum(weights))
        self.sum_error += float(np.sum(weights * norm_error))
        self.sum_abs_error += float(
            np.sum(weights * np.abs(norm_error))
        )
        self.sum_sq_error += float(
            np.sum(weights * norm_error * norm_error)
        )
        self.valid_count += int(np.sum(~invalid))

    def finalize(self) -> Dict[str, object]:
        if self.sum_w <= 0:
            return {
                "valid_count": self.valid_count,
                "sum_w": self.sum_w,
                "normalized_bias": None,
                "normalized_mae": None,
                "normalized_rmse": None,
            }
        return {
            "valid_count": self.valid_count,
            "sum_w": self.sum_w,
            "normalized_bias": self.sum_error / self.sum_w,
            "normalized_mae": self.sum_abs_error / self.sum_w,
            "normalized_rmse": math.sqrt(
                self.sum_sq_error / self.sum_w
            ),
        }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="评估一小时持续性基线 X_pred(t+1)=X(t)。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--index-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--normalization-npz", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="test",
    )
    parser.add_argument(
        "--weighting",
        choices=("coslat", "uniform"),
        default="coslat",
    )
    parser.add_argument(
        "--variables",
        default=None,
        help="逗号分隔的状态变量；默认使用 NPZ 中全部 state_names",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="仅评估前 N 个筛选后样本，用于试运行",
    )
    parser.add_argument(
        "--sample-stride",
        type=int,
        default=1,
        help="每隔多少个样本取一个；正式评价应为 1",
    )
    parser.add_argument(
        "--block-records",
        type=int,
        default=4,
        help="同一日文件内每次读取的时间记录数",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument(
        "--no-sample-metrics",
        action="store_true",
        help="不写每样本-变量指标，以减小输出",
    )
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


def validate_output(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"输出已存在：{path}；覆盖请加 --overwrite")


def write_csv_atomic(
    path: Path, frame: pd.DataFrame, overwrite: bool
) -> None:
    validate_output(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def write_json_atomic(
    path: Path, payload: Mapping[str, object], overwrite: bool
) -> None:
    validate_output(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def read_time_block(
    variable: nc.Variable, indices: Sequence[int]
) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64)
    if values.size == 0:
        raise ValueError("不能读取空时间下标")
    if values.size == 1:
        index = int(values[0])
        return variable[index:index + 1, ...]
    if np.all(np.diff(values) == 1):
        return variable[int(values[0]):int(values[-1]) + 1, ...]
    return variable[values, ...]


def chunked(values: Sequence[int], size: int) -> Iterable[Sequence[int]]:
    for start in range(0, len(values), size):
        yield values[start:start + size]


def load_index(
    index_csv: Path,
    data_dir: Path,
    split: str,
    sample_stride: int,
    max_samples: Optional[int],
) -> pd.DataFrame:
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
        raise ValueError("sample_id 不唯一")

    df = df.sort_values(
        ["_input_dt", "_target_dt"], kind="stable"
    ).reset_index(drop=True)

    if sample_stride <= 0:
        raise ValueError("--sample-stride 必须大于 0")
    if sample_stride > 1:
        logging.warning(
            "当前 sample_stride=%d，只评估抽样样本；正式评价应设为 1",
            sample_stride,
        )
        df = df.iloc[::sample_stride].copy().reset_index(drop=True)

    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("--max-samples 必须大于 0")
        logging.warning(
            "当前仅评估前 %d 个样本；该结果不能作为正式基线",
            max_samples,
        )
        df = df.head(max_samples).copy().reset_index(drop=True)

    df["_input_path"] = [
        resolve_path(x, data_dir) for x in df["input_file"]
    ]
    df["_target_path"] = [
        resolve_path(x, data_dir) for x in df["target_file"]
    ]

    all_paths = set(df["_input_path"]) | set(df["_target_path"])
    missing_paths = [str(p) for p in all_paths if not p.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "索引引用的状态文件不存在，例如：\n"
            + "\n".join(sorted(missing_paths)[:20])
        )

    df["_sample_ordinal"] = np.arange(len(df), dtype=np.int64)
    df["_input_time_key"] = df["_input_dt"].astype("int64")
    df["_target_time_key"] = df["_target_dt"].astype("int64")
    return df


def load_normalization(path: Path) -> NormalizationInfo:
    if not path.is_file():
        raise FileNotFoundError(f"归一化 NPZ 不存在：{path}")

    with np.load(path, allow_pickle=False) as z:
        required = [
            "state_names",
            "state_units",
            "delta_state_names",
            "delta_state_mean",
            "delta_state_std",
            "delta_state_safe_std",
            "lev",
        ]
        missing = [key for key in required if key not in z.files]
        if missing:
            raise KeyError(f"归一化 NPZ 缺少：{missing}")

        state_names = tuple(z["state_names"].astype(str).tolist())
        state_units = tuple(z["state_units"].astype(str).tolist())
        delta_names = tuple(
            z["delta_state_names"].astype(str).tolist()
        )
        delta_mean = np.asarray(
            z["delta_state_mean"], dtype=np.float64
        )
        delta_std = np.asarray(
            z["delta_state_std"], dtype=np.float64
        )
        delta_safe_std = np.asarray(
            z["delta_state_safe_std"], dtype=np.float64
        )
        lev = np.asarray(z["lev"], dtype=np.float64)

        metadata: Dict[str, object] = {}
        for key in (
            "format_version",
            "source_index_csv",
            "data_dir",
            "split",
            "state_time_scope",
            "std_definition",
        ):
            if key in z.files:
                value = z[key].astype(str).tolist()
                metadata[key] = value[0] if len(value) == 1 else value

    if state_names != delta_names:
        raise ValueError(
            "state_names 与 delta_state_names 的变量顺序不一致"
        )
    if len(state_units) != len(state_names):
        raise ValueError("state_units 长度与 state_names 不一致")

    expected_shape = (len(state_names), len(lev))
    for name, values in (
        ("delta_state_mean", delta_mean),
        ("delta_state_std", delta_std),
        ("delta_state_safe_std", delta_safe_std),
    ):
        if values.shape != expected_shape:
            raise ValueError(
                f"{name} 形状={values.shape}，预期={expected_shape}"
            )

    if (
        not np.all(np.isfinite(delta_safe_std))
        or np.any(delta_safe_std <= 0)
    ):
        raise ValueError("delta_state_safe_std 必须为有限正值")

    return NormalizationInfo(
        state_names=state_names,
        state_units=state_units,
        delta_names=delta_names,
        delta_mean=delta_mean,
        delta_std=delta_std,
        delta_safe_std=delta_safe_std,
        lev=lev,
        metadata=metadata,
    )


def select_variables(
    norm: NormalizationInfo, value: Optional[str]
) -> Tuple[List[str], List[int], List[str]]:
    if value is None:
        names = list(norm.state_names)
    else:
        names = [x.strip() for x in value.split(",") if x.strip()]
        if not names:
            raise ValueError("--variables 不能为空")

    unknown = [name for name in names if name not in norm.state_names]
    if unknown:
        raise ValueError(
            f"变量不在 normalization state_names 中：{unknown}"
        )

    if len(set(names)) != len(names):
        raise ValueError("--variables 中有重复变量")

    indices = [norm.state_names.index(name) for name in names]
    units = [norm.state_units[index] for index in indices]
    return names, indices, units


def build_state_references(df: pd.DataFrame) -> pd.DataFrame:
    input_refs = pd.DataFrame({
        "_timestamp": df["_input_dt"],
        "_time_key": df["_input_time_key"],
        "_path": df["_input_path"],
        "_time_index": df["input_time_index"].astype(int),
    })
    target_refs = pd.DataFrame({
        "_timestamp": df["_target_dt"],
        "_time_key": df["_target_time_key"],
        "_path": df["_target_path"],
        "_time_index": df["target_time_index"].astype(int),
    })

    refs = pd.concat([input_refs, target_refs], ignore_index=True)
    refs = refs.sort_values("_timestamp", kind="stable").reset_index(drop=True)

    for timestamp, group in refs.groupby("_timestamp", sort=False):
        unique = group[["_path", "_time_index"]].drop_duplicates()
        if len(unique) != 1:
            raise ValueError(
                f"时间戳 {timestamp} 映射到多个文件位置：\n"
                + unique.to_string(index=False)
            )

    return refs.drop_duplicates(
        "_timestamp", keep="first"
    ).reset_index(drop=True)


def build_pair_map(df: pd.DataFrame) -> Dict[Tuple[int, int], Dict[str, object]]:
    pair_map: Dict[Tuple[int, int], Dict[str, object]] = {}
    for _, row in df.iterrows():
        key = (
            int(row["_input_time_key"]),
            int(row["_target_time_key"]),
        )
        if key in pair_map:
            raise ValueError(f"重复样本时间对：{key}")
        pair_map[key] = {
            "sample_id": str(row["sample_id"]),
            "split": str(row["split"]),
            "input_time_utc": str(row["input_time_utc"]),
            "target_time_utc": str(row["target_time_utc"]),
            "input_hour": int(row["input_hour"]),
            "input_month_key": str(row["input_month_key"]),
            "is_cross_day": int(row["is_cross_day"]),
            "is_cross_month": int(row["is_cross_month"]),
            "sample_ordinal": int(row["_sample_ordinal"]),
        }
    return pair_map


def read_grid(
    first_path: Path, weighting: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with nc.Dataset(first_path, "r") as ds:
        for name in ("lev", "lat", "lon"):
            if name not in ds.variables:
                raise KeyError(f"{first_path.name} 缺少坐标 {name}")
        lev = np.asarray(ds.variables["lev"][:], dtype=np.float64)
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)

    if weighting == "uniform":
        weights = np.ones((len(lat), len(lon)), dtype=np.float64)
    else:
        coslat = np.cos(np.deg2rad(lat))
        coslat = np.clip(coslat, 0.0, None)
        weights = np.broadcast_to(
            coslat[:, None], (len(lat), len(lon))
        ).astype(np.float64, copy=True)

    if not np.any(weights > 0):
        raise ValueError("面积权重全部为 0")
    return lev, lat, lon, weights


def validate_file_grid_and_variable(
    ds: nc.Dataset,
    path: Path,
    variable_name: str,
    reference_grid: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> nc.Variable:
    for name, reference in zip(("lev", "lat", "lon"), reference_grid):
        if name not in ds.variables:
            raise KeyError(f"{path.name} 缺少坐标 {name}")
        values = np.asarray(ds.variables[name][:], dtype=np.float64)
        if values.shape != reference.shape or not np.allclose(
            values, reference, rtol=0.0, atol=1e-10
        ):
            raise ValueError(f"{path.name} 的 {name} 坐标与参考网格不一致")

    if variable_name not in ds.variables:
        raise KeyError(f"{path.name} 缺少变量 {variable_name}")
    variable = ds.variables[variable_name]
    if tuple(variable.dimensions) != EXPECTED_STATE_DIMS:
        raise ValueError(
            f"{path.name}/{variable_name} 维度={variable.dimensions}，"
            f"预期={EXPECTED_STATE_DIMS}"
        )
    return variable


def aggregate_variable_from_levels(
    finalized: Mapping[str, np.ndarray]
) -> Dict[str, object]:
    sum_w = np.asarray(finalized["sum_w"], dtype=np.float64)
    valid = sum_w > 0
    if not valid.any():
        return {
            "valid_count": 0,
            "missing_fraction": None,
            "bias": None,
            "mae": None,
            "rmse": None,
            "normalized_bias": None,
            "normalized_mae": None,
            "normalized_rmse": None,
            "correlation_weighted_mean": None,
            "r2_weighted_mean": None,
        }

    total_w = float(np.sum(sum_w[valid]))

    # 按层已有的指标结合每层面积权重重新汇总。
    bias = float(np.sum(
        sum_w[valid] * np.asarray(finalized["bias"])[valid]
    ) / total_w)
    mae = float(np.sum(
        sum_w[valid] * np.asarray(finalized["mae"])[valid]
    ) / total_w)
    rmse = float(np.sqrt(np.sum(
        sum_w[valid] * np.asarray(finalized["rmse"])[valid] ** 2
    ) / total_w))

    nbias = float(np.sum(
        sum_w[valid]
        * np.asarray(finalized["normalized_bias"])[valid]
    ) / total_w)
    nmae = float(np.sum(
        sum_w[valid]
        * np.asarray(finalized["normalized_mae"])[valid]
    ) / total_w)
    nrmse = float(np.sqrt(np.sum(
        sum_w[valid]
        * np.asarray(finalized["normalized_rmse"])[valid] ** 2
    ) / total_w))

    correlation = np.asarray(finalized["correlation"], dtype=np.float64)
    r2 = np.asarray(finalized["r2"], dtype=np.float64)
    corr_valid = valid & np.isfinite(correlation)
    r2_valid = valid & np.isfinite(r2)

    total_count = int(np.sum(finalized["total_count"]))
    valid_count = int(np.sum(finalized["valid_count"]))
    missing_fraction = (
        (total_count - valid_count) / total_count
        if total_count > 0 else None
    )

    return {
        "valid_count": valid_count,
        "missing_fraction": missing_fraction,
        "bias": bias,
        "mae": mae,
        "rmse": rmse,
        "normalized_bias": nbias,
        "normalized_mae": nmae,
        "normalized_rmse": nrmse,
        "correlation_weighted_mean": (
            float(np.sum(
                sum_w[corr_valid] * correlation[corr_valid]
            ) / np.sum(sum_w[corr_valid]))
            if corr_valid.any() else None
        ),
        "r2_weighted_mean": (
            float(np.sum(
                sum_w[r2_valid] * r2[r2_valid]
            ) / np.sum(sum_w[r2_valid]))
            if r2_valid.any() else None
        ),
    }


def make_group_key(
    pair_info: Mapping[str, object], group_type: str
) -> str:
    if group_type == "hour":
        return f"{int(pair_info['input_hour']):02d}"
    if group_type == "month":
        return str(pair_info["input_month_key"])
    if group_type == "cross_day":
        return str(int(pair_info["is_cross_day"]))
    if group_type == "cross_month":
        return str(int(pair_info["is_cross_month"]))
    raise ValueError(group_type)


def update_group_metric(
    store: Dict[Tuple[str, str, str], AggregateNormalizedMetrics],
    group_type: str,
    pair_info: Mapping[str, object],
    variable_name: str,
    prediction: np.ndarray,
    target: np.ndarray,
    area_weights: np.ndarray,
    delta_safe_std: np.ndarray,
) -> None:
    group_value = make_group_key(pair_info, group_type)
    key = (group_type, group_value, variable_name)
    store.setdefault(key, AggregateNormalizedMetrics())
    store[key].update(
        prediction, target, area_weights, delta_safe_std
    )


def evaluate_variable(
    variable_name: str,
    variable_index: int,
    unit: str,
    refs: pd.DataFrame,
    pair_map: Mapping[Tuple[int, int], Mapping[str, object]],
    grid: Tuple[np.ndarray, np.ndarray, np.ndarray],
    area_weights: np.ndarray,
    delta_safe_std: np.ndarray,
    block_records: int,
    save_sample_metrics: bool,
    grouped_metrics: Dict[
        Tuple[str, str, str], AggregateNormalizedMetrics
    ],
    overall_metrics: AggregateNormalizedMetrics,
) -> Tuple[
    MetricAccumulator,
    List[Dict[str, object]],
    int,
]:
    lev, lat, lon = grid
    accumulator = MetricAccumulator(len(lev))
    sample_rows: List[Dict[str, object]] = []

    previous_data: Optional[np.ma.MaskedArray] = None
    previous_time_key: Optional[int] = None
    matched_pairs = 0

    file_groups = list(refs.groupby("_path", sort=False))
    for file_number, (path_obj, group) in enumerate(file_groups, start=1):
        path = Path(path_obj)
        group = group.sort_values("_timestamp", kind="stable")
        indices = group["_time_index"].astype(int).tolist()
        time_keys = group["_time_key"].astype(np.int64).tolist()

        logging.debug(
            "[%s] 文件 %d/%d：%s，%d 个时刻",
            variable_name, file_number, len(file_groups),
            path.name, len(indices),
        )

        with nc.Dataset(path, "r") as ds:
            variable = validate_file_grid_and_variable(
                ds, path, variable_name, (lev, lat, lon)
            )

            positions = list(range(len(indices)))
            for block_positions in chunked(positions, block_records):
                block_indices = [
                    indices[position] for position in block_positions
                ]
                block = read_time_block(variable, block_indices)

                for local_index, position in enumerate(block_positions):
                    current = np.ma.asarray(block[local_index])
                    current_time_key = int(time_keys[position])

                    if (
                        previous_data is not None
                        and previous_time_key is not None
                    ):
                        pair_key = (
                            previous_time_key, current_time_key
                        )
                        pair_info = pair_map.get(pair_key)
                        if pair_info is not None:
                            # 持续性：预测下一小时等于当前小时。
                            prediction = previous_data
                            target = current
                            sample_metric = accumulator.update(
                                prediction,
                                target,
                                area_weights,
                                delta_safe_std,
                            )
                            overall_metrics.update(
                                prediction,
                                target,
                                area_weights,
                                delta_safe_std,
                            )
                            for group_type in (
                                "hour",
                                "month",
                                "cross_day",
                                "cross_month",
                            ):
                                update_group_metric(
                                    grouped_metrics,
                                    group_type,
                                    pair_info,
                                    variable_name,
                                    prediction,
                                    target,
                                    area_weights,
                                    delta_safe_std,
                                )

                            matched_pairs += 1
                            if save_sample_metrics:
                                sample_rows.append({
                                    "sample_id": pair_info["sample_id"],
                                    "split": pair_info["split"],
                                    "input_time_utc": pair_info[
                                        "input_time_utc"
                                    ],
                                    "target_time_utc": pair_info[
                                        "target_time_utc"
                                    ],
                                    "input_hour": pair_info["input_hour"],
                                    "input_month_key": pair_info[
                                        "input_month_key"
                                    ],
                                    "is_cross_day": pair_info[
                                        "is_cross_day"
                                    ],
                                    "is_cross_month": pair_info[
                                        "is_cross_month"
                                    ],
                                    "variable": variable_name,
                                    "units": unit,
                                    **sample_metric,
                                })

                    previous_data = np.ma.array(current, copy=True)
                    previous_time_key = current_time_key

    return accumulator, sample_rows, matched_pairs


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    if args.block_records <= 0:
        raise ValueError("--block-records 必须大于 0")

    index_csv = args.index_csv.resolve()
    normalization_npz = args.normalization_npz.resolve()
    data_dir = (
        args.data_dir.resolve()
        if args.data_dir is not None else index_csv.parent
    )

    index = load_index(
        index_csv=index_csv,
        data_dir=data_dir,
        split=args.split,
        sample_stride=args.sample_stride,
        max_samples=args.max_samples,
    )
    norm = load_normalization(normalization_npz)
    variable_names, variable_indices, variable_units = select_variables(
        norm, args.variables
    )

    refs = build_state_references(index)
    pair_map = build_pair_map(index)

    first_path = Path(refs.iloc[0]["_path"])
    lev, lat, lon, area_weights = read_grid(
        first_path, args.weighting
    )
    if lev.shape != norm.lev.shape or not np.allclose(
        lev, norm.lev, rtol=0.0, atol=1e-10
    ):
        raise ValueError(
            "NetCDF lev 与归一化 NPZ lev 不一致"
        )

    logging.info("索引：%s", index_csv)
    logging.info("split=%s，评价样本数=%d", args.split, len(index))
    logging.info("唯一状态时刻数=%d", len(refs))
    logging.info("状态变量数=%d", len(variable_names))
    logging.info("面积权重=%s", args.weighting)

    started = datetime.now()
    level_rows: List[Dict[str, object]] = []
    variable_rows: List[Dict[str, object]] = []
    sample_rows: List[Dict[str, object]] = []
    grouped_metrics: Dict[
        Tuple[str, str, str], AggregateNormalizedMetrics
    ] = {}
    overall_metrics = AggregateNormalizedMetrics()

    for order, (name, index_in_npz, unit) in enumerate(
        zip(variable_names, variable_indices, variable_units),
        start=1,
    ):
        logging.info(
            "评价变量 %d/%d：%s",
            order, len(variable_names), name,
        )
        accumulator, current_sample_rows, matched_pairs = (
            evaluate_variable(
                variable_name=name,
                variable_index=index_in_npz,
                unit=unit,
                refs=refs,
                pair_map=pair_map,
                grid=(lev, lat, lon),
                area_weights=area_weights,
                delta_safe_std=norm.delta_safe_std[index_in_npz],
                block_records=args.block_records,
                save_sample_metrics=not args.no_sample_metrics,
                grouped_metrics=grouped_metrics,
                overall_metrics=overall_metrics,
            )
        )

        if matched_pairs != len(index):
            raise RuntimeError(
                f"{name} 只匹配到 {matched_pairs}/{len(index)} 个样本。"
                "请检查状态时刻排序、跨日文件或索引。"
            )

        finalized = accumulator.finalize()
        for level_index in range(len(lev)):
            level_rows.append({
                "split": args.split,
                "variable": name,
                "units": unit,
                "level_index": level_index,
                "lev_value": float(lev[level_index]),
                "total_count": int(
                    finalized["total_count"][level_index]
                ),
                "valid_count": int(
                    finalized["valid_count"][level_index]
                ),
                "missing_fraction": float(
                    finalized["missing_fraction"][level_index]
                ),
                "area_weight_sum": float(
                    finalized["sum_w"][level_index]
                ),
                "bias": float(finalized["bias"][level_index]),
                "mae": float(finalized["mae"][level_index]),
                "rmse": float(finalized["rmse"][level_index]),
                "normalized_bias": float(
                    finalized["normalized_bias"][level_index]
                ),
                "normalized_mae": float(
                    finalized["normalized_mae"][level_index]
                ),
                "normalized_rmse": float(
                    finalized["normalized_rmse"][level_index]
                ),
                "mean_prediction": float(
                    finalized["mean_prediction"][level_index]
                ),
                "mean_target": float(
                    finalized["mean_target"][level_index]
                ),
                "std_prediction": float(
                    finalized["std_prediction"][level_index]
                ),
                "std_target": float(
                    finalized["std_target"][level_index]
                ),
                "correlation": (
                    float(finalized["correlation"][level_index])
                    if np.isfinite(
                        finalized["correlation"][level_index]
                    ) else None
                ),
                "r2": (
                    float(finalized["r2"][level_index])
                    if np.isfinite(finalized["r2"][level_index])
                    else None
                ),
                "delta_safe_std": float(
                    norm.delta_safe_std[index_in_npz, level_index]
                ),
            })

        variable_rows.append({
            "split": args.split,
            "variable": name,
            "units": unit,
            **aggregate_variable_from_levels(finalized),
        })
        sample_rows.extend(current_sample_rows)

    group_rows: List[Dict[str, object]] = []
    for (group_type, group_value, variable_name), metric in sorted(
        grouped_metrics.items()
    ):
        group_rows.append({
            "split": args.split,
            "group_type": group_type,
            "group_value": group_value,
            "variable": variable_name,
            **metric.finalize(),
        })

    elapsed = datetime.now() - started

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else normalization_npz.parent / "persistence"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output_prefix:
        prefix = args.output_prefix
    else:
        index_name = index_csv.stem
        if index_name.startswith("sample_index_"):
            index_name = index_name[len("sample_index_"):]
        prefix = f"persistence_{index_name}_{args.split}"

    level_path = output_dir / f"{prefix}.by_level.csv"
    variable_path = output_dir / f"{prefix}.by_variable.csv"
    group_path = output_dir / f"{prefix}.by_group.csv"
    sample_path = output_dir / f"{prefix}.by_sample_variable.csv"
    summary_path = output_dir / f"{prefix}.summary.json"

    level_df = pd.DataFrame(level_rows)
    variable_df = pd.DataFrame(variable_rows)
    group_df = pd.DataFrame(group_rows)
    sample_df = pd.DataFrame(sample_rows)

    headline = overall_metrics.finalize()
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": Path(__file__).name,
        "baseline": {
            "name": "one_hour_persistence",
            "prediction": "X_pred(t+1) = X(t)",
            "predicted_increment": "delta_X_pred = 0",
            "error_sign": "prediction_minus_target",
        },
        "source_index_csv": str(index_csv),
        "normalization_npz": str(normalization_npz),
        "normalization_metadata": norm.metadata,
        "data_dir": str(data_dir),
        "split": args.split,
        "sample_count": int(len(index)),
        "unique_state_time_count": int(len(refs)),
        "time_start": str(index["_input_dt"].min()),
        "time_end": str(index["_target_dt"].max()),
        "variables": variable_names,
        "variable_count": len(variable_names),
        "vertical_level_count": int(len(lev)),
        "grid_shape": {
            "lev": int(len(lev)),
            "lat": int(len(lat)),
            "lon": int(len(lon)),
        },
        "weighting": args.weighting,
        "headline_normalized_metrics": headline,
        "metric_definitions": {
            "bias": "weighted mean(prediction-target)",
            "mae": "weighted mean(abs(prediction-target))",
            "rmse": "sqrt(weighted mean((prediction-target)^2))",
            "normalized_error": (
                "(prediction-target) / "
                "training delta_state_safe_std(variable,level)"
            ),
            "correlation": (
                "weighted Pearson correlation between X(t) and X(t+1)"
            ),
            "r2": (
                "1 - weighted SSE / weighted target SST; "
                "negative values are possible"
            ),
        },
        "interpretation": [
            "持续性基线的原始误差等于一小时状态变化量的相反数。",
            "跨物种总体只报告标准化指标，避免混合不同量纲。",
            "by_variable 跨层汇总默认按每层有效面积权重合并，"
            "不是空气质量或质量加权的垂直积分。",
            "后续神经网络应在相同 split、变量、权重和指标下优于该基线。",
        ],
        "sample_stride": args.sample_stride,
        "max_samples": args.max_samples,
        "outputs": {
            "by_level_csv": str(level_path),
            "by_variable_csv": str(variable_path),
            "by_group_csv": str(group_path),
            "by_sample_variable_csv": (
                None if args.no_sample_metrics else str(sample_path)
            ),
            "summary_json": str(summary_path),
        },
        "elapsed_seconds": elapsed.total_seconds(),
    }

    paths_to_write = [
        level_path, variable_path, group_path, summary_path
    ]
    if not args.no_sample_metrics:
        paths_to_write.append(sample_path)
    for path in paths_to_write:
        validate_output(path, args.overwrite)

    write_csv_atomic(level_path, level_df, overwrite=True)
    write_csv_atomic(variable_path, variable_df, overwrite=True)
    write_csv_atomic(group_path, group_df, overwrite=True)
    if not args.no_sample_metrics:
        write_csv_atomic(sample_path, sample_df, overwrite=True)
    write_json_atomic(summary_path, summary, overwrite=True)

    print("\n========== 持续性基线评价完成 ==========")
    print(f"split               : {args.split}")
    print(f"样本数              : {len(index)}")
    print(f"状态变量数          : {len(variable_names)}")
    print(f"面积权重            : {args.weighting}")
    print(
        "总体 normalized RMSE : "
        f"{headline['normalized_rmse']}"
    )
    print(
        "总体 normalized MAE  : "
        f"{headline['normalized_mae']}"
    )
    print(f"逐层指标            : {level_path}")
    print(f"逐变量指标          : {variable_path}")
    print(f"分组指标            : {group_path}")
    if not args.no_sample_metrics:
        print(f"逐样本-变量指标     : {sample_path}")
    print(f"摘要                : {summary_path}")
    print(f"运行时间            : {elapsed}")
    print("========================================")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        logging.error("用户中断")
        raise SystemExit(130)
    except Exception as exc:
        logging.exception("持续性基线评价失败：%s", exc)
        raise SystemExit(1)

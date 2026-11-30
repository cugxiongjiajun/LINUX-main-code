#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_train_m1.py

训练 GEOS-Chem 一小时状态增量预测的 M1 ResCNN：

    M1: X_norm(t) -> ΔX_norm(t)

输入和标签由 05_geoschem_dataset.py 提供，模型由 06_model_rescnn.py 提供。
本脚本负责完整训练流程，而不重新实现 Dataset 或模型结构。

核心功能
--------
1. 训练集/验证集分别读取，归一化参数始终使用训练集 NPZ。
2. 默认使用 cos(latitude) 面积加权 Huber loss，降低少量极端归一化值
   对训练的支配作用；也支持面积加权 MSE。
3. 使用无量纲 normalized RMSE/MAE/Bias 评价模型，并计算相对于物理
   持续性基线 ΔX_pred=0 的技能分数。
4. 支持 CUDA AMP、梯度累积、梯度裁剪、梯度检查点、TF32。
5. 支持 warmup + cosine、ReduceLROnPlateau 或固定学习率。
6. 保存 best/last/周期 checkpoint，支持断点续训。
7. 输出 history.csv、best_validation.by_variable.csv、config.json、
   summary.json 和 train.log。
8. 默认只使用 train/val；测试集必须留到 09 的最终独立评价。

依赖
----
Python >= 3.9
numpy
pandas
netCDF4
torch

注意
----
当前服务器如果存在不兼容的本地 cuDNN，启动本脚本前应清除：

    unset LD_LIBRARY_PATH
    unset LD_PRELOAD
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import math
import os
import platform
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


# =============================================================================
# 1. 常量
# =============================================================================

VALID_LOSSES = {"huber", "mse"}
VALID_SCHEDULERS = {"cosine", "plateau", "none"}


# =============================================================================
# 2. 通用工具
# =============================================================================


def import_python_module(path: Path, module_name: str):
    """从指定文件导入模块，并使用稳定模块名注册到 sys.modules。"""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Python 脚本不存在：{path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法创建模块 spec：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def set_global_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


def resolve_device(value: str) -> torch.device:
    value = value.strip().lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但 torch.cuda.is_available() 为 False")
    return device


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    temp.replace(path)


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    if not rows:
        temp.write_text("", encoding="utf-8")
        temp.replace(path)
        return

    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(str(key))
                seen.add(key)

    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))
    temp.replace(path)


def atomic_torch_save(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temp)
    temp.replace(path)


def safe_prepare_output_dir(
    output_dir: Path,
    *,
    overwrite: bool,
    resume: Optional[Path],
) -> None:
    output_dir = output_dir.resolve()
    if resume is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        return

    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"输出目录非空：{output_dir}；覆盖请加 --overwrite，"
                "断点续训请使用 --resume"
            )
        # 防止误删根目录或 HOME。
        forbidden = {Path("/").resolve(), Path.home().resolve()}
        if output_dir in forbidden or len(output_dir.parts) < 3:
            raise ValueError(f"拒绝清空危险路径：{output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def setup_logging(output_dir: Path, verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(
        output_dir / "train.log", mode="a", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(stream)
    root.addHandler(file_handler)


def jsonable_args(args: argparse.Namespace) -> Dict[str, object]:
    result: Dict[str, object] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            result[key] = str(value.resolve())
        else:
            result[key] = value
    return result


def count_parameters(model: torch.nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)


def format_seconds(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    hours, remainder = divmod(int(round(seconds)), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"




def make_grad_scaler(enabled: bool):
    """兼容 PyTorch 2.0--2.4 的 GradScaler 构造方式。"""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def current_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def get_rng_state() -> Dict[str, object]:
    payload: Dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["torch_cuda"] = torch.cuda.get_rng_state_all()
    return payload


def restore_rng_state(payload: Mapping[str, object]) -> None:
    try:
        if "python" in payload:
            random.setstate(payload["python"])  # type: ignore[arg-type]
        if "numpy" in payload:
            np.random.set_state(payload["numpy"])  # type: ignore[arg-type]
        if "torch_cpu" in payload:
            torch.set_rng_state(payload["torch_cpu"])  # type: ignore[arg-type]
        if torch.cuda.is_available() and "torch_cuda" in payload:
            torch.cuda.set_rng_state_all(payload["torch_cuda"])  # type: ignore[arg-type]
    except Exception as exc:  # 防御：旧 checkpoint 的 RNG 格式可能不同。
        logging.warning("无法完整恢复 RNG 状态：%s", exc)


# =============================================================================
# 3. 面积权重、损失与指标
# =============================================================================


def make_coslat_weights(lat: np.ndarray, device: torch.device) -> torch.Tensor:
    lat = np.asarray(lat, dtype=np.float64)
    if lat.ndim != 1 or lat.size == 0:
        raise ValueError("lat 必须是一维非空数组")
    weights = np.cos(np.deg2rad(lat))
    weights = np.clip(weights, 0.0, None)
    if not np.all(np.isfinite(weights)) or float(weights.sum()) <= 0:
        raise ValueError("无法构建有效 cos(latitude) 权重")
    return torch.as_tensor(
        weights,
        dtype=torch.float32,
        device=device,
    ).view(1, 1, 1, lat.size, 1)


def weighted_pointwise_mean(
    values: torch.Tensor,
    lat_weights: torch.Tensor,
) -> torch.Tensor:
    if values.ndim != 5:
        raise ValueError(f"values 应为 [B,C,L,H,W]，实际 {tuple(values.shape)}")
    if lat_weights.shape != (1, 1, 1, values.shape[3], 1):
        raise ValueError(
            f"lat_weights 形状={tuple(lat_weights.shape)}，"
            f"与 values={tuple(values.shape)} 不匹配"
        )
    numerator = (values * lat_weights).sum()
    denominator = (
        lat_weights.sum()
        * values.shape[0]
        * values.shape[1]
        * values.shape[2]
        * values.shape[4]
    )
    return numerator / denominator.clamp_min(1.0e-12)


def compute_training_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    lat_weights: torch.Tensor,
    *,
    loss_name: str,
    huber_beta: float,
) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction/target 形状不一致：{prediction.shape} vs {target.shape}"
        )
    if loss_name == "huber":
        pointwise = F.huber_loss(
            prediction,
            target,
            reduction="none",
            delta=huber_beta,
        )
    elif loss_name == "mse":
        pointwise = (prediction - target).square()
    else:
        raise ValueError(f"未知 loss={loss_name}")
    return weighted_pointwise_mean(pointwise, lat_weights)


@dataclass
class MetricResult:
    normalized_bias: float
    normalized_mae: float
    normalized_rmse: float
    normalized_mse: float


class AreaWeightedMetricAccumulator:
    """在 GPU 上累计面积加权指标，并在 epoch 末只同步一次。

    旧实现每个 batch 都执行三次 GPU->CPU 拷贝以及多次 Python 标量同步；
    这些操作不会改变训练，却会强制 CUDA 流等待。当前实现保留同一指标定义，
    仅改变累计位置和同步时机。
    """

    def __init__(self, n_channels: int) -> None:
        self.n_channels = int(n_channels)
        self.channel_sum_w = np.zeros(self.n_channels, dtype=np.float64)
        self.channel_sum_error = np.zeros(self.n_channels, dtype=np.float64)
        self.channel_sum_abs_error = np.zeros(self.n_channels, dtype=np.float64)
        self.channel_sum_sq_error = np.zeros(self.n_channels, dtype=np.float64)
        self._device_error: Optional[torch.Tensor] = None
        self._device_abs: Optional[torch.Tensor] = None
        self._device_sq: Optional[torch.Tensor] = None
        self._lat_weight_sum: Optional[float] = None
        self._materialized = True

    def update(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        lat_weights: torch.Tensor,
    ) -> None:
        if prediction.shape != target.shape or prediction.ndim != 5:
            raise ValueError("指标输入必须为同形状 [B,C,L,H,W]")
        if prediction.shape[1] != self.n_channels:
            raise ValueError(
                f"指标通道数={prediction.shape[1]}，预期={self.n_channels}"
            )

        error = prediction.detach() - target.detach()
        weights = lat_weights.to(device=error.device, dtype=error.dtype)
        reduce_dims = (0, 2, 3, 4)
        channel_error = (error * weights).sum(dim=reduce_dims, dtype=torch.float32)
        channel_abs = (error.abs() * weights).sum(
            dim=reduce_dims, dtype=torch.float32
        )
        channel_sq = (error.square() * weights).sum(
            dim=reduce_dims, dtype=torch.float32
        )

        if self._device_error is None:
            self._device_error = torch.zeros_like(channel_error)
            self._device_abs = torch.zeros_like(channel_abs)
            self._device_sq = torch.zeros_like(channel_sq)
        assert self._device_abs is not None and self._device_sq is not None
        self._device_error.add_(channel_error)
        self._device_abs.add_(channel_abs)
        self._device_sq.add_(channel_sq)

        if self._lat_weight_sum is None:
            # 仅第一次 update 同步这个很小的常量。
            self._lat_weight_sum = float(weights.sum().detach().cpu().item())
        per_channel_w = (
            self._lat_weight_sum
            * error.shape[0]
            * error.shape[2]
            * error.shape[4]
        )
        if per_channel_w <= 0:
            raise ValueError("指标面积权重和必须为正")
        self.channel_sum_w += per_channel_w
        self._materialized = False

    def _materialize(self) -> None:
        if self._materialized or self._device_error is None:
            return
        assert self._device_abs is not None and self._device_sq is not None
        stacked = torch.stack(
            (self._device_error, self._device_abs, self._device_sq), dim=0
        ).detach().cpu().numpy().astype(np.float64, copy=False)
        self.channel_sum_error += stacked[0]
        self.channel_sum_abs_error += stacked[1]
        self.channel_sum_sq_error += stacked[2]
        self._device_error.zero_()
        self._device_abs.zero_()
        self._device_sq.zero_()
        self._materialized = True

    @staticmethod
    def _result(
        sum_w: float,
        sum_error: float,
        sum_abs_error: float,
        sum_sq_error: float,
    ) -> MetricResult:
        if sum_w <= 0:
            return MetricResult(*(float("nan"),) * 4)
        mse = sum_sq_error / sum_w
        return MetricResult(
            normalized_bias=sum_error / sum_w,
            normalized_mae=sum_abs_error / sum_w,
            normalized_rmse=math.sqrt(max(mse, 0.0)),
            normalized_mse=mse,
        )

    def overall(self) -> MetricResult:
        self._materialize()
        return self._result(
            float(self.channel_sum_w.sum()),
            float(self.channel_sum_error.sum()),
            float(self.channel_sum_abs_error.sum()),
            float(self.channel_sum_sq_error.sum()),
        )

    def by_channel(
        self,
        names: Sequence[str],
        units: Sequence[str],
    ) -> List[Dict[str, object]]:
        self._materialize()
        if len(names) != self.n_channels or len(units) != self.n_channels:
            raise ValueError("变量名/单位长度与指标通道数不一致")
        rows: List[Dict[str, object]] = []
        for index, (name, unit) in enumerate(zip(names, units)):
            result = self._result(
                float(self.channel_sum_w[index]),
                float(self.channel_sum_error[index]),
                float(self.channel_sum_abs_error[index]),
                float(self.channel_sum_sq_error[index]),
            )
            rows.append(
                {
                    "variable_index": index,
                    "variable": name,
                    "units": unit,
                    **asdict(result),
                }
            )
        return rows


# =============================================================================
# 4. 学习率控制
# =============================================================================


class LearningRateController:
    """支持 warmup+cosine、plateau 和固定学习率。"""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        mode: str,
        base_lr: float,
        min_lr: float,
        epochs: int,
        warmup_epochs: int,
        plateau_factor: float,
        plateau_patience: int,
    ) -> None:
        self.optimizer = optimizer
        self.mode = mode
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.epochs = int(epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.plateau: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau]
        if mode == "plateau":
            self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=plateau_factor,
                patience=plateau_patience,
                min_lr=min_lr,
            )
        else:
            self.plateau = None

    def _set_lr(self, value: float) -> None:
        value = max(float(value), self.min_lr)
        for group in self.optimizer.param_groups:
            group["lr"] = value

    def before_epoch(self, epoch: int) -> None:
        """epoch 使用从 1 开始的编号。"""
        if self.warmup_epochs > 0 and epoch <= self.warmup_epochs:
            ratio = epoch / float(self.warmup_epochs)
            self._set_lr(self.base_lr * ratio)
            return

        if self.mode == "cosine":
            effective_total = max(self.epochs - self.warmup_epochs, 1)
            progress = (epoch - self.warmup_epochs - 1) / float(effective_total)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr = self.min_lr + (self.base_lr - self.min_lr) * cosine
            self._set_lr(lr)
        elif self.mode == "none":
            self._set_lr(self.base_lr)
        elif self.mode == "plateau":
            # warmup 后由 ReduceLROnPlateau 保持/调整当前学习率。
            if epoch == self.warmup_epochs + 1:
                self._set_lr(self.base_lr)
        else:
            raise ValueError(f"未知 scheduler={self.mode}")

    def after_validation(self, metric: float, epoch: int) -> None:
        if (
            self.mode == "plateau"
            and self.plateau is not None
            and epoch > self.warmup_epochs
        ):
            self.plateau.step(metric)

    def state_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "epochs": self.epochs,
            "warmup_epochs": self.warmup_epochs,
            "plateau": self.plateau.state_dict() if self.plateau is not None else None,
        }

    def load_state_dict(self, payload: Mapping[str, object]) -> None:
        plateau_state = payload.get("plateau")
        if self.plateau is not None and isinstance(plateau_state, Mapping):
            self.plateau.load_state_dict(dict(plateau_state))


# =============================================================================
# 5. Dataset 与模型构建
# =============================================================================


def build_datasets_and_loaders(
    args: argparse.Namespace,
    dataset_module: Any,
    device: torch.device,
):
    common: Dict[str, object] = {
        "normalization_npz": args.normalization_npz,
        "data_dir": args.data_dir,
        "input_mode": "m1",
        "target_kind": "delta",
        "dtype": torch.float32,
        "sample_stride": args.sample_stride,
        "max_open_files": args.max_open_files,
        "missing_policy": args.missing_policy,
        "input_clip": args.input_clip,
        "target_clip": args.target_clip,
        "return_metadata": False,
        "return_raw_state": False,
        "return_raw_target": False,
        "validate_files": not args.no_validate_files,
        "validate_schema": not args.no_validate_schema,
    }

    train_dataset = dataset_module.GEOSChemHourlyDataset(
        index_csv=args.train_index_csv,
        split="train",
        max_samples=args.max_train_samples,
        **common,
    )
    val_dataset = dataset_module.GEOSChemHourlyDataset(
        index_csv=args.val_index_csv,
        split="val",
        max_samples=args.max_val_samples,
        **common,
    )

    train_state = train_dataset.normalization["state"]
    val_state = val_dataset.normalization["state"]
    train_delta = train_dataset.normalization["delta_state"]
    val_delta = val_dataset.normalization["delta_state"]

    if train_state.names != val_state.names or train_delta.names != val_delta.names:
        raise ValueError("train/val 的变量顺序不一致")
    if train_dataset.grid.shape != val_dataset.grid.shape:
        raise ValueError(
            f"train/val 网格不一致：{train_dataset.grid.shape} vs {val_dataset.grid.shape}"
        )
    for coord in ("lev", "lat", "lon"):
        a = np.asarray(getattr(train_dataset.grid, coord))
        b = np.asarray(getattr(val_dataset.grid, coord))
        if a.shape != b.shape or not np.allclose(a, b, rtol=0.0, atol=1.0e-10):
            raise ValueError(f"train/val 的 {coord} 坐标不一致")

    pin_memory = args.pin_memory
    if pin_memory is None:
        pin_memory = device.type == "cuda"

    train_loader = dataset_module.make_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
        drop_last=args.drop_last,
        prefetch_factor=args.prefetch_factor,
        seed=args.seed,
    )
    val_loader = dataset_module.make_dataloader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.val_num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.val_num_workers > 0,
        drop_last=False,
        prefetch_factor=args.prefetch_factor,
        seed=args.seed + 1,
    )
    return train_dataset, val_dataset, train_loader, val_loader


def build_model(
    args: argparse.Namespace,
    model_module: Any,
    train_dataset: Any,
) -> torch.nn.Module:
    state_group = train_dataset.normalization["state"]
    delta_group = train_dataset.normalization["delta_state"]

    if args.model_config_json is not None:
        config = model_module.load_model_config(args.model_config_json.resolve())
        if config.input_mode != "m1":
            raise ValueError(
                f"07 只训练 M1，但配置 input_mode={config.input_mode}"
            )
        expected = (
            state_group.n_channels,
            delta_group.n_channels,
            train_dataset.grid.shape[0],
        )
        actual = (
            config.state_channels,
            config.output_channels,
            config.n_levels,
        )
        if actual != expected:
            raise ValueError(f"模型配置维度={actual}，Dataset 维度={expected}")
    else:
        config = model_module.ResCNNConfig(
            input_mode="m1",
            state_channels=state_group.n_channels,
            output_channels=delta_group.n_channels,
            n_levels=train_dataset.grid.shape[0],
            hidden_channels=args.hidden_channels,
            num_blocks=args.num_blocks,
            horizontal_kernel_size=args.horizontal_kernel_size,
            vertical_kernel_size=args.vertical_kernel_size,
            horizontal_dilations=args.horizontal_dilations,
            vertical_dilations=args.vertical_dilations,
            mlp_ratio=args.mlp_ratio,
            dropout=args.dropout,
            drop_path=args.drop_path,
            residual_scale_init=args.residual_scale_init,
            norm_eps=args.norm_eps,
            use_level_embedding=not args.no_level_embedding,
            use_coordinate_conditioning=not args.no_coordinate_conditioning,
            coordinate_hidden_channels=args.coordinate_hidden_channels,
            output_init=args.output_init,
            output_init_scale=args.output_init_scale,
            gradient_checkpointing=args.gradient_checkpointing,
            validate_inputs=not args.no_validate_inputs,
        )
    return model_module.GEOSChemResCNN(config)


# =============================================================================
# 6. 训练与验证
# =============================================================================


def move_m1_batch(
    batch: Mapping[str, object],
    device: torch.device,
    *,
    non_blocking: bool,
) -> Dict[str, torch.Tensor]:
    result: Dict[str, torch.Tensor] = {}
    for key in ("state", "target_delta"):
        value = batch.get(key)
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"batch[{key!r}] 必须是 Tensor")
        result[key] = value.to(
            device=device,
            dtype=torch.float32,
            non_blocking=non_blocking,
        )
    return result


def amp_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    # torch.autocast(enabled=False) 在不同版本签名略有差异；nullcontext 最稳妥。
    from contextlib import nullcontext

    return nullcontext()


def train_one_epoch(
    *,
    model: torch.nn.Module,
    loader: Iterable[Mapping[str, object]],
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    lat_weights: torch.Tensor,
    loss_name: str,
    huber_beta: float,
    amp_enabled: bool,
    accumulation_steps: int,
    grad_clip: float,
    log_interval: int,
    train_metrics_every: int,
    finite_check_interval: int,
    max_steps: Optional[int],
    non_blocking: bool,
    global_step: int,
) -> Tuple[Dict[str, float], int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    metrics = AreaWeightedMetricAccumulator(n_channels=model.config.output_channels)

    total_loss_weighted_device = torch.zeros((), device=device, dtype=torch.float32)
    total_samples = 0
    epoch_start = time.perf_counter()
    last_log = epoch_start
    optimizer_steps = 0
    processed_steps = 0

    # DataLoader 通常实现 __len__；Iterable 类型保留兼容。
    try:
        loader_length = len(loader)  # type: ignore[arg-type]
    except TypeError:
        loader_length = None
    target_steps = loader_length
    if max_steps is not None:
        target_steps = min(target_steps, max_steps) if target_steps is not None else max_steps

    for step_index, raw_batch in enumerate(loader, start=1):
        if max_steps is not None and step_index > max_steps:
            break
        batch = move_m1_batch(raw_batch, device, non_blocking=non_blocking)
        state = batch["state"]
        target = batch["target_delta"]

        with amp_context(device, amp_enabled):
            prediction = model(state)
            loss = compute_training_loss(
                prediction,
                target,
                lat_weights,
                loss_name=loss_name,
                huber_beta=huber_beta,
            )

        check_finite = (
            step_index == 1
            or (finite_check_interval > 0 and step_index % finite_check_interval == 0)
            or (target_steps is not None and step_index == target_steps)
        )
        if check_finite and not bool(torch.isfinite(loss).detach().cpu().item()):
            raise FloatingPointError(
                f"训练 loss 非有限：step={step_index}, loss={loss.detach().cpu().item()}"
            )

        if target_steps is not None:
            group_start = ((step_index - 1) // accumulation_steps) * accumulation_steps + 1
            group_end = min(group_start + accumulation_steps - 1, target_steps)
            accumulation_divisor = group_end - group_start + 1
        else:
            accumulation_divisor = accumulation_steps
        scaled_loss = loss / accumulation_divisor
        scaler.scale(scaled_loss).backward()

        should_step = step_index % accumulation_steps == 0
        if target_steps is not None and step_index == target_steps:
            should_step = True

        grad_norm_value = float("nan")
        grad_norm_tensor: Optional[torch.Tensor] = None
        if should_step:
            scaler.unscale_(optimizer)
            if grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=grad_clip
                )
                grad_norm_tensor = grad_norm.detach()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            global_step += 1

        batch_size = int(state.shape[0])
        total_loss_weighted_device.add_(loss.detach().float() * batch_size)
        total_samples += batch_size
        processed_steps += 1
        if train_metrics_every > 0 and (
            step_index == 1 or step_index % train_metrics_every == 0
        ):
            metrics.update(prediction.float(), target, lat_weights)

        if log_interval > 0 and (
            step_index == 1 or step_index % log_interval == 0
        ):
            if grad_norm_tensor is not None:
                grad_norm_value = float(grad_norm_tensor.cpu().item())
                if not math.isfinite(grad_norm_value):
                    raise FloatingPointError("梯度范数为 NaN/Inf")
            now = time.perf_counter()
            elapsed = now - epoch_start
            recent = now - last_log
            samples_per_second = total_samples / max(elapsed, 1.0e-12)
            logging.info(
                "train step %s/%s | loss=%.6g | lr=%.3e | "
                "grad_norm=%s | samples/s=%.3f | recent=%s",
                step_index,
                target_steps if target_steps is not None else "?",
                float(loss.detach().cpu().item()),
                current_learning_rate(optimizer),
                f"{grad_norm_value:.5g}" if math.isfinite(grad_norm_value) else "-",
                samples_per_second,
                format_seconds(recent),
            )
            last_log = now

    if processed_steps == 0 or total_samples == 0:
        raise RuntimeError("训练 DataLoader 没有产生任何 batch")

    result = metrics.overall() if train_metrics_every > 0 else MetricResult(
        *(float("nan"),) * 4
    )
    total_loss_weighted = float(total_loss_weighted_device.detach().cpu().item())
    elapsed = time.perf_counter() - epoch_start
    return (
        {
            "loss": total_loss_weighted / total_samples,
            **asdict(result),
            "samples": float(total_samples),
            "batches": float(processed_steps),
            "optimizer_steps": float(optimizer_steps),
            "seconds": elapsed,
            "samples_per_second": total_samples / max(elapsed, 1.0e-12),
        },
        global_step,
    )


@torch.inference_mode()
def evaluate(
    *,
    model: torch.nn.Module,
    loader: Iterable[Mapping[str, object]],
    device: torch.device,
    lat_weights: torch.Tensor,
    persistence_prediction: torch.Tensor,
    loss_name: str,
    huber_beta: float,
    amp_enabled: bool,
    max_steps: Optional[int],
    non_blocking: bool,
    variable_names: Sequence[str],
    variable_units: Sequence[str],
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    model.eval()
    model_metrics = AreaWeightedMetricAccumulator(n_channels=model.config.output_channels)
    persistence_metrics = AreaWeightedMetricAccumulator(n_channels=model.config.output_channels)

    total_loss_weighted_device = torch.zeros((), device=device, dtype=torch.float32)
    total_samples = 0
    processed_steps = 0
    start = time.perf_counter()

    for step_index, raw_batch in enumerate(loader, start=1):
        if max_steps is not None and step_index > max_steps:
            break
        batch = move_m1_batch(raw_batch, device, non_blocking=non_blocking)
        state = batch["state"]
        target = batch["target_delta"]

        with amp_context(device, amp_enabled):
            prediction = model(state)
            loss = compute_training_loss(
                prediction,
                target,
                lat_weights,
                loss_name=loss_name,
                huber_beta=huber_beta,
            )

        if not torch.isfinite(loss):
            raise FloatingPointError("验证 loss 非有限")

        batch_size = int(state.shape[0])
        total_loss_weighted_device.add_(loss.float() * batch_size)
        total_samples += batch_size
        processed_steps += 1

        prediction_f32 = prediction.float()
        model_metrics.update(prediction_f32, target, lat_weights)
        baseline = persistence_prediction.expand(
            target.shape[0], -1, -1, target.shape[3], target.shape[4]
        )
        persistence_metrics.update(baseline, target, lat_weights)

    if processed_steps == 0 or total_samples == 0:
        raise RuntimeError("验证 DataLoader 没有产生任何 batch")

    model_result = model_metrics.overall()
    persistence_result = persistence_metrics.overall()
    rmse_skill = 1.0 - (
        model_result.normalized_rmse
        / max(persistence_result.normalized_rmse, 1.0e-12)
    )
    mse_skill = 1.0 - (
        model_result.normalized_mse
        / max(persistence_result.normalized_mse, 1.0e-12)
    )

    elapsed = time.perf_counter() - start
    total_loss_weighted = float(total_loss_weighted_device.cpu().item())
    summary = {
        "loss": total_loss_weighted / total_samples,
        **asdict(model_result),
        "persistence_normalized_bias": persistence_result.normalized_bias,
        "persistence_normalized_mae": persistence_result.normalized_mae,
        "persistence_normalized_rmse": persistence_result.normalized_rmse,
        "persistence_normalized_mse": persistence_result.normalized_mse,
        "rmse_skill_vs_persistence": rmse_skill,
        "mse_skill_vs_persistence": mse_skill,
        "samples": float(total_samples),
        "batches": float(processed_steps),
        "seconds": elapsed,
        "samples_per_second": total_samples / max(elapsed, 1.0e-12),
    }

    model_rows = model_metrics.by_channel(variable_names, variable_units)
    baseline_rows = persistence_metrics.by_channel(variable_names, variable_units)
    rows: List[Dict[str, object]] = []
    for model_row, baseline_row in zip(model_rows, baseline_rows):
        model_rmse = float(model_row["normalized_rmse"])
        baseline_rmse = float(baseline_row["normalized_rmse"])
        model_mse = float(model_row["normalized_mse"])
        baseline_mse = float(baseline_row["normalized_mse"])
        rows.append(
            {
                "variable_index": model_row["variable_index"],
                "variable": model_row["variable"],
                "units": model_row["units"],
                "model_normalized_bias": model_row["normalized_bias"],
                "model_normalized_mae": model_row["normalized_mae"],
                "model_normalized_rmse": model_rmse,
                "model_normalized_mse": model_mse,
                "persistence_normalized_bias": baseline_row["normalized_bias"],
                "persistence_normalized_mae": baseline_row["normalized_mae"],
                "persistence_normalized_rmse": baseline_rmse,
                "persistence_normalized_mse": baseline_mse,
                "rmse_skill_vs_persistence": 1.0 - model_rmse / max(baseline_rmse, 1.0e-12),
                "mse_skill_vs_persistence": 1.0 - model_mse / max(baseline_mse, 1.0e-12),
            }
        )
    return summary, rows


# =============================================================================
# 7. Checkpoint
# =============================================================================


def build_checkpoint(
    *,
    epoch: int,
    global_step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    lr_controller: LearningRateController,
    best_val_rmse: float,
    best_epoch: int,
    no_improve_epochs: int,
    history: Sequence[Mapping[str, object]],
    args: argparse.Namespace,
) -> Dict[str, object]:
    return {
        "format_version": "07_train_m1_v1",
        "saved_at_utc": utc_now_iso(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "lr_controller_state_dict": lr_controller.state_dict(),
        "best_val_rmse": float(best_val_rmse),
        "best_epoch": int(best_epoch),
        "no_improve_epochs": int(no_improve_epochs),
        "history": [dict(row) for row in history],
        "args": jsonable_args(args),
        "rng_state": get_rng_state(),
    }


def load_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    lr_controller: LearningRateController,
    device: torch.device,
) -> Dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在：{path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # PyTorch 2.3 等较旧版本没有 weights_only 参数。
        checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, MutableMapping):
        raise ValueError("checkpoint 顶层必须是 Mapping")

    saved_config = checkpoint.get("model_config")
    if isinstance(saved_config, Mapping):
        current = model.config.to_dict()
        if dict(saved_config) != current:
            raise ValueError(
                "checkpoint 模型配置与当前配置不一致；"
                "请使用保存时的结构参数或 --model-config-json"
            )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler_state = checkpoint.get("scaler_state_dict")
    if isinstance(scaler_state, Mapping):
        scaler.load_state_dict(dict(scaler_state))
    lr_state = checkpoint.get("lr_controller_state_dict")
    if isinstance(lr_state, Mapping):
        lr_controller.load_state_dict(lr_state)
    rng_state = checkpoint.get("rng_state")
    if isinstance(rng_state, Mapping):
        restore_rng_state(rng_state)
    return dict(checkpoint)


# =============================================================================
# 8. CLI
# =============================================================================


def parse_int_tuple(value: str) -> Tuple[int, ...]:
    try:
        result = tuple(int(x.strip()) for x in value.split(",") if x.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("应为逗号分隔整数") from exc
    if not result or any(x <= 0 for x in result):
        raise argparse.ArgumentTypeError("必须包含正整数")
    return result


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


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("必须为有限正数")
    return number


def optional_positive_float(value: str) -> Optional[float]:
    if value.lower() in {"none", "null"}:
        return None
    return positive_float(value)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="训练 GEOS-Chem M1 ResCNN：state(t) -> delta_state(t)。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 文件
    script_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--dataset-script",
        type=Path,
        default=script_dir / "05_geoschem_dataset.py",
    )
    parser.add_argument(
        "--model-script",
        type=Path,
        default=script_dir / "06_model_rescnn.py",
    )
    parser.add_argument("--train-index-csv", type=Path, required=True)
    parser.add_argument("--val-index-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--normalization-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-config-json", type=Path, default=None)

    # Dataset/DataLoader
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--val-batch-size", type=positive_int, default=1)
    parser.add_argument("--num-workers", type=nonnegative_int, default=6)
    parser.add_argument("--val-num-workers", type=nonnegative_int, default=4)
    parser.add_argument("--prefetch-factor", type=positive_int, default=4)
    parser.add_argument("--max-open-files", type=positive_int, default=8)
    parser.add_argument("--sample-stride", type=positive_int, default=1)
    parser.add_argument("--max-train-samples", type=positive_int, default=None)
    parser.add_argument("--max-val-samples", type=positive_int, default=None)
    parser.add_argument("--max-train-steps", type=positive_int, default=None)
    parser.add_argument("--max-val-steps", type=positive_int, default=None)
    parser.add_argument("--missing-policy", choices=("error", "zero"), default="error")
    parser.add_argument("--input-clip", type=optional_positive_float, default=None)
    parser.add_argument("--target-clip", type=optional_positive_float, default=None)
    parser.add_argument("--drop-last", action="store_true")
    pin_group = parser.add_mutually_exclusive_group()
    pin_group.add_argument("--pin-memory", dest="pin_memory", action="store_true")
    pin_group.add_argument("--no-pin-memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=None)
    parser.add_argument("--no-validate-files", action="store_true")
    parser.add_argument("--no-validate-schema", action="store_true")

    # 模型；input_mode 固定为 M1
    parser.add_argument("--hidden-channels", type=positive_int, default=32)
    parser.add_argument("--num-blocks", type=positive_int, default=6)
    parser.add_argument("--horizontal-kernel-size", type=positive_int, default=5)
    parser.add_argument("--vertical-kernel-size", type=positive_int, default=3)
    parser.add_argument(
        "--horizontal-dilations",
        type=parse_int_tuple,
        default=(1, 2, 4, 8, 4, 2),
    )
    parser.add_argument(
        "--vertical-dilations",
        type=parse_int_tuple,
        default=(1, 1, 2, 4, 2, 1),
    )
    parser.add_argument("--mlp-ratio", type=positive_float, default=2.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--drop-path", type=float, default=0.0)
    parser.add_argument("--residual-scale-init", type=positive_float, default=0.1)
    parser.add_argument("--norm-eps", type=positive_float, default=1.0e-6)
    parser.add_argument("--no-level-embedding", action="store_true")
    parser.add_argument("--no-coordinate-conditioning", action="store_true")
    parser.add_argument("--coordinate-hidden-channels", type=positive_int, default=16)
    parser.add_argument(
        "--output-init",
        choices=("small", "zero", "default"),
        default="small",
    )
    parser.add_argument("--output-init-scale", type=float, default=1.0e-3)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--no-validate-inputs", action="store_true")

    # 优化
    parser.add_argument("--epochs", type=positive_int, default=50)
    parser.add_argument("--learning-rate", type=positive_float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--loss", choices=sorted(VALID_LOSSES), default="huber")
    parser.add_argument("--huber-beta", type=positive_float, default=1.0)
    parser.add_argument("--accumulation-steps", type=positive_int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--scheduler", choices=sorted(VALID_SCHEDULERS), default="cosine"
    )
    parser.add_argument("--warmup-epochs", type=nonnegative_int, default=2)
    parser.add_argument("--min-learning-rate", type=positive_float, default=1.0e-6)
    parser.add_argument("--plateau-factor", type=float, default=0.5)
    parser.add_argument("--plateau-patience", type=nonnegative_int, default=2)
    parser.add_argument("--early-stopping-patience", type=nonnegative_int, default=10)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1.0e-4)

    # 运行
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--cudnn-benchmark", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--detect-anomaly", action="store_true")
    parser.add_argument("--log-interval", type=nonnegative_int, default=50)
    parser.add_argument(
        "--train-metrics-every",
        type=nonnegative_int,
        default=0,
        help="训练期完整 RMSE/MAE 的采样间隔；0=关闭，仅验证集计算精确指标",
    )
    parser.add_argument(
        "--finite-check-interval",
        type=nonnegative_int,
        default=50,
        help="训练 loss 有限性同步检查间隔；0=仅首尾检查",
    )
    parser.add_argument("--save-every", type=nonnegative_int, default=5)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


# =============================================================================
# 9. 主程序
# =============================================================================


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    # 基础参数检查
    if args.horizontal_kernel_size % 2 == 0:
        raise ValueError("horizontal-kernel-size 必须为奇数")
    if args.vertical_kernel_size % 2 == 0:
        raise ValueError("vertical-kernel-size 必须为奇数")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("dropout 必须在 [0,1) 内")
    if not 0.0 <= args.drop_path < 1.0:
        raise ValueError("drop-path 必须在 [0,1) 内")
    if args.weight_decay < 0:
        raise ValueError("weight-decay 不能为负")
    if args.grad_clip < 0:
        raise ValueError("grad-clip 不能为负")
    if not 0.0 < args.plateau_factor < 1.0:
        raise ValueError("plateau-factor 必须在 (0,1) 内")
    if args.early_stopping_min_delta < 0:
        raise ValueError("early-stopping-min-delta 不能为负")
    if args.warmup_epochs >= args.epochs:
        logging.warning("warmup_epochs >= epochs；整个训练将处于 warmup")

    output_dir = args.output_dir.resolve()
    safe_prepare_output_dir(
        output_dir,
        overwrite=args.overwrite,
        resume=args.resume,
    )
    setup_logging(output_dir, args.verbose)

    start_wall = time.perf_counter()
    started_at = utc_now_iso()
    logging.info("开始训练 GEOS-Chem M1 ResCNN")

    device = resolve_device(args.device)
    if args.amp and device.type != "cuda":
        logging.warning("--amp 仅在 CUDA 上生效；当前 device=%s", device)
    amp_enabled = bool(args.amp and device.type == "cuda")

    set_global_seed(args.seed, args.deterministic)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
        if not args.deterministic:
            torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    if args.detect_anomaly:
        torch.autograd.set_detect_anomaly(True)

    dataset_module = import_python_module(
        args.dataset_script, "geoschem_dataset_05_train_m1"
    )
    model_module = import_python_module(
        args.model_script, "geoschem_model_06_train_m1"
    )

    train_dataset = val_dataset = None
    try:
        (
            train_dataset,
            val_dataset,
            train_loader,
            val_loader,
        ) = build_datasets_and_loaders(args, dataset_module, device)

        model = build_model(args, model_module, train_dataset).to(device=device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        scaler = make_grad_scaler(amp_enabled)
        lr_controller = LearningRateController(
            optimizer,
            mode=args.scheduler,
            base_lr=args.learning_rate,
            min_lr=args.min_learning_rate,
            epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            plateau_factor=args.plateau_factor,
            plateau_patience=args.plateau_patience,
        )

        lat_weights = make_coslat_weights(train_dataset.grid.lat, device)
        delta_group = train_dataset.normalization["delta_state"]
        persistence_norm_np = -delta_group.mean / delta_group.safe_std
        persistence_prediction = torch.as_tensor(
            persistence_norm_np,
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)

        model_config_path = output_dir / "model_config.json"
        model_module.save_model_config(model_config_path, model.config)

        environment = {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version()
            if torch.backends.cudnn.is_available()
            else None,
            "gpu": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
            "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
        }

        run_config = {
            "format_version": "07_train_m1_v1",
            "created_at_utc": started_at,
            "task": "M1: normalized state(t) -> normalized delta_state(t)",
            "args": jsonable_args(args),
            "model": model.summary(),
            "environment": environment,
            "dataset": {
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
                "grid_shape": list(train_dataset.grid.shape),
                "state_variables": list(
                    train_dataset.normalization["state"].names
                ),
                "target_variables": list(delta_group.names),
                "normalization_npz": str(args.normalization_npz.resolve()),
                "area_weighting": "coslat",
            },
        }
        atomic_write_json(output_dir / "config.json", run_config)

        logging.info("device               : %s", device)
        if device.type == "cuda":
            logging.info("GPU                  : %s", environment["gpu"])
            logging.info("CUDA/cuDNN           : %s / %s", environment["cuda_runtime"], environment["cudnn_version"])
        logging.info("训练样本             : %d", len(train_dataset))
        logging.info("验证样本             : %d", len(val_dataset))
        logging.info("网格 [lev,lat,lon]   : %s", train_dataset.grid.shape)
        logging.info("模型参数             : %s", f"{count_parameters(model):,}")
        logging.info("loss                 : %s", args.loss)
        logging.info("AMP                  : %s", amp_enabled)
        logging.info("梯度累积             : %d", args.accumulation_steps)
        logging.info("输出目录             : %s", output_dir)

        start_epoch = 1
        global_step = 0
        best_val_rmse = float("inf")
        best_epoch = 0
        no_improve_epochs = 0
        history: List[Dict[str, object]] = []

        if args.resume is not None:
            checkpoint = load_checkpoint(
                args.resume.resolve(),
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                lr_controller=lr_controller,
                device=device,
            )
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            global_step = int(checkpoint.get("global_step", 0))
            best_val_rmse = float(checkpoint.get("best_val_rmse", float("inf")))
            best_epoch = int(checkpoint.get("best_epoch", 0))
            no_improve_epochs = int(checkpoint.get("no_improve_epochs", 0))
            saved_history = checkpoint.get("history", [])
            if isinstance(saved_history, list):
                history = [dict(x) for x in saved_history if isinstance(x, Mapping)]
            logging.info(
                "从 checkpoint 恢复：%s；下一 epoch=%d，best RMSE=%.6g",
                args.resume,
                start_epoch,
                best_val_rmse,
            )

        checkpoint_dir = output_dir / "checkpoints"
        validation_dir = output_dir / "validation"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        validation_dir.mkdir(parents=True, exist_ok=True)

        stopped_early = False
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_wall = time.perf_counter()
            lr_controller.before_epoch(epoch)
            logging.info("========== Epoch %d/%d | lr=%.3e ==========", epoch, args.epochs, current_learning_rate(optimizer))

            train_result, global_step = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                lat_weights=lat_weights,
                loss_name=args.loss,
                huber_beta=args.huber_beta,
                amp_enabled=amp_enabled,
                accumulation_steps=args.accumulation_steps,
                grad_clip=args.grad_clip,
                log_interval=args.log_interval,
                train_metrics_every=args.train_metrics_every,
                finite_check_interval=args.finite_check_interval,
                max_steps=args.max_train_steps,
                non_blocking=bool(args.pin_memory is not False and device.type == "cuda"),
                global_step=global_step,
            )

            val_result, val_rows = evaluate(
                model=model,
                loader=val_loader,
                device=device,
                lat_weights=lat_weights,
                persistence_prediction=persistence_prediction,
                loss_name=args.loss,
                huber_beta=args.huber_beta,
                amp_enabled=amp_enabled,
                max_steps=args.max_val_steps,
                non_blocking=bool(args.pin_memory is not False and device.type == "cuda"),
                variable_names=delta_group.names,
                variable_units=delta_group.units,
            )

            val_rmse = float(val_result["normalized_rmse"])
            lr_controller.after_validation(val_rmse, epoch)
            improved = val_rmse < (
                best_val_rmse - args.early_stopping_min_delta
            )
            if improved:
                best_val_rmse = val_rmse
                best_epoch = epoch
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

            epoch_seconds = time.perf_counter() - epoch_wall
            row: Dict[str, object] = {
                "epoch": epoch,
                "global_step": global_step,
                "learning_rate": current_learning_rate(optimizer),
                "train_loss": train_result["loss"],
                "train_normalized_bias": train_result["normalized_bias"],
                "train_normalized_mae": train_result["normalized_mae"],
                "train_normalized_rmse": train_result["normalized_rmse"],
                "train_samples_per_second": train_result["samples_per_second"],
                "val_loss": val_result["loss"],
                "val_normalized_bias": val_result["normalized_bias"],
                "val_normalized_mae": val_result["normalized_mae"],
                "val_normalized_rmse": val_rmse,
                "persistence_normalized_mae": val_result["persistence_normalized_mae"],
                "persistence_normalized_rmse": val_result["persistence_normalized_rmse"],
                "rmse_skill_vs_persistence": val_result["rmse_skill_vs_persistence"],
                "mse_skill_vs_persistence": val_result["mse_skill_vs_persistence"],
                "val_samples_per_second": val_result["samples_per_second"],
                "improved": int(improved),
                "best_val_rmse": best_val_rmse,
                "best_epoch": best_epoch,
                "no_improve_epochs": no_improve_epochs,
                "epoch_seconds": epoch_seconds,
            }
            history.append(row)
            atomic_write_csv(output_dir / "history.csv", history)
            atomic_write_csv(
                validation_dir / f"epoch_{epoch:04d}.by_variable.csv",
                val_rows,
            )

            checkpoint_payload = build_checkpoint(
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                lr_controller=lr_controller,
                best_val_rmse=best_val_rmse,
                best_epoch=best_epoch,
                no_improve_epochs=no_improve_epochs,
                history=history,
                args=args,
            )
            atomic_torch_save(checkpoint_dir / "last.pt", checkpoint_payload)
            if improved:
                atomic_torch_save(checkpoint_dir / "best.pt", checkpoint_payload)
                atomic_write_csv(
                    validation_dir / "best.by_variable.csv",
                    val_rows,
                )
            if args.save_every > 0 and epoch % args.save_every == 0:
                atomic_torch_save(
                    checkpoint_dir / f"epoch_{epoch:04d}.pt",
                    checkpoint_payload,
                )

            logging.info(
                "epoch %d | train loss=%.6g RMSE=%.6g | "
                "val loss=%.6g RMSE=%.6g MAE=%.6g | "
                "persistence RMSE=%.6g | RMSE skill=%+.4f | "
                "best=%.6g@%d | time=%s",
                epoch,
                train_result["loss"],
                train_result["normalized_rmse"],
                val_result["loss"],
                val_rmse,
                val_result["normalized_mae"],
                val_result["persistence_normalized_rmse"],
                val_result["rmse_skill_vs_persistence"],
                best_val_rmse,
                best_epoch,
                format_seconds(epoch_seconds),
            )

            if (
                args.early_stopping_patience > 0
                and no_improve_epochs >= args.early_stopping_patience
            ):
                logging.info(
                    "早停：连续 %d 个 epoch 未改善，best epoch=%d",
                    no_improve_epochs,
                    best_epoch,
                )
                stopped_early = True
                break

        finished_at = utc_now_iso()
        total_seconds = time.perf_counter() - start_wall
        summary = {
            "format_version": "07_train_m1_v1",
            "status": "PASS",
            "task": "M1: normalized state(t) -> normalized delta_state(t)",
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
            "runtime_seconds": total_seconds,
            "runtime": format_seconds(total_seconds),
            "epochs_completed": int(history[-1]["epoch"]) if history else 0,
            "stopped_early": stopped_early,
            "best_epoch": best_epoch,
            "best_val_normalized_rmse": best_val_rmse,
            "best_checkpoint": str((checkpoint_dir / "best.pt").resolve()),
            "last_checkpoint": str((checkpoint_dir / "last.pt").resolve()),
            "history_csv": str((output_dir / "history.csv").resolve()),
            "best_validation_by_variable": str(
                (validation_dir / "best.by_variable.csv").resolve()
            ),
            "model_config": model.config.to_dict(),
            "parameters_trainable": count_parameters(model),
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "environment": environment,
        }
        atomic_write_json(output_dir / "summary.json", summary)

        print("\n========== M1 训练完成 ==========")
        print(f"状态                  : PASS")
        print(f"完成 epoch            : {summary['epochs_completed']}")
        print(f"最佳 epoch            : {best_epoch}")
        print(f"最佳 val normalized RMSE: {best_val_rmse}")
        print(f"最佳 checkpoint       : {summary['best_checkpoint']}")
        print(f"history               : {summary['history_csv']}")
        print(f"运行时间              : {summary['runtime']}")
        print("=================================")
        return 0

    except Exception:
        logging.exception("M1 训练失败")
        failure = {
            "format_version": "07_train_m1_v1",
            "status": "FAIL",
            "started_at_utc": started_at,
            "failed_at_utc": utc_now_iso(),
            "args": jsonable_args(args),
        }
        try:
            atomic_write_json(output_dir / "failure.json", failure)
        except Exception:
            pass
        return 1
    finally:
        if train_dataset is not None:
            try:
                train_dataset.close()
            except Exception:
                pass
        if val_dataset is not None:
            try:
                val_dataset.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())

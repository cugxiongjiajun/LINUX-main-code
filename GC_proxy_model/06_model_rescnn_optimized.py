#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_model_rescnn.py

面向 GEOS-Chem 一小时状态增量预测的轻量级三维 ResCNN 基线模型。

任务定义：

    X(t), M(t), E(t) -> ΔX_norm(t)

其中模型统一输出：

    [B, state_channels, lev, lat, lon]

当前默认对应：

    [B, 18, 47, 91, 144]

支持三种输入方案：

    M1: state
    M2: state + met3d + met2d
    M3: state + met3d + met2d + emission3d + emission2d

与 05_geoschem_dataset.py 的接口约定：

    M1:
        prediction = model(state)

    M2:
        prediction = model(state, met3d, met2d)

    M3:
        prediction = model(
            state,
            met3d,
            met2d,
            emission3d,
            emission2d,
        )

核心设计：
1. 不把 47 个垂直层展开为二维卷积通道。
2. 水平卷积在每一层共享参数，输入重排为 [B*L,C,H,W]。
3. 经度使用 circular padding，纬度使用 replicate padding。
4. 垂直混合使用低成本的 depthwise Conv3d，核只沿 lev 方向。
5. 二维气象/排放不在 Dataset 中复制到 47 层，而是在模型中通过 FiLM
   对三维潜变量进行广播调制。
6. 使用 Channel RMSNorm，不依赖大 batch，适合 batch_size=1。
7. 输出层默认使用很小权重初始化，使初始预测接近 ΔX=0 的持续性基线，
   同时保留主干网络从第一步开始获得梯度的能力。
8. 提供 synthetic 和真实 Dataset 两种 smoke test，可检查前向、反向、
   输出形状、有限性、参数量和梯度。

本脚本只定义模型和结构自检，不负责完整训练。正式训练由 07/08 完成。

依赖：
    Python >= 3.9
    torch

真实 Dataset smoke test 额外依赖：
    05_geoschem_dataset.py 及其依赖
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# =============================================================================
# 1. 常量与配置
# =============================================================================

VALID_INPUT_MODES = {"m1", "m2", "m3"}
VALID_OUTPUT_INITS = {"small", "zero", "default"}

DEFAULT_CHANNELS: Mapping[str, int] = {
    "state": 18,
    "met3d": 11,
    "met2d": 8,
    "emission3d": 9,
    "emission2d": 14,
    "output": 18,
}


def _tuple_of_positive_ints(values: Iterable[int], name: str) -> Tuple[int, ...]:
    result = tuple(int(x) for x in values)
    if not result or any(x <= 0 for x in result):
        raise ValueError(f"{name} 必须包含正整数")
    return result


@dataclass(frozen=True)
class ResCNNConfig:
    """ResCNN 的全部可序列化配置。"""

    input_mode: str = "m1"

    state_channels: int = 18
    met3d_channels: int = 11
    met2d_channels: int = 8
    emission3d_channels: int = 9
    emission2d_channels: int = 14
    output_channels: int = 18
    n_levels: int = 47

    hidden_channels: int = 32
    num_blocks: int = 6
    horizontal_kernel_size: int = 5
    vertical_kernel_size: int = 3
    horizontal_dilations: Tuple[int, ...] = field(
        default_factory=lambda: (1, 2, 4, 8, 4, 2)
    )
    vertical_dilations: Tuple[int, ...] = field(
        default_factory=lambda: (1, 1, 2, 4, 2, 1)
    )
    mlp_ratio: float = 2.0

    dropout: float = 0.0
    drop_path: float = 0.0
    residual_scale_init: float = 0.1
    norm_eps: float = 1.0e-6

    use_level_embedding: bool = True
    use_coordinate_conditioning: bool = True
    coordinate_hidden_channels: int = 16

    output_init: str = "small"
    output_init_scale: float = 1.0e-3
    gradient_checkpointing: bool = False
    validate_inputs: bool = True

    def __post_init__(self) -> None:
        mode = self.input_mode.lower()
        object.__setattr__(self, "input_mode", mode)
        if mode not in VALID_INPUT_MODES:
            raise ValueError(f"input_mode 必须为 {sorted(VALID_INPUT_MODES)}")

        integer_fields = (
            "state_channels",
            "met3d_channels",
            "met2d_channels",
            "emission3d_channels",
            "emission2d_channels",
            "output_channels",
            "n_levels",
            "hidden_channels",
            "num_blocks",
            "horizontal_kernel_size",
            "vertical_kernel_size",
            "coordinate_hidden_channels",
        )
        for name in integer_fields:
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} 必须为正整数")

        if self.horizontal_kernel_size % 2 == 0:
            raise ValueError("horizontal_kernel_size 必须为奇数")
        if self.vertical_kernel_size % 2 == 0:
            raise ValueError("vertical_kernel_size 必须为奇数")
        if not math.isfinite(self.mlp_ratio) or self.mlp_ratio < 1.0:
            raise ValueError("mlp_ratio 必须为有限数且 >= 1")
        for name in ("dropout", "drop_path"):
            value = float(getattr(self, name))
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} 必须在 [0,1) 内")
        if not math.isfinite(self.residual_scale_init) or self.residual_scale_init <= 0:
            raise ValueError("residual_scale_init 必须为有限正数")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0:
            raise ValueError("norm_eps 必须为有限正数")

        h_dilations = _tuple_of_positive_ints(
            self.horizontal_dilations, "horizontal_dilations"
        )
        v_dilations = _tuple_of_positive_ints(
            self.vertical_dilations, "vertical_dilations"
        )
        object.__setattr__(self, "horizontal_dilations", h_dilations)
        object.__setattr__(self, "vertical_dilations", v_dilations)

        if self.output_init not in VALID_OUTPUT_INITS:
            raise ValueError(f"output_init 必须为 {sorted(VALID_OUTPUT_INITS)}")
        if not math.isfinite(self.output_init_scale) or self.output_init_scale < 0:
            raise ValueError("output_init_scale 必须为有限非负数")

    def dilation_for_block(self, index: int) -> Tuple[int, int]:
        h = self.horizontal_dilations[index % len(self.horizontal_dilations)]
        v = self.vertical_dilations[index % len(self.vertical_dilations)]
        return int(h), int(v)

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["horizontal_dilations"] = list(self.horizontal_dilations)
        payload["vertical_dilations"] = list(self.vertical_dilations)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ResCNNConfig":
        values = dict(payload)
        if "horizontal_dilations" in values:
            values["horizontal_dilations"] = tuple(
                int(x) for x in values["horizontal_dilations"]  # type: ignore[arg-type]
            )
        if "vertical_dilations" in values:
            values["vertical_dilations"] = tuple(
                int(x) for x in values["vertical_dilations"]  # type: ignore[arg-type]
            )
        return cls(**values)


# =============================================================================
# 2. 通用工具
# =============================================================================


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    parameters = module.parameters()
    if trainable_only:
        parameters = (p for p in parameters if p.requires_grad)
    return int(sum(p.numel() for p in parameters))


def parameter_size_bytes(module: nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in module.parameters()))


def buffer_size_bytes(module: nn.Module) -> int:
    return int(sum(b.numel() * b.element_size() for b in module.buffers()))


def human_bytes(value: int) -> str:
    number = float(value)
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    for unit in units:
        if number < 1024.0 or unit == units[-1]:
            return f"{number:.2f} {unit}"
        number /= 1024.0
    return f"{number:.2f} TiB"


def tensor_summary(tensor: torch.Tensor) -> Dict[str, object]:
    detached = tensor.detach()
    finite = torch.isfinite(detached)
    valid_count = int(finite.sum().item())
    result: Dict[str, object] = {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "total": int(detached.numel()),
        "finite": valid_count,
    }
    if valid_count:
        values = detached[finite].to(torch.float64)
        result.update(
            {
                "min": float(values.min().item()),
                "max": float(values.max().item()),
                "mean": float(values.mean().item()),
                "std": float(values.std(unbiased=False).item()),
            }
        )
    else:
        result.update({"min": None, "max": None, "mean": None, "std": None})
    return result


def total_grad_norm(module: nn.Module) -> float:
    total = 0.0
    for parameter in module.parameters():
        if parameter.grad is None:
            continue
        value = parameter.grad.detach().to(torch.float64)
        total += float(torch.sum(value * value).item())
    return math.sqrt(total)


def resolve_device(value: str) -> torch.device:
    value = value.lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但当前环境 torch.cuda.is_available()=False")
    return device


def parse_int_tuple(value: str) -> Tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是逗号分隔的整数") from exc
    if not result or any(x <= 0 for x in result):
        raise argparse.ArgumentTypeError("必须是逗号分隔的正整数")
    return result


def center_crop_3d(tensor: torch.Tensor, crop_h: Optional[int], crop_w: Optional[int]) -> torch.Tensor:
    """裁剪 [B,C,L,H,W]，只用于结构 smoke test。"""
    if tensor.ndim != 5:
        raise ValueError(f"三维场应为 [B,C,L,H,W]，实际={tuple(tensor.shape)}")
    height, width = tensor.shape[-2:]
    out_h = height if crop_h is None else min(int(crop_h), int(height))
    out_w = width if crop_w is None else min(int(crop_w), int(width))
    top = (height - out_h) // 2
    left = (width - out_w) // 2
    return tensor[..., top : top + out_h, left : left + out_w]


def center_crop_2d(tensor: torch.Tensor, crop_h: Optional[int], crop_w: Optional[int]) -> torch.Tensor:
    """裁剪 [B,C,H,W]，只用于结构 smoke test。"""
    if tensor.ndim != 4:
        raise ValueError(f"二维场应为 [B,C,H,W]，实际={tuple(tensor.shape)}")
    height, width = tensor.shape[-2:]
    out_h = height if crop_h is None else min(int(crop_h), int(height))
    out_w = width if crop_w is None else min(int(crop_w), int(width))
    top = (height - out_h) // 2
    left = (width - out_w) // 2
    return tensor[..., top : top + out_h, left : left + out_w]


# =============================================================================
# 3. 基础层
# =============================================================================


class ChannelRMSNorm3d(nn.Module):
    """
    在每个 [lev,lat,lon] 网格点上沿 channel 维做 RMSNorm。

    与 BatchNorm 不同，不依赖 batch 统计；与 GroupNorm 不同，不混合空间位置。
    """

    def __init__(self, channels: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels 必须为正整数")
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != self.channels:
            raise ValueError(
                f"RMSNorm 预期 [B,{self.channels},L,H,W]，实际={tuple(x.shape)}"
            )
        # 只做一次 float32 转换；原实现 x.float() 调用了两次并生成冗余临时量。
        x_float = x.float()
        rms = torch.mean(x_float.square(), dim=1, keepdim=True)
        inv_rms = torch.rsqrt(rms + self.eps).to(dtype=x.dtype)
        normalized = x * inv_rms
        return normalized * self.weight[None, :, None, None, None].to(x.dtype)


class DropPath(nn.Module):
    """按样本随机丢弃整个残差分支。"""

    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= probability < 1.0:
            raise ValueError("DropPath probability 必须在 [0,1) 内")
        self.probability = float(probability)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.probability == 0.0 or not self.training:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class LevelwisePointwise(nn.Module):
    """使用 1x1x1 Conv3d 在每个垂直层共享同一通道映射。

    数学上与旧版“permute -> B*L Conv2d -> permute”完全等价，但避免
    每次前向中的两次整张量布局复制。
    """

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"LevelwisePointwise 预期 [B,{self.in_channels},L,H,W]，"
                f"实际={tuple(x.shape)}"
            )
        return self.conv(x)


class GlobalDepthwiseConv2d(nn.Module):
    """在 5D 布局中执行逐层共享的水平 depthwise 卷积。

    卷积核为 [1,k,k]，因此不会混合垂直层；经度采用 circular padding，
    纬度采用 replicate padding。与旧版逐层 Conv2d 数学等价，同时避免
    [B,C,L,H,W] 与 [B*L,C,H,W] 之间的大规模重排复制。
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size 必须为奇数")
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.padding = (kernel_size // 2) * dilation
        self.conv = nn.Conv3d(
            channels,
            channels,
            kernel_size=(1, kernel_size, kernel_size),
            dilation=(1, dilation, dilation),
            padding=0,
            groups=channels,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != self.channels:
            raise ValueError(
                f"GlobalDepthwiseConv2d 预期 [B,{self.channels},L,H,W]，"
                f"实际={tuple(x.shape)}"
            )
        pad = self.padding
        if pad:
            # F.pad 的 5D 参数顺序为 W、H、L。
            x = F.pad(x, (pad, pad, 0, 0, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, pad, pad, 0, 0), mode="replicate")
        return self.conv(x)


class VerticalDepthwiseConv3d(nn.Module):
    """只沿 lev 方向混合的 depthwise Conv3d。"""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size 必须为奇数")
        self.channels = int(channels)
        self.padding = (kernel_size // 2) * int(dilation)
        self.conv = nn.Conv3d(
            channels,
            channels,
            kernel_size=(kernel_size, 1, 1),
            dilation=(dilation, 1, 1),
            padding=0,
            groups=channels,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != self.channels:
            raise ValueError(
                f"VerticalDepthwiseConv3d 预期 [B,{self.channels},L,H,W]，"
                f"实际={tuple(x.shape)}"
            )
        if self.padding:
            x = F.pad(
                x,
                (0, 0, 0, 0, self.padding, self.padding),
                mode="replicate",
            )
        return self.conv(x)


class FiLM2d(nn.Module):
    """
    把二维场编码为三维潜变量的 scale/shift。

    输入： [B,C2,H,W]
    输出： gamma,beta，形状 [B,hidden,1,H,W]，沿 lev 广播。
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        intermediate_channels: int,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        middle = max(int(intermediate_channels), 4)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, middle, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(middle, 2 * hidden_channels, kernel_size=1),
        )
        # 初始不改变三维主干。
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"FiLM2d 预期 [B,{self.in_channels},H,W]，实际={tuple(x.shape)}"
            )
        gamma, beta = self.net(x).chunk(2, dim=1)
        # tanh 防止训练早期 scale 失控。
        return torch.tanh(gamma).unsqueeze(2), beta.unsqueeze(2)


class CoordinateFiLM(nn.Module):
    """基于规则全球网格索引生成纬度/经度周期特征并进行 FiLM 调制。"""

    def __init__(self, hidden_channels: int, intermediate_channels: int) -> None:
        super().__init__()
        self.film = FiLM2d(4, hidden_channels, intermediate_channels)
        self._cache: Dict[Tuple[int, int, str, str], torch.Tensor] = {}

    def _features(
        self,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = (height, width, str(device), str(dtype))
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        lat = torch.linspace(
            -0.5 * math.pi,
            0.5 * math.pi,
            height,
            device=device,
            dtype=dtype,
        )
        # endpoint=False 的等价写法，避免 -pi 与 pi 重复。
        lon = (
            torch.arange(width, device=device, dtype=dtype)
            / float(width)
            * (2.0 * math.pi)
            - math.pi
        )
        sin_lat = torch.sin(lat)[:, None].expand(height, width)
        cos_lat = torch.cos(lat)[:, None].expand(height, width)
        sin_lon = torch.sin(lon)[None, :].expand(height, width)
        cos_lon = torch.cos(lon)[None, :].expand(height, width)
        features = torch.stack(
            (sin_lat, cos_lat, sin_lon, cos_lon), dim=0
        ).unsqueeze(0)
        self._cache[key] = features
        return features

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 5:
            raise ValueError("CoordinateFiLM 需要三维潜变量")
        batch, _, _, height, width = x.shape
        features = self._features(height, width, x.device, x.dtype)
        if batch != 1:
            features = features.expand(batch, -1, -1, -1)
        return self.film(features)

    def __getstate__(self) -> Dict[str, object]:
        state = self.__dict__.copy()
        state["_cache"] = {}
        return state


class ChannelMLP3d(nn.Module):
    """逐网格点的通道 MLP，使用 1x1x1 Conv3d。"""

    def __init__(self, channels: int, ratio: float, dropout: float) -> None:
        super().__init__()
        hidden = max(int(round(channels * ratio)), channels)
        self.net = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv3d(hidden, channels, kernel_size=1),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# 4. ResCNN 残差块
# =============================================================================


class HybridResidualBlock(nn.Module):
    """水平、垂直和通道三个残差子块。"""

    def __init__(
        self,
        channels: int,
        *,
        horizontal_kernel_size: int,
        vertical_kernel_size: int,
        horizontal_dilation: int,
        vertical_dilation: int,
        mlp_ratio: float,
        dropout: float,
        drop_path: float,
        residual_scale_init: float,
        norm_eps: float,
    ) -> None:
        super().__init__()
        self.norm_horizontal = ChannelRMSNorm3d(channels, eps=norm_eps)
        self.horizontal_depthwise = GlobalDepthwiseConv2d(
            channels,
            kernel_size=horizontal_kernel_size,
            dilation=horizontal_dilation,
        )
        self.horizontal_pointwise = LevelwisePointwise(channels, channels)

        self.norm_vertical = ChannelRMSNorm3d(channels, eps=norm_eps)
        self.vertical_depthwise = VerticalDepthwiseConv3d(
            channels,
            kernel_size=vertical_kernel_size,
            dilation=vertical_dilation,
        )
        self.vertical_pointwise = nn.Conv3d(channels, channels, kernel_size=1)

        self.norm_mlp = ChannelRMSNorm3d(channels, eps=norm_eps)
        self.mlp = ChannelMLP3d(channels, ratio=mlp_ratio, dropout=dropout)

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

        scale = float(residual_scale_init)
        self.horizontal_scale = nn.Parameter(torch.full((channels,), scale))
        self.vertical_scale = nn.Parameter(torch.full((channels,), scale))
        self.mlp_scale = nn.Parameter(torch.full((channels,), scale))

    @staticmethod
    def _scale(x: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return x * value[None, :, None, None, None].to(dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.norm_horizontal(x)
        y = self.horizontal_depthwise(y)
        y = self.activation(y)
        y = self.horizontal_pointwise(y)
        y = self.dropout(y)
        x = residual + self.drop_path(self._scale(y, self.horizontal_scale))

        residual = x
        y = self.norm_vertical(x)
        y = self.vertical_depthwise(y)
        y = self.activation(y)
        y = self.vertical_pointwise(y)
        y = self.dropout(y)
        x = residual + self.drop_path(self._scale(y, self.vertical_scale))

        residual = x
        y = self.mlp(self.norm_mlp(x))
        x = residual + self.drop_path(self._scale(y, self.mlp_scale))
        return x


# =============================================================================
# 5. 主模型
# =============================================================================


class GEOSChemResCNN(nn.Module):
    """GEOS-Chem 一小时归一化状态增量 ResCNN。"""

    def __init__(self, config: ResCNNConfig) -> None:
        super().__init__()
        self.config = config
        hidden = config.hidden_channels

        self.state_encoder = LevelwisePointwise(config.state_channels, hidden)

        self.met3d_encoder: Optional[LevelwisePointwise]
        self.met2d_film: Optional[FiLM2d]
        if config.input_mode in {"m2", "m3"}:
            self.met3d_encoder = LevelwisePointwise(config.met3d_channels, hidden)
            self.met2d_film = FiLM2d(
                config.met2d_channels,
                hidden,
                intermediate_channels=max(hidden // 2, 8),
            )
        else:
            self.met3d_encoder = None
            self.met2d_film = None

        self.emission3d_encoder: Optional[LevelwisePointwise]
        self.emission2d_film: Optional[FiLM2d]
        if config.input_mode == "m3":
            self.emission3d_encoder = LevelwisePointwise(
                config.emission3d_channels, hidden
            )
            self.emission2d_film = FiLM2d(
                config.emission2d_channels,
                hidden,
                intermediate_channels=max(hidden // 2, 8),
            )
        else:
            self.emission3d_encoder = None
            self.emission2d_film = None

        if config.use_level_embedding:
            self.level_embedding = nn.Parameter(
                torch.zeros(1, hidden, config.n_levels, 1, 1)
            )
            nn.init.trunc_normal_(self.level_embedding, std=0.02)
        else:
            self.register_parameter("level_embedding", None)

        if config.use_coordinate_conditioning:
            self.coordinate_film: Optional[CoordinateFiLM] = CoordinateFiLM(
                hidden,
                intermediate_channels=config.coordinate_hidden_channels,
            )
        else:
            self.coordinate_film = None

        drop_rates = torch.linspace(0.0, config.drop_path, config.num_blocks).tolist()
        blocks: List[nn.Module] = []
        for index in range(config.num_blocks):
            h_dilation, v_dilation = config.dilation_for_block(index)
            blocks.append(
                HybridResidualBlock(
                    hidden,
                    horizontal_kernel_size=config.horizontal_kernel_size,
                    vertical_kernel_size=config.vertical_kernel_size,
                    horizontal_dilation=h_dilation,
                    vertical_dilation=v_dilation,
                    mlp_ratio=config.mlp_ratio,
                    dropout=config.dropout,
                    drop_path=float(drop_rates[index]),
                    residual_scale_init=config.residual_scale_init,
                    norm_eps=config.norm_eps,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.output_norm = ChannelRMSNorm3d(hidden, eps=config.norm_eps)
        self.output_head = LevelwisePointwise(hidden, config.output_channels)

        self._initialize_weights()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # FiLM 末层必须保持零初始化，避免初始时二维场过度调制。
        for film in (self.met2d_film, self.emission2d_film):
            if film is not None:
                nn.init.zeros_(film.net[-1].weight)
                nn.init.zeros_(film.net[-1].bias)
        if self.coordinate_film is not None:
            nn.init.zeros_(self.coordinate_film.film.net[-1].weight)
            nn.init.zeros_(self.coordinate_film.film.net[-1].bias)

        head = self.output_head.conv
        if self.config.output_init == "zero":
            nn.init.zeros_(head.weight)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        elif self.config.output_init == "small":
            nn.init.normal_(head.weight, mean=0.0, std=self.config.output_init_scale)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        # default 保留上面的 Kaiming 初始化。

    # ------------------------------------------------------------------
    # 输入验证
    # ------------------------------------------------------------------
    @staticmethod
    def _require_5d(
        name: str,
        tensor: Optional[torch.Tensor],
        channels: int,
        reference: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if tensor is None:
            raise ValueError(f"当前 input_mode 需要 {name}，但收到 None")
        if tensor.ndim != 5:
            raise ValueError(
                f"{name} 应为 [B,{channels},L,H,W]，实际={tuple(tensor.shape)}"
            )
        if tensor.shape[1] != channels:
            raise ValueError(f"{name} 通道数={tensor.shape[1]}，预期={channels}")
        if reference is not None:
            if tensor.shape[0] != reference.shape[0] or tensor.shape[2:] != reference.shape[2:]:
                raise ValueError(
                    f"{name} 与 state 的 batch/lev/lat/lon 不一致："
                    f"{tuple(tensor.shape)} vs {tuple(reference.shape)}"
                )
            if tensor.device != reference.device:
                raise ValueError(f"{name} 与 state 不在同一 device")
            if tensor.dtype != reference.dtype:
                raise ValueError(f"{name} 与 state dtype 不一致")
        return tensor

    @staticmethod
    def _require_4d(
        name: str,
        tensor: Optional[torch.Tensor],
        channels: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if tensor is None:
            raise ValueError(f"当前 input_mode 需要 {name}，但收到 None")
        if tensor.ndim != 4:
            raise ValueError(
                f"{name} 应为 [B,{channels},H,W]，实际={tuple(tensor.shape)}"
            )
        if tensor.shape[1] != channels:
            raise ValueError(f"{name} 通道数={tensor.shape[1]}，预期={channels}")
        if tensor.shape[0] != reference.shape[0] or tensor.shape[-2:] != reference.shape[-2:]:
            raise ValueError(
                f"{name} 与 state 的 batch/lat/lon 不一致："
                f"{tuple(tensor.shape)} vs {tuple(reference.shape)}"
            )
        if tensor.device != reference.device:
            raise ValueError(f"{name} 与 state 不在同一 device")
        if tensor.dtype != reference.dtype:
            raise ValueError(f"{name} 与 state dtype 不一致")
        return tensor

    def _validate_inputs(
        self,
        state: torch.Tensor,
        met3d: Optional[torch.Tensor],
        met2d: Optional[torch.Tensor],
        emission3d: Optional[torch.Tensor],
        emission2d: Optional[torch.Tensor],
    ) -> None:
        state = self._require_5d(
            "state", state, self.config.state_channels
        )
        if state.shape[2] != self.config.n_levels:
            raise ValueError(
                f"state 层数={state.shape[2]}，模型配置 n_levels={self.config.n_levels}"
            )
        if not torch.is_floating_point(state):
            raise TypeError("state 必须是浮点 Tensor")

        if self.config.input_mode in {"m2", "m3"}:
            self._require_5d(
                "met3d", met3d, self.config.met3d_channels, reference=state
            )
            self._require_4d(
                "met2d", met2d, self.config.met2d_channels, reference=state
            )
        elif met3d is not None or met2d is not None:
            logging.debug("M1 收到 met 输入，但模型将忽略它们")

        if self.config.input_mode == "m3":
            self._require_5d(
                "emission3d",
                emission3d,
                self.config.emission3d_channels,
                reference=state,
            )
            self._require_4d(
                "emission2d",
                emission2d,
                self.config.emission2d_channels,
                reference=state,
            )
        elif emission3d is not None or emission2d is not None:
            logging.debug("M1/M2 收到 emission 输入，但模型将忽略它们")

    # ------------------------------------------------------------------
    # 前向
    # ------------------------------------------------------------------
    @staticmethod
    def _apply_film(
        x: torch.Tensor,
        film: FiLM2d,
        source: torch.Tensor,
    ) -> torch.Tensor:
        gamma, beta = film(source)
        return x * (1.0 + gamma) + beta

    @staticmethod
    def _checkpoint_call(block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        try:
            return checkpoint(block, x, use_reentrant=False)
        except TypeError:
            # 兼容较旧 PyTorch。
            return checkpoint(block, x)

    def forward(
        self,
        state: torch.Tensor,
        met3d: Optional[torch.Tensor] = None,
        met2d: Optional[torch.Tensor] = None,
        emission3d: Optional[torch.Tensor] = None,
        emission2d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.config.validate_inputs:
            self._validate_inputs(state, met3d, met2d, emission3d, emission2d)

        x = self.state_encoder(state)

        if self.config.input_mode in {"m2", "m3"}:
            assert self.met3d_encoder is not None
            assert self.met2d_film is not None
            assert met3d is not None and met2d is not None
            x = x + self.met3d_encoder(met3d)
            x = self._apply_film(x, self.met2d_film, met2d)

        if self.config.input_mode == "m3":
            assert self.emission3d_encoder is not None
            assert self.emission2d_film is not None
            assert emission3d is not None and emission2d is not None
            x = x + self.emission3d_encoder(emission3d)
            x = self._apply_film(x, self.emission2d_film, emission2d)

        if self.level_embedding is not None:
            if x.shape[2] != self.level_embedding.shape[2]:
                raise ValueError(
                    f"输入层数={x.shape[2]}，level_embedding 层数="
                    f"{self.level_embedding.shape[2]}"
                )
            x = x + self.level_embedding.to(dtype=x.dtype)

        if self.coordinate_film is not None:
            gamma, beta = self.coordinate_film(x)
            x = x * (1.0 + gamma) + beta

        for block in self.blocks:
            if (
                self.config.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and x.requires_grad
            ):
                x = self._checkpoint_call(block, x)
            else:
                x = block(x)

        prediction = self.output_head(self.output_norm(x))
        expected = (
            state.shape[0],
            self.config.output_channels,
            state.shape[2],
            state.shape[3],
            state.shape[4],
        )
        if prediction.shape != expected:
            raise RuntimeError(
                f"模型输出形状={tuple(prediction.shape)}，预期={expected}"
            )
        return prediction

    def forward_batch(self, batch: Mapping[str, object]) -> torch.Tensor:
        """直接接收 05 Dataset 返回的 batch 字典。"""
        state = batch.get("state")
        if not isinstance(state, torch.Tensor):
            raise TypeError("batch['state'] 必须是 Tensor")

        def optional_tensor(name: str) -> Optional[torch.Tensor]:
            value = batch.get(name)
            if value is None:
                return None
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"batch[{name!r}] 必须是 Tensor")
            return value

        return self(
            state,
            optional_tensor("met3d"),
            optional_tensor("met2d"),
            optional_tensor("emission3d"),
            optional_tensor("emission2d"),
        )

    def summary(self) -> Dict[str, object]:
        return {
            "class": self.__class__.__name__,
            "config": self.config.to_dict(),
            "parameters_total": count_parameters(self),
            "parameters_trainable": count_parameters(self, trainable_only=True),
            "parameter_bytes": parameter_size_bytes(self),
            "buffer_bytes": buffer_size_bytes(self),
        }


# =============================================================================
# 6. 构建与保存
# =============================================================================


def build_rescnn(
    input_mode: str = "m1",
    **overrides: object,
) -> GEOSChemResCNN:
    """使用默认通道数构建模型；overrides 可覆盖 ResCNNConfig 字段。"""
    config = ResCNNConfig(input_mode=input_mode, **overrides)
    return GEOSChemResCNN(config)


def save_model_config(path: Path, config: ResCNNConfig) -> None:
    atomic_write_json(path, config.to_dict())


def load_model_config(path: Path) -> ResCNNConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("模型配置 JSON 顶层必须是对象")
    return ResCNNConfig.from_dict(payload)


# =============================================================================
# 7. Smoke test 数据
# =============================================================================


def synthetic_batch(
    config: ResCNNConfig,
    *,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    if batch_size <= 0 or height <= 0 or width <= 0:
        raise ValueError("batch_size/height/width 必须为正整数")

    shape3d = (batch_size, config.n_levels, height, width)
    result: Dict[str, torch.Tensor] = {
        "state": torch.randn(
            batch_size,
            config.state_channels,
            config.n_levels,
            height,
            width,
            device=device,
            dtype=dtype,
        ),
        "target_delta": torch.randn(
            batch_size,
            config.output_channels,
            config.n_levels,
            height,
            width,
            device=device,
            dtype=dtype,
        ),
    }
    del shape3d

    if config.input_mode in {"m2", "m3"}:
        result["met3d"] = torch.randn(
            batch_size,
            config.met3d_channels,
            config.n_levels,
            height,
            width,
            device=device,
            dtype=dtype,
        )
        result["met2d"] = torch.randn(
            batch_size,
            config.met2d_channels,
            height,
            width,
            device=device,
            dtype=dtype,
        )
    if config.input_mode == "m3":
        result["emission3d"] = torch.randn(
            batch_size,
            config.emission3d_channels,
            config.n_levels,
            height,
            width,
            device=device,
            dtype=dtype,
        )
        result["emission2d"] = torch.randn(
            batch_size,
            config.emission2d_channels,
            height,
            width,
            device=device,
            dtype=dtype,
        )
    return result


def import_dataset_module(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset 脚本不存在：{path}")
    spec = importlib.util.spec_from_file_location("geoschem_dataset_05", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法导入 Dataset 脚本：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def dataset_batch(
    args: argparse.Namespace,
    device: torch.device,
    input_mode: str,
) -> Dict[str, object]:
    if args.index_csv is None or args.normalization_npz is None:
        raise ValueError(
            "--smoke-source dataset 时必须提供 --index-csv 和 --normalization-npz"
        )
    module = import_dataset_module(args.dataset_script.resolve())
    dataset = module.GEOSChemHourlyDataset(
        index_csv=args.index_csv,
        normalization_npz=args.normalization_npz,
        data_dir=args.data_dir,
        split=args.split,
        input_mode=input_mode,
        target_kind="delta",
        max_samples=max(args.batch_size, 1),
        max_open_files=args.max_open_files,
        missing_policy="error",
        return_metadata=False,
        validate_files=not args.no_validate_files,
        validate_schema=not args.no_validate_schema,
    )
    loader = module.make_dataloader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor,
        seed=args.seed,
    )
    try:
        batch = next(iter(loader))
    finally:
        dataset.close()

    result: Dict[str, object] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            if value.ndim == 5:
                value = center_crop_3d(value, args.crop_lat, args.crop_lon)
            elif value.ndim == 4:
                value = center_crop_2d(value, args.crop_lat, args.crop_lon)
            result[key] = value.to(device=device, non_blocking=args.pin_memory)
        else:
            result[key] = value
    return result


# =============================================================================
# 8. CLI
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GEOS-Chem ResCNN 模型定义与前向/反向 smoke test。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 模型结构
    parser.add_argument("--input-mode", choices=sorted(VALID_INPUT_MODES), default="m1")
    parser.add_argument("--levels", type=int, default=47)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--num-blocks", type=int, default=6)
    parser.add_argument("--horizontal-kernel-size", type=int, default=5)
    parser.add_argument("--vertical-kernel-size", type=int, default=3)
    parser.add_argument(
        "--horizontal-dilations", type=parse_int_tuple, default=(1, 2, 4, 8, 4, 2)
    )
    parser.add_argument(
        "--vertical-dilations", type=parse_int_tuple, default=(1, 1, 2, 4, 2, 1)
    )
    parser.add_argument("--mlp-ratio", type=float, default=2.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--drop-path", type=float, default=0.0)
    parser.add_argument("--residual-scale-init", type=float, default=0.1)
    parser.add_argument("--norm-eps", type=float, default=1.0e-6)
    parser.add_argument("--no-level-embedding", action="store_true")
    parser.add_argument("--no-coordinate-conditioning", action="store_true")
    parser.add_argument("--coordinate-hidden-channels", type=int, default=16)
    parser.add_argument("--output-init", choices=sorted(VALID_OUTPUT_INITS), default="small")
    parser.add_argument("--output-init-scale", type=float, default=1.0e-3)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--no-validate-inputs", action="store_true")

    # smoke test
    parser.add_argument("--smoke-source", choices=("synthetic", "dataset"), default="synthetic")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=16, help="synthetic 网格纬向大小")
    parser.add_argument("--width", type=int, default=24, help="synthetic 网格经向大小")
    parser.add_argument("--crop-lat", type=int, default=None, help="真实 Dataset smoke test 的纬向中心裁剪")
    parser.add_argument("--crop-lon", type=int, default=None, help="真实 Dataset smoke test 的经向中心裁剪")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--amp", action="store_true", help="CUDA 上使用 autocast float16")
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--eval", action="store_true", help="使用 eval 模式；默认 train 模式")
    parser.add_argument("--iterations", type=int, default=1)

    # 真实 Dataset 参数
    parser.add_argument(
        "--dataset-script",
        type=Path,
        default=Path(__file__).resolve().with_name("05_geoschem_dataset.py"),
    )
    parser.add_argument("--index-csv", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--normalization-npz", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="train")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--max-open-files", type=int, default=4)
    parser.add_argument("--no-validate-files", action="store_true")
    parser.add_argument("--no-validate-schema", action="store_true")

    # 输出
    parser.add_argument("--config-json", type=Path, default=None, help="读取模型配置；命令行结构参数将被忽略")
    parser.add_argument("--save-config", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> ResCNNConfig:
    if args.config_json is not None:
        config = load_model_config(args.config_json.resolve())
        if config.input_mode != args.input_mode:
            logging.warning(
                "config JSON 的 input_mode=%s；忽略命令行 input_mode=%s",
                config.input_mode,
                args.input_mode,
            )
        return config
    return ResCNNConfig(
        input_mode=args.input_mode,
        n_levels=args.levels,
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


def move_batch_dtype(
    batch: Mapping[str, object],
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, object]:
    result: Dict[str, object] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.to(device=device, dtype=dtype)
        else:
            result[key] = value
    return result


def run_smoke_test(args: argparse.Namespace) -> Dict[str, object]:
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    config = config_from_args(args)
    model = GEOSChemResCNN(config).to(device=device, dtype=dtype)
    model.eval() if args.eval else model.train()

    if args.save_config is not None:
        save_model_config(args.save_config.resolve(), config)

    if args.smoke_source == "synthetic":
        batch: Dict[str, object] = synthetic_batch(
            config,
            batch_size=args.batch_size,
            height=args.height,
            width=args.width,
            device=device,
            dtype=dtype,
        )
    else:
        batch = dataset_batch(args, device, config.input_mode)
        batch = move_batch_dtype(batch, device, dtype)

    target = batch.get("target_delta")
    if not isinstance(target, torch.Tensor):
        raise TypeError("smoke batch 必须包含 Tensor target_delta")

    tensor_inputs = {
        key: tensor_summary(value)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }
    for key, info in tensor_inputs.items():
        if info["finite"] != info["total"]:
            raise ValueError(f"输入 {key} 含非有限值")

    use_amp = bool(args.amp and device.type == "cuda" and dtype == torch.float32)
    if args.amp and not use_amp:
        logging.warning("--amp 仅在 CUDA + float32 下启用；当前忽略")

    if args.iterations <= 0:
        raise ValueError("iterations 必须为正整数")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    prediction: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    for _ in range(args.iterations):
        model.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            prediction = model.forward_batch(batch)
            loss = F.mse_loss(prediction, target)
        if args.backward:
            loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    assert prediction is not None and loss is not None
    output_info = tensor_summary(prediction)
    if output_info["finite"] != output_info["total"]:
        raise RuntimeError("模型输出含 NaN/Inf")
    if prediction.shape != target.shape:
        raise RuntimeError(
            f"prediction shape={tuple(prediction.shape)}，target={tuple(target.shape)}"
        )

    summary: Dict[str, object] = {
        "status": "PASS",
        "source": args.smoke_source,
        "device": str(device),
        "dtype": str(dtype),
        "amp": use_amp,
        "training_mode": model.training,
        "backward": bool(args.backward),
        "iterations": args.iterations,
        "elapsed_seconds": elapsed,
        "seconds_per_iteration": elapsed / args.iterations,
        "loss_mse": float(loss.detach().item()),
        "gradient_l2_norm": total_grad_norm(model) if args.backward else None,
        "model": model.summary(),
        "inputs": tensor_inputs,
        "prediction": output_info,
        "target": tensor_summary(target),
    }
    if device.type == "cuda":
        summary["cuda_peak_allocated_bytes"] = int(
            torch.cuda.max_memory_allocated(device)
        )
        summary["cuda_peak_reserved_bytes"] = int(
            torch.cuda.max_memory_reserved(device)
        )

    print("\n========== GEOS-Chem ResCNN ==========")
    print(f"状态                : {summary['status']}")
    print(f"输入模式            : {config.input_mode.upper()}")
    print(f"数据来源            : {args.smoke_source}")
    print(f"设备                : {device}")
    print(f"dtype               : {dtype}")
    print(f"训练模式            : {model.training}")
    print(f"反向传播            : {args.backward}")
    print(f"hidden channels     : {config.hidden_channels}")
    print(f"残差块              : {config.num_blocks}")
    print(f"参数量              : {count_parameters(model):,}")
    print(f"参数内存            : {human_bytes(parameter_size_bytes(model))}")
    print(f"输入 state          : {tuple(batch['state'].shape)}")
    print(f"输出 prediction     : {tuple(prediction.shape)}")
    print(f"目标 target_delta   : {tuple(target.shape)}")
    print(f"输出范围            : [{output_info['min']}, {output_info['max']}]")
    print(f"MSE loss            : {summary['loss_mse']}")
    print(f"梯度 L2 norm        : {summary['gradient_l2_norm']}")
    print(f"单次时间            : {summary['seconds_per_iteration']:.6f} s")
    if device.type == "cuda":
        print(
            "CUDA 峰值 allocated : "
            f"{human_bytes(summary['cuda_peak_allocated_bytes'])}"
        )
        print(
            "CUDA 峰值 reserved  : "
            f"{human_bytes(summary['cuda_peak_reserved_bytes'])}"
        )
    print("======================================")

    if args.summary_json is not None:
        atomic_write_json(args.summary_json.resolve(), summary)
        print(f"摘要                : {args.summary_json.resolve()}")

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    try:
        run_smoke_test(args)
    except Exception:
        logging.exception("ResCNN smoke test 失败")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

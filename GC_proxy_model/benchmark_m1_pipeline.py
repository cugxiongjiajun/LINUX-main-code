#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分阶段测量 GEOS-Chem M1 数据、传输、前向和训练吞吐率。

该脚本不保存 checkpoint，不修改缓存，只读取指定 Dataset/Model 脚本。
建议分别对原版与 optimized 版运行同一命令，比较结果。
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def import_module(path: Path, name: str):
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("必须为正整数")
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="分阶段 benchmark M1 数据与训练流水线。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-script", type=Path, required=True)
    parser.add_argument("--model-script", type=Path, required=True)
    parser.add_argument("--train-index-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--normalization-npz", type=Path, required=True)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=positive_int, default=2)
    parser.add_argument("--warmup-steps", type=positive_int, default=5)
    parser.add_argument("--measure-steps", type=positive_int, default=20)
    parser.add_argument("--hidden-channels", type=positive_int, default=32)
    parser.add_argument("--num-blocks", type=positive_int, default=6)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--cudnn-benchmark", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def make_dataset_and_loader(args: argparse.Namespace, dataset_module: Any):
    dataset = dataset_module.GEOSChemHourlyDataset(
        index_csv=args.train_index_csv,
        normalization_npz=args.normalization_npz,
        data_dir=args.data_dir,
        split="train",
        input_mode="m1",
        target_kind="delta",
        dtype=torch.float32,
        return_metadata=False,
        return_raw_state=False,
        return_raw_target=False,
        validate_files=True,
        validate_schema=True,
    )
    loader = dataset_module.make_dataloader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        drop_last=True,
        prefetch_factor=args.prefetch_factor,
        seed=args.seed,
    )
    return dataset, loader


def build_model(args: argparse.Namespace, model_module: Any, dataset: Any):
    state = dataset.normalization["state"]
    delta = dataset.normalization["delta_state"]
    config = model_module.ResCNNConfig(
        input_mode="m1",
        state_channels=state.n_channels,
        output_channels=delta.n_channels,
        n_levels=dataset.grid.shape[0],
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        horizontal_kernel_size=5,
        vertical_kernel_size=3,
        horizontal_dilations=(1, 2, 4, 8, 4, 2),
        vertical_dilations=(1, 1, 2, 4, 2, 1),
        mlp_ratio=2.0,
        dropout=0.0,
        drop_path=0.0,
        use_level_embedding=True,
        use_coordinate_conditioning=True,
        output_init="small",
        gradient_checkpointing=False,
        validate_inputs=False,
    )
    return model_module.GEOSChemResCNN(config)


def phase_batches(loader: Iterable[Mapping[str, object]], total: int):
    iterator = iter(loader)
    for _ in range(total):
        try:
            yield next(iterator)
        except StopIteration:
            iterator = iter(loader)
            yield next(iterator)


def report(name: str, seconds: float, samples: int) -> None:
    print(
        f"{name:<24} {seconds:9.3f} s | "
        f"{samples / max(seconds, 1e-12):8.3f} samples/s"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.num_workers < 0:
        raise ValueError("num-workers 不能为负")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("该 benchmark 需要 CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)

    dataset_module = import_module(args.dataset_script, "bench_dataset")
    model_module = import_module(args.model_script, "bench_model")
    dataset, loader = make_dataset_and_loader(args, dataset_module)
    model = build_model(args, model_module, dataset).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    lat = torch.as_tensor(
        np.clip(np.cos(np.deg2rad(dataset.grid.lat)), 0.0, None),
        device=device,
        dtype=torch.float32,
    ).view(1, 1, 1, -1, 1)

    print("========== M1 Pipeline Benchmark ==========")
    print(f"dataset        : {args.dataset_script.resolve()}")
    print(f"model          : {args.model_script.resolve()}")
    print(f"GPU            : {torch.cuda.get_device_name(device)}")
    print(f"batch/workers  : {args.batch_size}/{args.num_workers}")
    print(f"AMP            : {args.amp}")

    # 1) DataLoader only.
    total = args.warmup_steps + args.measure_steps
    batches = phase_batches(loader, total)
    for _ in range(args.warmup_steps):
        next(batches)
    start = time.perf_counter()
    first = None
    for _ in range(args.measure_steps):
        first = next(batches)
    data_seconds = time.perf_counter() - start
    report("DataLoader only", data_seconds, args.measure_steps * args.batch_size)
    assert first is not None
    state0 = first["state"]
    target0 = first["target_delta"]
    print(f"batch state    : {tuple(state0.shape)} {state0.dtype}")
    print(f"batch target   : {tuple(target0.shape)} {target0.dtype}")

    def amp_context():
        return torch.autocast("cuda", dtype=torch.float16, enabled=args.amp)

    # 2) Integrated H2D.
    batches = phase_batches(loader, total)
    for _ in range(args.warmup_steps):
        batch = next(batches)
        _ = batch["state"].to(device, non_blocking=True)
        _ = batch["target_delta"].to(device, non_blocking=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.measure_steps):
        batch = next(batches)
        _ = batch["state"].to(device, non_blocking=True)
        _ = batch["target_delta"].to(device, non_blocking=True)
    torch.cuda.synchronize()
    h2d_seconds = time.perf_counter() - start
    report("DataLoader + H2D", h2d_seconds, args.measure_steps * args.batch_size)

    # 3) Forward only.
    batches = phase_batches(loader, total)
    with torch.inference_mode():
        for _ in range(args.warmup_steps):
            batch = next(batches)
            state = batch["state"].to(device, non_blocking=True)
            with amp_context():
                _ = model(state)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.measure_steps):
            batch = next(batches)
            state = batch["state"].to(device, non_blocking=True)
            with amp_context():
                _ = model(state)
        torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - start
    report("Data + H2D + forward", forward_seconds, args.measure_steps * args.batch_size)

    # 4) Full training step, deliberately without reporting metrics.
    batches = phase_batches(loader, total)
    for index in range(total):
        batch = next(batches)
        state = batch["state"].to(device, non_blocking=True)
        target = batch["target_delta"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with amp_context():
            prediction = model(state)
            pointwise = F.huber_loss(prediction, target, reduction="none", delta=1.0)
            numerator = (pointwise * lat).sum()
            denominator = (
                lat.sum()
                * prediction.shape[0]
                * prediction.shape[1]
                * prediction.shape[2]
                * prediction.shape[4]
            )
            loss = numerator / denominator
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if index + 1 == args.warmup_steps:
            torch.cuda.synchronize()
            start = time.perf_counter()
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start
    report("Full train, no metrics", train_seconds, args.measure_steps * args.batch_size)

    allocated = torch.cuda.max_memory_allocated() / (1024**3)
    reserved = torch.cuda.max_memory_reserved() / (1024**3)
    print(f"max memory     : allocated={allocated:.2f} GiB reserved={reserved:.2f} GiB")
    print("===========================================")
    if hasattr(dataset, "close"):
        dataset.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

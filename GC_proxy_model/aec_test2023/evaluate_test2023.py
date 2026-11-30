#!/usr/bin/env python3
"""Evaluate a frozen v5 IO checkpoint on the separate 2023 test cache."""
import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from train import (
    AECModel, FORMAT, amp_dtype, choose, codes, dump, epoch_run,
    load_checkpoint, store, write_levels,
)


def check_compatibility(cache, checkpoint):
    if cache.schema() != checkpoint["schema"]:
        raise ValueError("Test forcing schema differs from the checkpoint")
    for key in ("lev", "lat", "lon"):
        if not np.array_equal(cache.coords[key], checkpoint["coords"][key]):
            raise ValueError(f"Test grid differs from the checkpoint ({key})")
    if cache.norm != checkpoint["norm"]:
        raise ValueError("Test AEC normalization differs from training")
    for key in ("forcing_normalization", "aec_normalization"):
        if cache.fingerprint[key] != checkpoint["fingerprint"]["train"][key]:
            raise ValueError(f"Test normalization hash differs from training ({key})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "base-root", "aec-root", "normalization-npz", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=0, help="0 evaluates every valid window")
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--encode-chunk", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--amp", choices=("auto", "off", "bf16", "fp16"), default="auto")
    args = parser.parse_args()
    if args.windows < 0 or min(args.val_batch_size, args.encode_chunk, args.cpu_threads, args.log_every) < 1:
        parser.error("Invalid window, batch, thread or logging count")
    if args.out.exists():
        raise FileExistsError(args.out)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    checkpoint = load_checkpoint(args.checkpoint)
    if checkpoint["format"] not in (FORMAT, "aec_forcing_v5_io_inference"):
        raise ValueError("Expected a v5 IO checkpoint")
    if checkpoint["code"] != codes():
        raise ValueError("Use the v5 IO source files that produced this checkpoint")

    saved = checkpoint["args"]
    args.rh, args.solar = saved["rh"], saved["solar"]
    args.history, args.loss = saved["history"], saved["loss"]
    args.column_weight = saved["column_weight"]
    args.command = "evaluate"
    args.compact_root = None
    args.frame_cache_gib = 2.0
    args.no_pin = args.no_prefetch = args.timing_sync = False
    args.aux_weight = 0.0

    cache = store(args, "test", False)
    check_compatibility(cache, checkpoint)
    # Match the legacy pair indexing used for full-year 2021 validation.
    expected = np.arange("2023-01-01T00", "2023-12-31T23", dtype="datetime64[h]")
    if not np.array_equal(cache.times, expected):
        raise ValueError("Expected all 8,759 consecutive input-side hourly records for 2023")
    valid = cache.valid(args.history)
    if len(valid) != len(expected) - args.history + 1:
        raise ValueError("A cache segment is broken or has no complete history window")
    ends = choose(valid, args.windows)
    batches = [ends[i:i + args.val_batch_size] for i in range(0, len(ends), args.val_batch_size)]

    spec = dict(checkpoint["spec"], aux_channels=0)
    model = AECModel(**spec, coords=cache.coords, norm=cache.norm,
                     checkpoint_mode="off", encode_chunk=args.encode_chunk).to(device)
    model.load_state_dict({key: value for key, value in checkpoint["model"].items()
                           if not key.startswith("aux_head.")})
    logging.info("Split=test year=2023 epoch=%s windows=%d/%d",
                 checkpoint["epoch"], len(ends), len(valid))
    with torch.no_grad():
        result, levels = epoch_run(model, cache, batches, args, device, amp_dtype(args, device))
    if "state" in cache.arrays or result["windows"] != len(ends):
        raise RuntimeError("Unexpected chemistry input or incomplete evaluation")

    args.out.mkdir(parents=True, exist_ok=False)
    write_levels(args.out / "levels.csv", levels)
    dump(args.out / "evaluation.json", {
        "split": "test",
        "year": 2023,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_format": checkpoint["format"],
        "test_fingerprint": cache.fingerprint,
        "result": result,
        "target_times": [str(cache.times[i]) for i in ends],
        "chemistry_head_executed": False,
    })


if __name__ == "__main__":
    main()

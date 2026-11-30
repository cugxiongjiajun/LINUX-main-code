#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_noncontinuous_year_indexes.py

将多个已经分别建立好的样本索引合并成统一的 train / val / test 索引。

当前示例划分：
    train = 2015 全年 + 2018-01-01 至 2018-09-30
    val   = 2018-10-01 至 2018-12-31
    test  = 2022 全年

前提：以下索引已经分别由 01_build_sample_index.py 生成：
    sample_index_2015.csv
    sample_index_2018_train.csv
    sample_index_2018_val.csv
    sample_index_2022.csv

依赖：
    pandas
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd


DEFAULT_INDEX_DIR = Path("/data2/jjxiong/GC/ML_hourly_daily")

# 可按实际情况修改。一个 split 可以包含多个不连续时间段。
DEFAULT_SOURCES = [
    {
        "filename": "sample_index_2015.csv",
        "split": "train",
        "source_period": "2015_full",
    },
    {
        "filename": "sample_index_2018_train.csv",
        "split": "train",
        "source_period": "2018_01_09",
    },
    {
        "filename": "sample_index_2018_val.csv",
        "split": "val",
        "source_period": "2018_10_12",
    },
    {
        "filename": "sample_index_2022.csv",
        "split": "test",
        "source_period": "2022_full",
    },
]

REQUIRED_COLUMNS = {
    "input_time_utc",
    "target_time_utc",
    "input_file",
    "input_time_index",
    "target_file",
    "target_time_index",
}

SPLIT_ORDER = {"train": 0, "val": 1, "test": 2, "all": 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="合并不连续年份或不连续时间段的 GEOS-Chem 样本索引。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="各个 CSV 索引所在目录",
    )
    parser.add_argument(
        "--output-prefix",
        default="sample_index_2015_2018_2022",
        help="输出文件名前缀",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已有输出",
    )
    return parser.parse_args()


def check_output(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"输出已存在：{path}；覆盖请加 --overwrite")


def load_one(index_dir: Path, spec: Dict[str, str]) -> pd.DataFrame:
    path = index_dir / spec["filename"]
    if not path.is_file():
        raise FileNotFoundError(f"索引不存在：{path}")

    table = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(
            f"{path.name} 缺少必要字段：{sorted(missing)}"
        )

    if table.empty:
        raise ValueError(f"{path.name} 没有任何样本")

    # 这些年度/时段索引通常由 --no-split 生成，因此原 split 多为 all。
    # 合并时以本文件中的配置为准。
    table["split"] = spec["split"]
    table["source_period"] = spec["source_period"]
    table["source_index_file"] = spec["filename"]

    # 重新生成不会跨文件重复的临时样本编号。
    table["sample_id"] = [
        f"{spec['split']}_{spec['source_period']}_{i:08d}"
        for i in range(len(table))
    ]

    # 确保时间字段可解析，后面据此排序和检查。
    table["_input_dt"] = pd.to_datetime(
        table["input_time_utc"], errors="raise", utc=True
    )
    table["_target_dt"] = pd.to_datetime(
        table["target_time_utc"], errors="raise", utc=True
    )

    delta_hours = (
        table["_target_dt"] - table["_input_dt"]
    ).dt.total_seconds() / 3600.0

    invalid_lead = table[delta_hours != 1.0]
    if not invalid_lead.empty:
        raise ValueError(
            f"{path.name} 中有 {len(invalid_lead)} 个样本不是严格的 t->t+1"
        )

    return table


def validate_combined(table: pd.DataFrame) -> None:
    pair_columns = [
        "input_file",
        "input_time_index",
        "target_file",
        "target_time_index",
    ]
    duplicate_pairs = table.duplicated(pair_columns, keep=False)
    if duplicate_pairs.any():
        examples = table.loc[
            duplicate_pairs,
            pair_columns + ["split", "source_period"],
        ].head()
        raise ValueError(
            "合并后发现重复样本配对，例如：\n"
            + examples.to_string(index=False)
        )

    # 检查同一个时间戳是否被分配到多个 split。
    # 一个时间可以在同一 split 中作为某个样本的 target、下一个样本的 input，
    # 这是正常的；但不应同时出现在不同 split。
    time_split_rows: List[pd.DataFrame] = []
    for role, col in (
        ("input", "input_time_utc"),
        ("target", "target_time_utc"),
    ):
        temp = table[[col, "split", "source_period"]].copy()
        temp.columns = ["timestamp", "split", "source_period"]
        temp["role"] = role
        time_split_rows.append(temp)

    time_split = pd.concat(time_split_rows, ignore_index=True)
    split_counts = time_split.groupby("timestamp")["split"].nunique()
    leaking_times = split_counts[split_counts > 1]

    if not leaking_times.empty:
        example_times = leaking_times.index[:10]
        examples = time_split[
            time_split["timestamp"].isin(example_times)
        ].sort_values(["timestamp", "split", "role"])
        raise ValueError(
            "发现同一时间戳跨 train/val/test 出现，可能存在数据泄漏：\n"
            + examples.to_string(index=False)
        )


def write_csv(path: Path, table: pd.DataFrame, overwrite: bool) -> None:
    check_output(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(temp, index=False)
    temp.replace(path)


def write_json(path: Path, payload: dict, overwrite: bool) -> None:
    check_output(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def main() -> int:
    args = parse_args()
    index_dir = args.index_dir.resolve()

    tables = [load_one(index_dir, spec) for spec in DEFAULT_SOURCES]
    combined = pd.concat(tables, ignore_index=True)

    validate_combined(combined)

    combined["_split_order"] = combined["split"].map(SPLIT_ORDER).fillna(99)
    combined = combined.sort_values(
        ["_split_order", "_input_dt", "_target_dt"],
        kind="stable",
    ).reset_index(drop=True)

    # 排序完成后重新生成最终全局唯一 sample_id。
    counters = {"train": 0, "val": 0, "test": 0, "all": 0}
    final_ids = []
    for split in combined["split"]:
        index = counters.setdefault(split, 0)
        final_ids.append(f"{split}_{index:08d}")
        counters[split] = index + 1
    combined["sample_id"] = final_ids

    # 内部辅助列不写入最终 CSV。
    output_columns = [
        col for col in combined.columns
        if not col.startswith("_")
    ]
    combined_out = combined[output_columns].copy()

    prefix = args.output_prefix
    main_path = index_dir / f"{prefix}.csv"

    write_csv(main_path, combined_out, args.overwrite)

    split_paths = {}
    split_counts = {}
    for split in ("train", "val", "test"):
        subset = combined_out[combined_out["split"] == split].copy()
        split_path = index_dir / f"{prefix}_{split}.csv"
        write_csv(split_path, subset, args.overwrite)
        split_paths[split] = str(split_path)
        split_counts[split] = int(len(subset))

    source_counts = (
        combined_out.groupby(["split", "source_period"])
        .size()
        .rename("samples")
        .reset_index()
    )

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "index_dir": str(index_dir),
        "main_index": str(main_path),
        "split_indexes": split_paths,
        "total_samples": int(len(combined_out)),
        "samples_by_split": split_counts,
        "samples_by_source_period": source_counts.to_dict(orient="records"),
        "sources": DEFAULT_SOURCES,
        "split_definition": {
            "train": ["2015_full", "2018_01_09"],
            "val": ["2018_10_12"],
            "test": ["2022_full"],
        },
        "notes": [
            "各连续时间段已先独立建立 t->t+1 样本。",
            "2018-09-30 23:00 -> 2018-10-01 00:00 不在任何索引中。",
            "2015、2018、2022 之间不会建立跨年份的错误样本。",
        ],
    }

    summary_path = index_dir / f"{prefix}.summary.json"
    write_json(summary_path, summary, args.overwrite)

    print("\n========== 索引合并完成 ==========")
    print(f"训练样本：{split_counts['train']}")
    print(f"验证样本：{split_counts['val']}")
    print(f"测试样本：{split_counts['test']}")
    print(f"全部样本：{len(combined_out)}")
    print(f"主索引  ：{main_path}")
    print(f"摘要文件：{summary_path}")
    print("\n各来源样本数：")
    print(source_counts.to_string(index=False))
    print("==================================")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

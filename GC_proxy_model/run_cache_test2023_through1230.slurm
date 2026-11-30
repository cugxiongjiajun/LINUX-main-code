#!/bin/bash
#SBATCH --job-name=aec23_cache
#SBATCH --partition=ALL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=slurm-aec23-cache-%j.log

set -euo pipefail

CODE_DIR=/home/jjxiong/code/GC_proxy_model
GC_DATA="${GC_DATA:-/data2/jjxiong/GC/ML_hourly_daily_v1463}"
TEST_ROOT="${TEST_ROOT:-/data2/jjxiong/GC/aec_test2023_v1463}"
GC_NORM="${GC_NORM:-$GC_DATA/meta_train2018_2020_val2021/normalization/normalization_train2018_2020.npz}"
AEC_TRAIN="${AEC_TRAIN:-/data2/jjxiong/GC/memmap_aec532_37lev_train2018_2020_val2021/train}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ -d "$GC_NORM" ]]; then
    GC_NORM="$GC_NORM/normalization_train2018_2020.npz"
fi

SOURCE_INDEX="$TEST_ROOT/meta/index_2023_through1230.csv"
TEST_INDEX="$TEST_ROOT/meta/sample_index_test_through1230.csv"
M3_TEST="$TEST_ROOT/memmap_m3_through1230/test"
AEC_TEST="$TEST_ROOT/memmap_aec532_37lev_through1230/test"
M3_BUILDER=aec_test2023/build_m3_test_cache.py

cd "$CODE_DIR"
for file in "$SOURCE_INDEX" "$GC_NORM" "$M3_BUILDER" 05_geoschem_dataset.py \
    16_build_aec_cache.py "$AEC_TRAIN"/{manifest.json,normalization.json,lev.npy,lat.npy,lon.npy}; do
    if [[ ! -r "$file" || ! -f "$file" ]]; then
        printf '缺少可读文件：%s\n' "$file" >&2
        exit 1
    fi
done

# 避免同一输出目录被多个作业同时写入。
exec 9>"$TEST_ROOT/.cache_through1230.lock"
flock -n 9 || { printf '已有作业在构建此测试缓存。\n' >&2; exit 1; }

printf 'Python: %s\n' "$(command -v "$PYTHON_BIN")"
printf '归一化 NPZ: %s\nAEC 训练侧缓存: %s\n' "$GC_NORM" "$AEC_TRAIN"
df -h "$TEST_ROOT"

"$PYTHON_BIN" -u - "$SOURCE_INDEX" "$TEST_INDEX" "$GC_NORM" "$AEC_TRAIN" "$M3_TEST" <<'PY'
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import sys

import netCDF4
import numpy as np
import torch

source_index, test_index, norm_path, aec_train, m3_test = map(Path, sys.argv[1:])
print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, netCDF4 {netCDF4.__version__}")

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

train_manifest = json.loads((aec_train / "manifest.json").read_text())
if (
    train_manifest.get("status") != "COMPLETE"
    or train_manifest.get("split") != "train"
    or (aec_train / ".INCOMPLETE").exists()
    or train_manifest.get("normalization_sha256") != sha256(aec_train / "normalization.json")
):
    raise ValueError(f"AEC 训练侧缓存或归一化校验失败：{aec_train}")
norm = json.loads((aec_train / "normalization.json").read_text())
if norm.get("levels") != 37 or norm.get("fit_split") != "train":
    raise ValueError("需要原训练集的 37 层 AEC 归一化")

def read_index(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)

fields, rows = read_index(source_index)
if len(rows) != 8735:
    raise ValueError(f"预期 8735 个小时对，实际 {len(rows)}")
start = datetime(2023, 1, 1)
hour = timedelta(hours=1)
for i, row in enumerate(rows):
    expected = start + i * hour
    t0 = datetime.fromisoformat(row["input_time_utc"])
    t1 = datetime.fromisoformat(row["target_time_utc"])
    if t0 != expected or t1 != expected + hour or not row["hemco_file"]:
        raise ValueError(f"小时对或 HEMCO 引用异常：{t0} -> {t1}")
    row["split"] = "test"
    row["sample_id"] = f"test_2023_{i:08d}"

if test_index.exists():
    if read_index(test_index) != (fields, rows):
        raise ValueError(f"已有测试索引与当前输入不一致：{test_index}")
else:
    tmp = test_index.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(test_index)
print(f"test 索引校验通过，共 {len(rows)} 个小时对：{test_index}")

if m3_test.exists() and any(m3_test.iterdir()):
    manifest_path = m3_test / "manifest.json"
    if not manifest_path.exists() or (m3_test / ".INCOMPLETE").exists():
        raise RuntimeError(f"M3 缓存中断：{m3_test}。移走半成品目录后重新提交。")
    manifest = json.loads(manifest_path.read_text())
    source = manifest["source"]
    if (
        manifest.get("status") != "COMPLETE"
        or manifest.get("split") != "test"
        or manifest.get("samples") != len(rows)
        or manifest.get("input_mode_built") != "m3"
        or source.get("index_csv_sha256") != sha256(test_index)
        or source.get("normalization_npz_sha256") != sha256(norm_path)
        or manifest["groups"]["met3d"]["shape"][2] != 37
        or manifest["groups"]["state"]["storage"] != "references_only"
    ):
        raise ValueError(f"已有 M3 缓存与当前索引或归一化不匹配：{m3_test}")
    for name in ("met3d", "met2d", "emission3d", "emission2d"):
        info = manifest["groups"][name]
        array = np.load(m3_test / info["array_file"], mmap_mode="r", allow_pickle=False)
        if list(array.shape) != info["shape"] or array.dtype != np.float32:
            raise ValueError(f"已有 M3 数组不符合清单：{name}")
PY

if [[ -f "$M3_TEST/manifest.json" ]]; then
    printf '复用已完成的 M3 缓存：%s\n' "$M3_TEST"
else
    "$PYTHON_BIN" -u "$M3_BUILDER" \
        --dataset-script ./05_geoschem_dataset.py \
        --index-csv "$TEST_INDEX" \
        --data-dir "$GC_DATA" \
        --normalization-npz "$GC_NORM" \
        --split test \
        --input-mode m3 \
        --output-dir "$M3_TEST"
fi

"$PYTHON_BIN" -u 16_build_aec_cache.py \
    --base-cache "$M3_TEST" \
    --data-dir "$GC_DATA" \
    --output-dir "$AEC_TEST" \
    --train-cache "$AEC_TRAIN" \
    --levels 37 \
    --resume

cmp "$AEC_TRAIN/normalization.json" "$AEC_TEST/normalization.json"
printf '缓存已完成\nM3:  %s\nAEC: %s\n' "$M3_TEST" "$AEC_TEST"
du -sh "$M3_TEST" "$AEC_TEST"

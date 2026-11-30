#!/bin/bash
#SBATCH -J 05
#SBATCH -c 10
#SBATCH -N 1
#SBATCH -p ALL
#SBATCH --mail-type=END
#SBATCH --mail-user=2361657963@qq.com

export GC_DATA=/data2/jjxiong/GC/ML_hourly_daily_v1463
export GC_META="$GC_DATA/meta_train2018_2020_val2021"
export GC_CACHE=/data2/jjxiong/GC/memmap_m3_v1463_train2018_2020_val2021
export GC_NORM="$GC_META/normalization/normalization_train2018_2020.npz"

for SPLIT in train val; do
  python -u 05b_build_memmap_cache.py \
    --dataset-script ./05_geoschem_dataset.py \
    --index-csv "$GC_META/sample_index_${SPLIT}.csv" \
    --data-dir "$GC_DATA" \
    --normalization-npz "$GC_NORM" \
    --split "$SPLIT" \
    --input-mode m3 \
    --output-dir "$GC_CACHE/$SPLIT" || break
done


##python -u 05b_build_memmap_cache.py \
##  --dataset-script ./05_geoschem_dataset.py \
##  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
##  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
##  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
##  --split train \
##  --input-mode m1 \
##  --max-samples 168 \
##  --max-open-files 8 \
##  --flush-every 8 \
##  --log-interval 24 \
##  --output-dir /data2/jjxiong/GC/memmap_cache_test/train \
##  --overwrite

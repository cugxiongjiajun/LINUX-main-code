#!/bin/bash
#SBATCH -J 02
#SBATCH -c 10
#SBATCH -N 1
#SBATCH -p ALL
#SBATCH --mail-type=END
#SBATCH --mail-user=2361657963@qq.com

export GC_DATA=/data2/jjxiong/GC/ML_hourly_daily_v1463
export GC_META="$GC_DATA/meta_train2018_2020_val2021"
export GC_CACHE=/data2/jjxiong/GC/memmap_m3_v1463_train2018_2020_val2021

python -u 02_compute_normalization_stats.py \
  --index-csv "$GC_META/sample_index_train.csv" \
  --data-dir "$GC_DATA" \
  --split train \
  --emission-reference-mode monthly \
  --output-dir "$GC_META/normalization" \
  --output-prefix normalization_train2018_2020

##python -u 02_compute_normalization_stats.py \
##  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
##  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
##  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec
  

#!/bin/bash
#SBATCH -J 16
#SBATCH -c 2
#SBATCH -N 1
#SBATCH -p ALL
#SBATCH --mail-type=END
#SBATCH --mail-user=2361657963@qq.com

##构建训练集
python -u 16_build_aec_cache.py \
  --base-cache /data2/jjxiong/GC/memmap_m3_v1463_train2018_2020_val2021/train \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily_v1463 \
  --output-dir /data2/jjxiong/GC/memmap_aec532_37lev_train2018_2020_val2021/train \
  --levels 37 \
  --resume

##构建验证集
python -u 16_build_aec_cache.py \
  --base-cache /data2/jjxiong/GC/memmap_m3_v1463_train2018_2020_val2021/val \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily_v1463 \
  --output-dir /data2/jjxiong/GC/memmap_aec532_37lev_train2018_2020_val2021/val \
  --train-cache /data2/jjxiong/GC/memmap_aec532_37lev_train2018_2020_val2021/train \
  --levels 37 \
  --resume

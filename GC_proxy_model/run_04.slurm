#!/bin/bash
#SBATCH -J 04
#SBATCH -c 20
#SBATCH -N 1
#SBATCH -p ALL
#SBATCH --mail-type=END
#SBATCH --mail-user=2361657963@qq.com

#python -u 04_evaluate_persistence.py \
#  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20190101_20191230_val.csv \
#  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
#  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
#  --split val \
#  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/persistence/val
  
python -u 04_evaluate_persistence.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20190101_20191230_test.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split test \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/persistence/test

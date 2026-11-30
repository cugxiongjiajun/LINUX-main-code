#!/bin/bash
#SBATCH -J 01
#SBATCH -c 10
#SBATCH -N 1
#SBATCH -p ALL
#SBATCH --mail-type=END
#SBATCH --mail-user=2361657963@qq.com

export GC_DATA=/data2/jjxiong/GC/ML_hourly_daily_v1463
export GC_META="$GC_DATA/meta_train2018_2020_val2021"
export GC_CACHE=/data2/jjxiong/GC/memmap_m3_v1463_train2018_2020_val2021
mkdir -p "$GC_META"

for YEAR in 2018 2019 2020 2021; do
  python 01_build_sample_index.py \
    --data-dir "$GC_DATA" \
    --start "${YEAR}-01-01" \
    --end "${YEAR}-12-31" \
    --no-split \
    --no-split-files \
    --output "$GC_META/index_${YEAR}.csv" || break
done

##python -u 01_build_sample_index.py \
##  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
##  --start 2019-01-01 \
##  --end 2019-12-30 \
##  --train-end 2019-09-30 \
##  --val-end 2019-10-31 \
##  --overwrite
  

#!/bin/bash
#SBATCH -J Resample_GC
#SBATCH -c 2
#SBATCH -N 1
#SBATCH -p ALL
#SBATCH --mail-type=END
#SBATCH --mail-user=2361657963@qq.com

python -u build_geoschem_hourly_daily.py --input-dir /data/jjxiong/GEOS-RUN/daili/2023_daili_2/OutputDir --output-dir /data2/jjxiong/GC/ML_hourly_daily_v1463 --start 2023-12-01 --end 2023-12-31 --hemco-mode separate

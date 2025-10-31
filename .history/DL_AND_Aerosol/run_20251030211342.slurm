#!/bin/bash
#SBATCH -J py
#SBATCH -c 30
#SBATCH -N 1
#SBATCH -p ALL
#SBATCH --mail-type=END
#SBATCH --mail-user=2361657963@qq.com
python Resample_GC_morelayer_parallel.py

#!/bin/bash
#SBATCH -J py
#SBATCH -c 10
#SBATCH -N 1
#SBATCH -p ALL
#SBATCH --mail-type=END
#SBATCH --mail-user=2361657963@qq.com
python TF-GC-dataset_v2_GC.py

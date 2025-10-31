#!/bin/bash
#SBATCH -J py
#SBATCH -c 2
#SBATCH -N 1
#SBATCH -p ALL
#SBATCH --mail-type=END
#SBATCH --mail-user=2361657963@qq.com
python CAL_L2_AP_4.51.py

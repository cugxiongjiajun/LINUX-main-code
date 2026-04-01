#!/bin/bash
#SBATCH -J 2018
#SBATCH -c 4
#SBATCH -N 1
#SBATCH -p ALL
#SBATCH --mail-type=END
#SBATCH --mail-user=2361657963@qq.com
python TF-GC-dataset_v7_1_GC_multirun .py

import os
import pygrib
import numpy as np
from pathlib import Path

# 配置路径
input_dir = "/data2/jjxiong/PALM/data/wuhan_mete/2020postvar"  # 输入文件夹路径
output_dir = "/data2/jjxiong/PALM/data/wuhan_mete/2020postvar_sp"  # 输出文件夹路径
os.makedirs(output_dir, exist_ok=True)  # 自动创建输出目录

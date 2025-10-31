import os
import glob
from netCDF4 import Dataset
import numpy as np

# 指定文件夹路径
folder_path = '/data3/jjxiong/WRF-Chem/WPS/WPS_PALM_WUHAN_POST'

# 查找所有 met_em 开头的 nc 文件
files = glob.glob(os.path.join(folder_path, 'met_em*.nc'))

for file in files:
    # 打开 NetCDF 文件
    nc = Dataset(file, 'r+')
    
    # 检查是否包含 PSFC 变量
    if 'PSFC' in nc.variables:
        psfc = nc.variables['PSFC']
        # 将 PSFC 乘以 100
        psfc[:] = psfc[:] * 100
        print(f"Processed {file}: PSFC updated successfully.")
    else:
        print(f"Skipping {file}: PSFC variable not found.")
    
    # 关闭文件
    nc.close()
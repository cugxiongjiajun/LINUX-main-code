import os
import glob
from netCDF4 import Dataset
import numpy as np

# 指定原文件夹路径
folder_path = '/data3/jjxiong/WRF-Chem/WPS/WPS_PALM_WUHAN_POST2'

# 指定新文件保存路径
new_folder = '/data3/jjxiong/WRF-Chem/WRF-4.5.2/run_palm_wuhan_post2'

# 确保新文件夹存在，如果不存在则创建
os.makedirs(new_folder, exist_ok=True)

# 查找所有 met_em 开头的 nc 文件
files = glob.glob(os.path.join(folder_path, 'met_em*.nc'))

for file in files:
    # 打开原 NetCDF 文件
    nc = Dataset(file, 'r')
    
    # 新文件的完整路径
    new_file = os.path.join(new_folder, os.path.basename(file))
    
    # 创建新 NetCDF 文件
    new_nc = Dataset(new_file, 'w')
    
    # 复制全局属性
    for attr_name in nc.ncattrs():
        setattr(new_nc, attr_name, getattr(nc, attr_name))
    print(f"Global attributes copied from {file} to {new_file}")
    
    # 复制原文件的维度
    for dim_name, dim in nc.dimensions.items():
        new_nc.createDimension(dim_name, len(dim) if not dim.isunlimited() else None)
    
    # 复制原文件的变量及其属性
    for var_name in nc.variables:
        var = nc.variables[var_name]
        new_var = new_nc.createVariable(var_name, var.dtype, var.dimensions)
        
        # 复制变量的属性
        for attr_name in var.ncattrs():
            setattr(new_var, attr_name, getattr(var, attr_name))
        
        # 检查是否为 PSFC 变量并进行处理
        if var_name == 'PSFC':
            new_var[:] = var[:] * 100
            print(f"Processed {file}: PSFC updated successfully.")
        else:
            new_var[:] = var[:]
    
    # 关闭文件
    nc.close()
    new_nc.close()

print(f"All processed files have been saved to {new_folder}")
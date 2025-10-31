import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.cm import ScalarMappable

# 读取数据
f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version/JOBS/chem_wuhan1_5/OUTPUT/chem_wuhan1_5_3d.000.nc')
x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version/JOBS/chem_wuhan1_5/INPUT/chem_wuhan1_5_static')
T_HGT = f_s.variables["zt"][:]
HGT_ground = ((T_HGT // 10) + (T_HGT % 10 > 5)) * 10 + 5
HGT_id = np.searchsorted(zu_3d, HGT_ground)

# 生成网格索引
i, j = np.meshgrid(np.arange(500), np.arange(500))

# 循环处理每个小时
for hour in range(0, 25):
    # 获取 PM2.5 数据
    kc_PM25 = f.variables["kc_PM25"][hour, :, :, :] * 1e9  # 形状为 (52, 500, 500)
    
    # 使用 HGT_id 提取对应高度层的值
    # HGT_id 的形状是 (500, 500)，对应每个网格点的高度层索引
    PM25 = kc_PM25[HGT_id, i, j]
    
    # 验证形状
    print(PM25.shape)  # 输出应为 (500, 500)
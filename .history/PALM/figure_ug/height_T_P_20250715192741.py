# ------------------------------------

# @ project     :PALM-chem-species
# @ Author      :JJXiong
# @ EndTime     :2025/3/6
# @ Email       :2361657963@qq.com

# ------------------------------------

import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.cm import ScalarMappable

# ------------------------------------

#mpl.rcParams["font.family"] = 'Arial'  #默认字体类型
#mpl.rcParams["mathtext.fontset"] = 'cm' #数学文字字体
#mpl.rcParams["font.size"] = 12   #字体大小
#mpl.rcParams["axes.linewidth"] = 1   #轴线边框粗细（默认的太粗了）

# 读取数据
f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test4/OUTPUT/chem_wuhan2_test4_3d.000.nc')
x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test4/INPUT/chem_wuhan2_test4_static')
T_HGT = f_s.variables["zt"][:]
# 修改HGT_ground的计算方式

HGT_id = np.searchsorted(zu_3d, T_HGT)

# 生成网格索引
j, i = np.meshgrid(np.arange(500), np.arange(500))

T0 = f.variables["ta"][:]
P0 = f.variables["p"][:]

#O3
# 循环处理每个小时 
for hour in range(0, 24):
    minute = hour * 60
    print(hour)
    T_TMP = f.variables["ta"][:][hour,:,:,:]
    P_TMP = f.variables["p"][:][hour,:,:,:]

    T = T_TMP[HGT_id, i, j]
    P = P_TMP[HGT_id, i, j]

    
    fig, ax = plt.subplots(figsize=(10, 8))
    norm = plt.Normalize(vmin=np.min(P0), vmax=np.max(P0))
    sm = ScalarMappable(cmap='rainbow', norm=norm)
    sm.set_array([])
    cax = ax.imshow(P,origin="lower", cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
    fig.colorbar(sm, ax=ax, orientation='vertical', label='P(Pa)')

    plt.xlabel('X Coordinate (m)')
    plt.ylabel('Y Coordinate (m)')
    plt.title(f'P (BJ:2023-01-05-ground-9:{minute}:00)')
    plt.xlim(0, 10 * (500 - 1))
    plt.ylim(0, 10 * (500 - 1))

    plt.savefig(f'/home/jjxiong/figure/PALM/P_ground_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')






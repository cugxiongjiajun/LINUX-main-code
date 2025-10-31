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
f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test/OUTPUT/chem_wuhan2_test_3d.000.nc')
x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test/INPUT/chem_wuhan2_test_static')
T_HGT = f_s.variables["zt"][:]
# 修改HGT_ground的计算方式

HGT_id = np.searchsorted(zu_3d, T_HGT)

# 生成网格索引
i, j = np.meshgrid(np.arange(500), np.arange(500))

hour = 1
minute = hour * 60
print(hour)
# 获取 O3 数据
kc_NO2_ppm = f.variables["kc_NO2"][:][hour,:,:,:]
T_TMP = f.variables["ta"][:][hour,:,:,:]

# 使用 HGT_id 提取对应高度层的值
# HGT_id 的形状是 (500, 500)，对应每个网格点的高度层索引
kc_NO2 = kc_NO2_ppm[HGT_id, i, j]
T = T_TMP[HGT_id, i, j]
NO2 = (46/22.4)*(273.15/(273.15+T))*kc_NO2*1000

print(np.min(NO2))
print(np.max(NO2))

fig, ax = plt.subplots(figsize=(10, 8))
norm = plt.Normalize(vmin=np.min(NO2), vmax=np.max(NO2))
sm = ScalarMappable(cmap='rainbow', norm=norm)
sm.set_array([])
cax = ax.imshow(NO2.T, cmap="rainbow",origin="lower", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
fig.colorbar(sm, ax=ax, orientation='vertical', label='NO2(ug/m3)')
plt.xlabel('X Coordinate (m)')
plt.ylabel('Y Coordinate (m)')
plt.title(f'NO2 (BJ:2023-01-05-ground-9:{minute}:00)')
plt.xlim(0, 10 * (500 - 1))
plt.ylim(0, 10 * (500 - 1))
plt.show()

##O3
## 循环处理每个小时 
#for hour in range(0, 73):
#    minute = hour * 60
#    print(hour)
#    # 获取 O3 数据
#    kc_O3_ppm = f.variables["kc_O3"][:][hour,:,:,:]
#    T_TMP = f.variables["ta"][:][hour,:,:,:]
#    
#    # 使用 HGT_id 提取对应高度层的值
#    # HGT_id 的形状是 (500, 500)，对应每个网格点的高度层索引
#    kc_O3 = kc_O3_ppm[HGT_id, i, j]
#    T = T_TMP[HGT_id, i, j]
#
#    O3 = (48/22.4)*(273.15/(273.15+T))*kc_O3*1000
#    
#    print(np.min(O3))
#    print(np.max(O3))
#    
#    fig, ax = plt.subplots(figsize=(10, 8))
#    norm = plt.Normalize(vmin=np.min(O3), vmax=np.max(O3))
#    sm = ScalarMappable(cmap='rainbow', norm=norm)
#    sm.set_array([])
#    cax = ax.imshow(O3.T,origin="lower", cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
#    fig.colorbar(sm, ax=ax, orientation='vertical', label='O3(ug/m3)')
#
#    plt.xlabel('X Coordinate (m)')
#    plt.ylabel('Y Coordinate (m)')
#    plt.title(f'O3 (BJ:2023-01-05-ground-9:{minute}:00)')
#    plt.xlim(0, 10 * (500 - 1))
#    plt.ylim(0, 10 * (500 - 1))
#
#    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan2_2/O3_unify/ground_10m_down/O3_ground_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')
#
#
##NO2
#for hour in range(0, 73):
#    minute = hour * 60
#    print(hour)
#    # 获取 O3 数据
#    kc_NO2_ppm = f.variables["kc_NO2"][:][hour,:,:,:]
#    T_TMP = f.variables["ta"][:][hour,:,:,:]
#    
#    # 使用 HGT_id 提取对应高度层的值
#    # HGT_id 的形状是 (500, 500)，对应每个网格点的高度层索引
#    kc_NO2 = kc_NO2_ppm[HGT_id, i, j]
#    T = T_TMP[HGT_id, i, j]
#
#    NO2 = (46/22.4)*(273.15/(273.15+T))*kc_NO2*1000
#    
#    print(np.min(NO2))
#    print(np.max(NO2))
#    
#    fig, ax = plt.subplots(figsize=(10, 8))
#    norm = plt.Normalize(vmin=np.min(NO2), vmax=np.max(NO2))
#    sm = ScalarMappable(cmap='rainbow', norm=norm)
#    sm.set_array([])
#    cax = ax.imshow(NO2.T, cmap="rainbow",origin="lower", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
#    fig.colorbar(sm, ax=ax, orientation='vertical', label='NO2(ug/m3)')
#
#    plt.xlabel('X Coordinate (m)')
#    plt.ylabel('Y Coordinate (m)')
#    plt.title(f'NO2 (BJ:2023-01-05-ground-9:{minute}:00)')
#    plt.xlim(0, 10 * (500 - 1))
#    plt.ylim(0, 10 * (500 - 1))
#
#    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan2_2/NO2_unify/ground_10m_down/NO2_ground_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')
##
##
###NO
#for hour in range(0, 73):
#    minute = hour * 60
#    print(hour)
#    # 获取 O3 数据
#    kc_NO_ppm = f.variables["kc_NO"][:][hour,:,:,:]
#    T_TMP = f.variables["ta"][:][hour,:,:,:]
#    
#    # 使用 HGT_id 提取对应高度层的值
#    # HGT_id 的形状是 (500, 500)，对应每个网格点的高度层索引
#    kc_NO = kc_NO_ppm[HGT_id, i, j]
#    T = T_TMP[HGT_id, i, j]
#
#    NO = (30/22.4)*(273.15/(273.15+T))*kc_NO*1000
#    
#    print(np.min(NO))
#    print(np.max(NO))
#    
#    fig, ax = plt.subplots(figsize=(10, 8))
#    norm = plt.Normalize(vmin=np.min(NO), vmax=np.max(NO))
#    sm = ScalarMappable(cmap='rainbow', norm=norm)
#    sm.set_array([])
#    cax = ax.imshow(NO.T, origin="lower",cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
#    fig.colorbar(sm, ax=ax, orientation='vertical', label='NO(ug/m3)')
#
#    plt.xlabel('X Coordinate (m)')
#    plt.ylabel('Y Coordinate (m)')
#    plt.title(f'NO (BJ:2023-01-05-ground-9:{minute}:00)')
#    plt.xlim(0, 10 * (500 - 1))
#    plt.ylim(0, 10 * (500 - 1))
#
#    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan2_2/NO_unify/ground_10m_down/NO_ground_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')
#
#
##PM10
## 循环处理每个小时
#for hour in range(0, 25):
#    minute = hour * 60
#    # 获取 PM2.5 数据
#    kc_PM10 = f.variables["kc_PM10"][hour, :, :, :] * 1e9  # 形状为 (52, 500, 500)
#    
#    # 使用 HGT_id 提取对应高度层的值
#    # HGT_id 的形状是 (500, 500)，对应每个网格点的高度层索引
#    PM10 = kc_PM10[HGT_id, i, j]
#    print(np.min(PM10))
#    print(np.max(PM10))
#    
#    fig, ax = plt.subplots(figsize=(10, 8))
#    norm = plt.Normalize(vmin=np.min(PM10), vmax=np.max(PM10))
#    sm = ScalarMappable(cmap='rainbow', norm=norm)
#    sm.set_array([])
#    cax = ax.imshow(PM10, cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
#    fig.colorbar(sm, ax=ax, orientation='vertical', label='PM10(ug/m3)')
#
#    plt.xlabel('X Coordinate (m)')
#    plt.ylabel('Y Coordinate (m)')
#    plt.title(f'PM10 (BJ:2023-01-05-ground-9:{minute}:00)')
#    plt.xlim(0, 10 * (500 - 1))
#    plt.ylim(0, 10 * (500 - 1))
#
#    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan1_4/PM10_unify_ERA5/ground_10m_down/PM10_ground_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')






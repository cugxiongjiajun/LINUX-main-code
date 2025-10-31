import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt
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
# 修改HGT_ground的计算方式
HGT_ground = (T_HGT // 10) * 10 + 5
mask = (T_HGT % 10 >= 5)
HGT_ground[mask] += 10

HGT_id = np.searchsorted(zu_3d, HGT_ground)

# 生成网格索引
i, j = np.meshgrid(np.arange(500), np.arange(500))

# 循环处理每个小时
for hour in range(0, 25):
    minute = hour * 60
    # 获取 PM2.5 数据
    kc_PM25 = f.variables["kc_PM25"][hour, :, :, :] * 1e9  # 形状为 (52, 500, 500)
    
    # 使用 HGT_id 提取对应高度层的值
    # HGT_id 的形状是 (500, 500)，对应每个网格点的高度层索引
    PM25 = kc_PM25[HGT_id, i, j]
    print(np.min(PM25))
    print(np.max(PM25))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    norm = plt.Normalize(vmin=np.min(PM25), vmax=np.max(PM25))
    sm = ScalarMappable(cmap='rainbow', norm=norm)
    sm.set_array([])
    cax = ax.imshow(PM25, cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
    fig.colorbar(sm, ax=ax, orientation='vertical', label='PM25(ug/m3)')

    plt.xlabel('X Coordinate (m)')
    plt.ylabel('Y Coordinate (m)')
    plt.title(f'PM25 (BJ:2023-01-05-ground-9:{minute}:00)')
    plt.xlim(0, 10 * (500 - 1))
    plt.ylim(0, 10 * (500 - 1))

    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan1_5/PM25_unify/ground_10m_down/PM25_ground_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')

#PM10
for hour in range(0, 25):
    minute = hour * 60
    # 获取 PM2.5 数据
    kc_PM10 = f.variables["kc_PM10"][hour, :, :, :] * 1e9  # 形状为 (52, 500, 500)
    
    # 使用 HGT_id 提取对应高度层的值
    # HGT_id 的形状是 (500, 500)，对应每个网格点的高度层索引
    PM10 = kc_PM10[HGT_id, i, j]
    print(np.min(PM10))
    print(np.max(PM10))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    norm = plt.Normalize(vmin=np.min(PM10), vmax=np.max(PM10))
    sm = ScalarMappable(cmap='rainbow', norm=norm)
    sm.set_array([])
    cax = ax.imshow(PM10, cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
    fig.colorbar(sm, ax=ax, orientation='vertical', label='PM10(ug/m3)')

    plt.xlabel('X Coordinate (m)')
    plt.ylabel('Y Coordinate (m)')
    plt.title(f'PM10 (BJ:2023-01-05-ground-9:{minute}:00)')
    plt.xlim(0, 10 * (500 - 1))
    plt.ylim(0, 10 * (500 - 1))

    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan1_5/PM10_unify/ground_10m_down/PM10_ground_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')






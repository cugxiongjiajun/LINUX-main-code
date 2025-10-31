import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from cartopy import crs as ccrs
from cartopy.feature import COASTLINE
from cartopy.mpl.gridliner import LongitudeFormatter, LatitudeFormatter
from wrf import getvar, to_np, ALL_TIMES

# 加载数据
data = nc.Dataset('/data3/jjxiong/WRF-Chem/WRF-4.1.2/run-ningbonoxnew1-8/wrfout_d02_2024-11-18_00:00:00')

# 提取臭氧浓度（O3）
hour = 0#
o3 = to_np(getvar(data, "o3", timeidx=ALL_TIMES, method="cat"))[ 0, :, :]
lat = to_np(getvar(data, "lat"))
lon = to_np(getvar(data, "lon"))
T2m = np.array(data['T2'][hour,:,:])
PB = np.array(data['PB'][hour,0,:,:])
o3 = o3 * (48 / 22.4) * (273 / (273 + T2m)) * (PB / 101325) * 1000

# 示例经纬度数据（请根据实际数据检查您的坐标）
#lat = np.linspace(26, 33, 155)
#lon = np.linspace(118, 125, 135)

# 确定颜色条的最小值和最大值
vmin = np.min(o3)
vmax = np.max(o3)


# 定义颜色映射（对正负值进行对称处理）

colors = [(0, 'white'), (1, 'blue')]
cmap_custom = LinearSegmentedColormap.from_list('custom_diverging', colors)

# 创建绘图
fig, ax = plt.subplots(figsize=(10, 8), dpi=150, subplot_kw={'projection': ccrs.PlateCarree()})

# 使用 pcolormesh 绘图
mesh = ax.pcolormesh(lon, lat, o3, cmap=cmap_custom, shading='auto')

# 添加颜色条
cbar = fig.colorbar(mesh, ax=ax, orientation='vertical')
cbar.set_label('O3 (ug/m3)', fontsize=14)
cbar.set_ticks(np.linspace(vmin, vmax, num=6))
cbar.set_ticklabels([f'{tick:.2f}' for tick in np.linspace(vmin, vmax, num=6)], fontsize=12)

HOUR_BJ = hour + 8 -24
# 设置坐标轴标签和标题
ax.set_xlabel('Longitude (degrees_east)', fontsize=14)
ax.set_ylabel('Latitude (degrees_north)', fontsize=14)
#ax.set_title(F'2024-11-17-{HOUR_BJ}(BJ)-O3')
ax.set_title(F'2024-11-21-08(BJ)-O3')

# 设置地图范围和特征
ax.set_extent([118, 126, 26, 34], crs=ccrs.PlateCarree())
ax.add_feature(COASTLINE, edgecolor='black')

# 设置网格和坐标格式化
ax.set_xticks(np.arange(118, 126, 1))
ax.set_yticks(np.arange(26, 34, 1))
ax.xaxis.set_major_formatter(LongitudeFormatter())
ax.yaxis.set_major_formatter(LatitudeFormatter())

# 显示图形
plt.show()
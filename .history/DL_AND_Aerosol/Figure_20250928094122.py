import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap
import netCDF4 as nc

# 假设数据
CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
f = nc.Dataset(CALIOP_PATH + f'resample-caliop-20190101-D' + '.nc')
EC = f.variables["EC"][:]
lon = f.variables["lon"][:]
lat = f.variables["lat"][:]
CALIOP_Hour = f.variables["Hour"][:]

# 1. 判断是否全为 NaN
mask_all_nan = np.all(np.isnan(EC), axis=-1)  # shape (33, 31)

# 2. 构造颜色矩阵 (33, 31)
# 浅灰色: [0.8,0.8,0.8], 红色: [1,0,0]
colors = np.zeros((*mask_all_nan.shape, 3))  # RGB
colors[mask_all_nan] = [0.8, 0.8, 0.8]  # 全NaN → 浅灰
colors[~mask_all_nan] = [1.0, 0.0, 0.0]  # 有数据 → 红色

# 3. 画图
fig = plt.figure(figsize=(8, 6))
ax = plt.axes(projection=ccrs.PlateCarree())

# 用 pcolormesh 画格子
mesh = ax.pcolormesh(lon, lat, mask_all_nan, facecolors=colors, shading='auto')

# 添加海陆分界线
ax.coastlines(resolution='10m', color='black', linewidth=1)
ax.add_feature(cfeature.BORDERS, linewidth=0.5)

# 设置标题
plt.title("格点图：全NaN=浅灰，有数据=红色", fontsize=12)

plt.show()
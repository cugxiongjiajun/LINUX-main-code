import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap
import netCDF4 as nc

def count_unique_values(cell):
    """计算单个单元格中的独特值个数"""
    if cell == '' or cell is None:
        return 0
    # 将字符串按逗号分割，转换为数字，然后计算独特值个数
    values = cell.split(',')
    # 过滤空字符串并转换为整数
    numeric_values = [int(x) for x in values if x.strip() != '']
    return len(set(numeric_values))

# 假设数据
CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
f = nc.Dataset(CALIOP_PATH + f'resample-caliop-20190101-D' + '.nc')
EC = f.variables["EC"][:]
lon = f.variables["lon"][:]
lat = f.variables["lat"][:]
CALIOP_Hour = f.variables["Hour"][:]
# 向量化函数
vectorized_count = np.vectorize(count_unique_values)
# 应用函数
unique_hour_num = vectorized_count(CALIOP_Hour)

## 0 = 全NaN, 1 = 有数据
data_mask = (~np.all(np.isnan(EC), axis=-1)).astype(int)  # shape (33, 31)
data_hour = (~np.all(np.iszero(unique_hour_num))).astype(int) 

# 自定义 colormap: 0 → 灰色, 1 → 红色
cmap = ListedColormap(["lightgray", "red"])

fig = plt.figure(figsize=(8, 6))
ax = plt.axes(projection=ccrs.PlateCarree())

# 绘制格点
mesh = ax.pcolormesh(lon, lat, data_hour, cmap=cmap, shading="auto")

# 添加海岸线和边界
ax.coastlines(resolution='10m', color='black', linewidth=1)
ax.add_feature(cfeature.BORDERS, linewidth=0.5)

plt.title("格点图：全NaN=浅灰，有数据=红色", fontsize=12)
plt.show()
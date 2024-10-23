import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap

# 示例数据
# 创建经纬度和对应的 AOD 值
lon = np.random.uniform(-180, 180, 100)  # 随机生成经度
lat = np.random.uniform(-90, 90, 100)    # 随机生成纬度
aod_values = np.random.rand(100)          # 随机生成 AOD 值

# 创建地图
plt.figure(figsize=(12, 8))
m = Basemap(projection='cyl', resolution='l',
            llcrnrlat=-60, urcrnrlat=90,
            llcrnrlon=-180, urcrnrlon=180)

m.drawcoastlines()
m.drawcountries()
m.drawmapboundary(fill_color='aqua')
m.fillcontinents(color='lightgreen', lake_color='aqua')

# 将经纬度转换为地图投影坐标
x, y = m(lon, lat)

# 使用散点图绘制 AOD 值
scatter = m.scatter(x, y, c=aod_values, cmap='viridis', marker='o', edgecolor='k', s=100)

# 添加颜色条
plt.colorbar(scatter, label='AOD Value')

# 添加标题
plt.title('AOD Distribution on Map')

# 显示地图
plt.show()
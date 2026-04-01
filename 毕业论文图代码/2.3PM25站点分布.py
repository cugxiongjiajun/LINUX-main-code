import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ================= 1. 基础配置 =================
# 设置全局字体
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['font.size'] = 12

# 读取Excel文件
df = pd.read_excel('/home/jjxiong/code/WRF-Chem/filtered_stations.xlsx')

# 筛选指定范围内的站点
mask = (df['lon'] >= 114) & (df['lon'] <= 119) & (df['lat'] >= 36) & (df['lat'] <= 41)
filtered_df = df[mask]

# 创建地图
plt.figure(figsize=(12, 8))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent([114, 119, 36, 41], crs=ccrs.PlateCarree())

# 添加地理特征
ax.add_feature(cfeature.LAND.with_scale('10m'), facecolor='#e5d8b0')  # 浅棕色陆地
ax.add_feature(cfeature.OCEAN.with_scale('10m'), facecolor='#a3ccff')  # 浅蓝色海洋
ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=0.8)
ax.add_feature(cfeature.BORDERS.with_scale('10m'), linestyle=':', linewidth=0.5)
ax.add_feature(cfeature.LAKES.with_scale('10m'), alpha=0.5, facecolor='#a3ccff')
ax.add_feature(cfeature.RIVERS.with_scale('10m'), linewidth=0.5, edgecolor='#444444')

# 绘制站点
scatter = ax.scatter(
    filtered_df['lon'],
    filtered_df['lat'],
    color='red',
    marker='^',
    s=40,
    edgecolor='black',
    transform=ccrs.PlateCarree(),
    label='地面站点'
)

# 添加网格和标注
gl = ax.gridlines(
    draw_labels=True,
    linewidth=0.6,
    color='gray',
    alpha=0.5,
    linestyle='--'
)
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': 10}
gl.ylabel_style = {'size': 10}

plt.legend(loc='upper right')
#plt.title('Station Distribution in Region [114°E-119°E, 36°N-41°N]', fontsize=14, pad=20)
plt.savefig('/home/jjxiong/figure/Graduation_thesis/station_distribution.png', dpi=300, bbox_inches='tight')
#plt.show()
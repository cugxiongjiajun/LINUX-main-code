import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import numpy as np

# ================= 1. 基础配置 =================
# 设置全局字体
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['font.size'] = 12

# 研究范围
domain_extent = [70, 150, 0, 60]

# 定义区域 (Region)
regions = {
    "NCP":        [115.0, 120.0, 36.0, 42.0],
    "Taklamakan": [80.0,  87.5,  38.0, 42.0],
    "IGP":        [77.5,  85.0,  26.0, 30.0],
    "Indochina":  [97.5,  105.0, 16.0, 22.0],
    "Tibet":    [85.0,  92.5,  32.0, 36.0],
    "W. Pacific": [130.0, 145.0, 16.0, 24.0],
}

# 站点配置
sites = {
    'Taklamakan (Dust)': {'lat': 38.0, 'lon': 83.0,  'offset': (0, -2.5)}, 
    'Kanpur':            {'lat': 26.5, 'lon': 80.2,  'offset': (0, -2.8)}, 
    'Nong Khai':         {'lat': 17.9, 'lon': 102.7, 'offset': (0, -2.5)} 
}

# ================= 2. 绘图初始化 =================
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
ax.set_extent(domain_extent, crs=ccrs.PlateCarree())

# ================= 3. 地图底图美化 =================
# 3.1 基础填充
ax.add_feature(cfeature.LAND, facecolor='#F5F5F5', zorder=0) 
ax.add_feature(cfeature.OCEAN, facecolor='#EBF4FA', zorder=0)

# 1. 绘制海岸线
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='#333333', zorder=11)

# 加载本地 Shapefile 国界线
shp_path = '/home/jjxiong/world/world.shp'
try:
    reader = shpreader.Reader(shp_path)
    shape_feature = cfeature.ShapelyFeature(reader.geometries(), ccrs.PlateCarree())
    ax.add_feature(shape_feature, facecolor='none', edgecolor='#B0B0B0', linewidth=0.4, zorder=10)
    print("✅ 成功加载本地 Shapefile 国界线")
except Exception as e:
    print(f"⚠️ 加载 Shapefile 失败: {e}")
    ax.add_feature(cfeature.BORDERS, linestyle='-', linewidth=0.5, edgecolor='#A0A0A0', zorder=9)

# 经纬度网格
gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5, color='gray', linewidth=0.5, zorder=11)
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': 11, 'color': 'black'}
gl.ylabel_style = {'size': 11, 'color': 'black'}

# ================= 4. 绘制区域框 (Regions) =================
cmap = plt.get_cmap('Set2')
colors = cmap.colors 

for i, (name, extent) in enumerate(regions.items()):
    lon_min, lon_max, lat_min, lat_max = extent
    width = lon_max - lon_min
    height = lat_max - lat_min
    color = colors[i % len(colors)]
    
    rect = mpatches.Rectangle(xy=(lon_min, lat_min), width=width, height=height,
                              facecolor=color, alpha=0.4, 
                              edgecolor=color, linewidth=2, linestyle='-',
                              transform=ccrs.PlateCarree(), zorder=5)
    ax.add_patch(rect)
    
    ax.text(lon_min + width/2, lat_max + 0.8, name, 
            transform=ccrs.PlateCarree(), ha='center', va='bottom', 
            fontsize=11, fontweight='bold', color='#333333', zorder=12,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1.5, boxstyle='round,pad=0.2'))

# ================= 5. 绘制剖面线 (Cross-sections) =================

# --- 第一条剖面线 (38°N, 全域) ---
line_lat1 = 38.0
line_color1 = '#00008B' # 深蓝色 (DarkBlue)

ax.plot([70, 150], [line_lat1, line_lat1], 
        color=line_color1, linewidth=2.5, linestyle='--', 
        transform=ccrs.PlateCarree(), zorder=15)

ax.text(149, line_lat1 + 0.5, '38°N Profile', 
        color=line_color1, fontweight='bold', fontsize=10, ha='right', 
        transform=ccrs.PlateCarree(), zorder=16)

# --- [新增] 第二条剖面线 (40°N, 120E-150E) ---
line_lat2 = 40.0
line_lon_start = 120.0
line_lon_end = 150.0
line_color2 = '#006400' # 深绿色 (DarkGreen)，以便区分

ax.plot([line_lon_start, line_lon_end], [line_lat2, line_lat2], 
        color=line_color2, linewidth=2.5, linestyle='--', 
        transform=ccrs.PlateCarree(), zorder=15)

# 添加文字标签 (放在线条最右端上方)
ax.text(line_lon_end - 1, line_lat2 + 0.5, '40°N Profile', 
        color=line_color2, fontweight='bold', fontsize=10, ha='right', 
        transform=ccrs.PlateCarree(), zorder=16)


# ================= 6. 绘制站点 (Sites) =================
for name, info in sites.items():
    lat = info['lat']
    lon = info['lon']
    ox, oy = info['offset'] 
    
    ax.scatter(lon, lat, s=200, c='red', marker='*', edgecolors='black', linewidth=0.8, 
               transform=ccrs.PlateCarree(), zorder=20)
    
    ax.text(lon + ox, lat + oy, name, 
            transform=ccrs.PlateCarree(), ha='center', va='center',
            fontsize=11, fontweight='bold', color='darkred', zorder=21,
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=0.5))

# ================= 7. 图例与标题 =================
# 站点图例
site_legend = mlines.Line2D([], [], color='white', marker='*', markerfacecolor='red', 
                            markeredgecolor='black', markersize=12, label='AERONET / Study Site')

# 38N 剖面图例
line_legend1 = mlines.Line2D([], [], color=line_color1, linewidth=2.5, linestyle='--', 
                            label='38°N Cross-section')

# [新增] 40N 剖面图例
line_legend2 = mlines.Line2D([], [], color=line_color2, linewidth=2.5, linestyle='--', 
                            label='40°N Cross-section')

# 合并图例
plt.legend(handles=[site_legend, line_legend1, line_legend2], loc='lower right', 
           frameon=True, fancybox=False, edgecolor='gray', fontsize=10, shadow=False)

# 保存图片
save_path = "/home/jjxiong/figure/DL/Study_Regions_Sites_Two_Transects.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"✅ 更新后的图已保存至: {save_path}")

plt.show()
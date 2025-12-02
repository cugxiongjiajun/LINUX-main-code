import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np

# --- 1. 读取数据 ---
file_path = 'TF-GC-outputdata-EC-20180115-v19.nc'
# 如果在服务器上运行，可以直接使用绝对路径：
# file_path = '/data2/jjxiong/TF_GC_outputdata/resample/exp2/TF-GC-outputdata-EC-20180115-v19.nc'

try:
    ds = nc.Dataset(file_path)
    # 根据ncdump，lon和lat是二维数组 lon(lon, lat)，但在规则网格下我们只需要一维向量来画图
    # 假设经纬度是规则排列的
    lon_vals = np.arange(70, 150 + 2.5, 2.5) # 0-32 (33个)
    lat_vals = np.arange(0, 60 + 2, 2)       # 0-30 (31个)
    
    # 或者直接从文件读（推荐，更保险）
    # lon_vals = ds.variables['lon'][:, 0] 
    # lat_vals = ds.variables['lat'][0, :] 
    
    print("数据读取成功")
except Exception as e:
    print(f"读取文件失败，使用模拟坐标演示: {e}")
    lon_vals = np.arange(70, 150 + 2.5, 2.5)
    lat_vals = np.arange(0, 60 + 2, 2)

# --- 2. 定义关键点索引和名称 ---
points = {
    "NCP (Huabei)": (18, 19),    # (Lon_idx, Lat_idx)
    "Taklamakan":   (5, 20),
    "India (IGP)":  (5, 13),
    "Tibet":        (8, 17),
    "W. Pacific":   (26, 10),
    "Indochina":    (12, 10)
}

# --- 3. 绘图 ---
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

# 设置地图范围 (稍微留一点边距)
ax.set_extent([65, 155, -5, 65], crs=ccrs.PlateCarree())

# 添加地图要素
ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5)
ax.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.3)
ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.3)

# 绘制网格线
gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)
gl.top_labels = False
gl.right_labels = False
gl.xlocator = mticker.FixedLocator(np.arange(70, 160, 10))
gl.ylocator = mticker.FixedLocator(np.arange(0, 70, 10))

# --- 4. 标注点 ---
# 这里的逻辑是：通过索引找到经纬度，画在图上
print("-" * 30)
print(f"{'Site':<15} {'Lon Idx':<10} {'Lat Idx':<10} {'Lon':<8} {'Lat':<8}")
print("-" * 30)

colors = ['red', 'orange', 'purple', 'blue', 'cyan', 'green']

for i, (name, (ix, iy)) in enumerate(points.items()):
    # 获取对应的经纬度数值
    # 注意：务必确保索引没有越界
    if ix < len(lon_vals) and iy < len(lat_vals):
        x_coord = lon_vals[ix]
        y_coord = lat_vals[iy]
        
        # 打印核对
        print(f"{name:<15} {ix:<10} {iy:<10} {x_coord:<8.1f} {y_coord:<8.1f}")

        # 画点
        ax.plot(x_coord, y_coord, marker='o', color=colors[i], markersize=8, transform=ccrs.PlateCarree(), label=name)
        
        # 加标签 (稍微偏移一点以免遮挡)
        ax.text(x_coord + 1.5, y_coord + 1, f"{name}\n({ix},{iy})", 
                transform=ccrs.PlateCarree(), fontsize=9, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

ax.set_title("Representative Aerosol Profile Locations\n(Grid Indices shown in brackets)", fontsize=14)
plt.legend(loc='lower right')
plt.tight_layout()

# 保存图片
plt.savefig('Representative_Sites_Map.png', dpi=300)
plt.show()
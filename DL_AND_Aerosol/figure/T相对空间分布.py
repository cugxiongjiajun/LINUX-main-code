import torch
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import binned_statistic_2d

# ================= 配置 =================
# 🔥 请根据你的数据确认 T 的索引！
# 之前的列表里 T 在 QV(22) 后面，可能是 23
T_INDEX = 22
DATA_DIR = "/data2/jjxiong/TF_GC_inputdata/train_var2"
YEARS = ['exp21', 'exp22', 'exp23']
REAL_YEARS = [2017, 2018, 2019]

# 定义网格边界
LAT_EDGES = np.arange(0, 61, 2.0)   
LON_EDGES = np.arange(70, 151, 2.5) 

def get_mean_T_map(data_path):
    print(f"Loading {data_path}...")
    try:
        data = torch.load(data_path)
    except Exception as e:
        print(f"❌ 读取失败: {e}")
        return None

    print(data['x_profile'].shape)
    # 提取 T [Sample, Layer] -> 取均值 -> [Sample]
    T_data = data['x_profile'][:, :, T_INDEX].numpy()
    
    # 🔥 温度通常不需要像 RH 那样过滤 <0 的值，直接取平均
    T_mean_profile = np.nanmean(T_data, axis=1) 
    
    # 提取 Lat/Lon
    lats = data['lat'].numpy().flatten()
    lons = data['lon'].numpy().flatten()
    
    print(f"   样本数: {len(lats)}")
    print(f"   T 范围: Min={T_mean_profile.min():.2f}, Max={T_mean_profile.max():.2f}")
    
    # 使用 scipy 自动装箱
    T_grid, x_edge, y_edge, binnumber = binned_statistic_2d(
        lons, lats, T_mean_profile, 
        statistic='mean', 
        bins=[LON_EDGES, LAT_EDGES]
    )
    
    return T_grid.T

# 1. 计算三年的 T
T_maps = {}
for exp, year in zip(YEARS, REAL_YEARS):
    path = f"{DATA_DIR}/train_data_{exp}.pt"
    grid = get_mean_T_map(path)
    if grid is not None:
        T_maps[year] = grid

# 2. 计算距平
if 2019 in T_maps and 2017 in T_maps and 2018 in T_maps:
    avg_17_18 = np.nanmean(np.stack([T_maps[2017], T_maps[2018]]), axis=0)
    diff_2019 = T_maps[2019] - avg_17_18
    
    # 🛠️ 调试打印
    valid_diff = diff_2019[~np.isnan(diff_2019)]
    if len(valid_diff) > 0:
        print(f"\n📊 温度距平统计 (T Anomaly Stats):")
        print(f"   Max: {np.max(valid_diff):.4f}")
        print(f"   Min: {np.min(valid_diff):.4f}")
        print(f"   Mean: {np.mean(valid_diff):.4f}")
        
        # 自动调整色标范围
        abs_max = np.max(np.abs(valid_diff))
        # 温度距平通常较小，设一个合理的默认上限，或者完全自动
        # 如果最大距平 > 5度，就用 5，否则用最大值
        limit = 5.0 
        if abs_max < limit:
            print(f"ℹ️ 距平较小 (<{limit})，自动调整色标范围至 ±{abs_max:.2f}")
            vmin_val, vmax_val = -abs_max, abs_max
        else:
            vmin_val, vmax_val = -limit, limit
    else:
        print("❌ 错误：距平矩阵全为 NaN")
        exit()
else:
    print("❌ 错误：数据缺失")
    exit()

# 3. 绘图
fig = plt.figure(figsize=(10, 8))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent([70, 150, 0, 60], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.COASTLINE)
ax.add_feature(cfeature.BORDERS)

# 生成网格中心坐标
lon_centers = (LON_EDGES[:-1] + LON_EDGES[1:]) / 2
lat_centers = (LAT_EDGES[:-1] + LAT_EDGES[1:]) / 2
X, Y = np.meshgrid(lon_centers, lat_centers)

# 绘图 (红蓝配色: 红=暖, 蓝=冷)
mesh = ax.pcolormesh(X, Y, diff_2019, 
                     cmap='RdBu_r', 
                     norm=TwoSlopeNorm(vmin=vmin_val, vcenter=0, vmax=vmax_val), 
                     transform=ccrs.PlateCarree())

cbar = plt.colorbar(mesh, orientation='horizontal', pad=0.08, shrink=0.8)
# 🔥 修改单位为 K (或 C)
cbar.set_label('Temperature Anomaly (2019 - Avg[2017-18]) [K]', fontsize=12)

plt.title('Is 2019 Warmer? (Temperature Anomaly)', fontsize=14, fontweight='bold')
plt.show()
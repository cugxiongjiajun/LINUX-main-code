import torch
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import binned_statistic_2d

# ================= 配置 =================
T_INDEX = 45 # 确保这是温度的索引
DATA_DIR = "/data2/jjxiong/TF_GC_inputdata/train_var2"
YEARS = ['exp21', 'exp22', 'exp23']
REAL_YEARS = [2017, 2018, 2019]

# 🔥 核心修改：指定只看 1 月
TARGET_MONTH = 1  # 1 = January

# 网格设置
LAT_EDGES = np.arange(0, 61, 2.0)
LON_EDGES = np.arange(70, 151, 2.5)

def get_mean_T_map(data_path, target_month=None):
    print(f"Loading {data_path}...")
    try:
        data = torch.load(data_path)
    except Exception as e:
        print(f"❌ 读取失败: {e}")
        return None

    # 提取 Month 信息
    # 注意：通常 .pt 文件是一个字典，里面有 'month' 键
    # 它的 shape 应该是 [Sample] 或者 [Sample, 1]
    if 'month' in data:
        months = data['month'].numpy().flatten()
    else:
        print("⚠️ 警告：数据中未找到 'month' 键，无法筛选！将使用全年数据。")
        months = None

    # 提取 T 数据
    T_data = data['x_profile'][:, :, T_INDEX].numpy()
    T_mean_profile = np.nanmean(T_data, axis=1) 
    
    # 提取 Lat/Lon
    lats = data['lat'].numpy().flatten()
    lons = data['lon'].numpy().flatten()
    
    # 🔥 核心修改：筛选目标月份
    if target_month is not None and months is not None:
        print(f"   筛选月份: {target_month} ...")
        mask = (months == target_month)
        
        # 应用筛选
        T_mean_profile = T_mean_profile[mask]
        lats = lats[mask]
        lons = lons[mask]
        
        if len(lats) == 0:
            print("⚠️ 警告：该文件没有目标月份的数据！")
            return None
            
    print(f"   样本数 (Jan): {len(lats)}")
    print(f"   T 范围: Min={T_mean_profile.min():.2f}, Max={T_mean_profile.max():.2f}")
    
    # 网格化
    T_grid, x_edge, y_edge, binnumber = binned_statistic_2d(
        lons, lats, T_mean_profile, 
        statistic='mean', 
        bins=[LON_EDGES, LAT_EDGES]
    )
    
    return T_grid.T

# 1. 计算三年的 T (仅 1 月)
T_maps = {}
for exp, year in zip(YEARS, REAL_YEARS):
    path = f"{DATA_DIR}/train_data_{exp}.pt"
    # 🔥 传入 target_month=1
    grid = get_mean_T_map(path, target_month=TARGET_MONTH)
    if grid is not None:
        T_maps[year] = grid

# 2. 计算距平: 2019 Jan - Average(2017 Jan, 2018 Jan)
if 2019 in T_maps and 2017 in T_maps and 2018 in T_maps:
    avg_17_18 = np.nanmean(np.stack([T_maps[2017], T_maps[2018]]), axis=0)
    diff_2019 = T_maps[2019] - avg_17_18
    
    # 调试统计
    valid_diff = diff_2019[~np.isnan(diff_2019)]
    if len(valid_diff) > 0:
        print(f"\n📊 1月温度距平统计:")
        print(f"   Max: {np.max(valid_diff):.4f}")
        print(f"   Min: {np.min(valid_diff):.4f}")
        
        abs_max = np.max(np.abs(valid_diff))
        limit = 5.0
        if abs_max < limit:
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

lon_centers = (LON_EDGES[:-1] + LON_EDGES[1:]) / 2
lat_centers = (LAT_EDGES[:-1] + LAT_EDGES[1:]) / 2
X, Y = np.meshgrid(lon_centers, lat_centers)

mesh = ax.pcolormesh(X, Y, diff_2019, 
                     cmap='RdBu_r', 
                     norm=TwoSlopeNorm(vmin=vmin_val, vcenter=0, vmax=vmax_val), 
                     transform=ccrs.PlateCarree())

cbar = plt.colorbar(mesh, orientation='horizontal', pad=0.08, shrink=0.8)
# 🔥 修改标签强调是 1月
cbar.set_label('Temperature Anomaly (Jan 2019 - Avg[Jan 17-18]) [K]', fontsize=12)

plt.title('Is Jan 2019 Warmer? (Temperature Anomaly)', fontsize=14, fontweight='bold')
plt.show()
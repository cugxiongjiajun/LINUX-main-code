import torch
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.stats import binned_statistic_2d

# ================= 🔧 用户配置区 (只需修改这里) =================
# 1. 变量名称 (用于标题)
VAR_NAME = "PFLCU (Large-scale Precipitation)" 

# 2. 变量索引 (在 x_profile 中的位置)
# 请务必查阅你的 PROFILE_VAR_NAMES 列表！
# 根据你之前提供的列表:
# 'CLOUD'(0), 'OPTDEPTH'(1), ..., 'PFLCU'(18) ? 请确认!
VAR_INDEX = 45 
#46 BCPI；45 OCPI； 43 SO4； 
# 3. 数据路径
DATA_DIR = "/data2/jjxiong/TF_GC_inputdata/train_var2"
YEAR = 2019  # 只画 2019
EXP_NAME = 'exp23' # 对应 2019 的实验名

# 4. 筛选月份 (None 表示画全年平均，1 表示只画1月)
TARGET_MONTH = 1 

# ==============================================================

# 定义网格 (保持与之前一致)
LAT_EDGES = np.arange(0, 61, 2.0)
LON_EDGES = np.arange(70, 151, 2.5)

def get_variable_map(data_path, var_idx, target_month=None):
    print(f"📖 Loading {data_path}...")
    try:
        data = torch.load(data_path)
    except Exception as e:
        print(f"❌ 读取失败: {e}")
        return None

    # 1. 提取变量数据 [Sample, Layer]
    # 注意: 有些变量是 3D 的 (如 T, RH)，有些是 2D 的但被复制了
    # 这里我们默认取垂直层的平均值 (Column Mean) 或者你可以指定某一层
    var_data = data['x_profile'][:, :, var_idx].numpy()
    
    # 计算垂直平均 (如果是 3D 变量)
    var_profile = np.nanmean(var_data, axis=1)
    
    # 2. 提取坐标和时间
    lats = data['lat'].numpy().flatten()
    lons = data['lon'].numpy().flatten()
    months = data['month'].numpy().flatten()
    
    # 3. 筛选月份
    if target_month is not None:
        print(f"   筛选月份: {target_month}")
        mask = (months == target_month)
        var_profile = var_profile[mask]
        lats = lats[mask]
        lons = lons[mask]
    
    print(f"   样本数: {len(lats)}")
    print(f"   {VAR_NAME} Range: [{var_profile.min():.4f}, {var_profile.max():.4f}]")
    
    # 4. 网格化 (Binning)
    grid_mean, _, _, _ = binned_statistic_2d(
        lons, lats, var_profile, 
        statistic='mean', 
        bins=[LON_EDGES, LAT_EDGES]
    )
    
    return grid_mean.T

# ================= 主程序 =================
path = f"{DATA_DIR}/train_data_{EXP_NAME}.pt"
grid = get_variable_map(path, VAR_INDEX, TARGET_MONTH)

if grid is not None:
    # 绘图
    fig = plt.figure(figsize=(10, 6))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([70, 150, 0, 60], crs=ccrs.PlateCarree())
    
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    
    # 生成网格中心
    lon_centers = (LON_EDGES[:-1] + LON_EDGES[1:]) / 2
    lat_centers = (LAT_EDGES[:-1] + LAT_EDGES[1:]) / 2
    X, Y = np.meshgrid(lon_centers, lat_centers)
    
    # 绘图 (PFLCU 是降水，通常用 Blues 或 GnBu)
    # 如果有很多 0 值，建议设置 vmin=1e-5 并用 set_under('white')
    cmap = plt.cm.Blues
    cmap.set_under('white')
    
    mesh = ax.pcolormesh(X, Y, grid, 
                         cmap=cmap, 
                         vmin=1e-5, # 过滤掉 0 值 (无降水)
                         transform=ccrs.PlateCarree())
    
    cbar = plt.colorbar(mesh, orientation='horizontal', pad=0.08, shrink=0.8)
    time_str = f"Jan {YEAR}" if TARGET_MONTH else f"{YEAR} Average"
    cbar.set_label(f'{VAR_NAME} [{time_str}]')
    
    plt.title(f'Spatial Distribution of {VAR_NAME} ({time_str})', fontsize=14, fontweight='bold')
    plt.show()
else:
    print("❌ 无法绘图")
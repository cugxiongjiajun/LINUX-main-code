import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import KFold
import pandas as pd
import os
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches 

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cartopy.io.shapereader as shpreader # <--- 新增引用
    from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
except ImportError:
    raise ImportError("❌ 请先安装 Cartopy")

# ================= 🎨 ACP 风格全局设置 =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.linewidth'] = 1.0 
plt.rcParams['font.size'] = 12

# ================= 配置区 =================
DATA_PATH = "/data2/jjxiong/TF_GC_inputdata/train_var2/train_data_exp23.pt"
SAVE_PATH = "/home/jjxiong/figure/DL/checkerboard_native_centered_map_ACP_Shapefile.png"
SHP_PATH = "/home/jjxiong/world/world.shp" # <--- 本地 Shapefile 路径

N_SPLITS = 5
RES_LAT = 2.0      
RES_LON = 2.5      
BLOCK_FACTOR_LAT = 2 
BLOCK_FACTOR_LON = 2
BLOCK_SIZE_LAT = RES_LAT * BLOCK_FACTOR_LAT 
BLOCK_SIZE_LON = RES_LON * BLOCK_FACTOR_LON 
CENTER_LAT_MIN, CENTER_LAT_MAX = 0, 60
CENTER_LON_MIN, CENTER_LON_MAX = 70, 150

lat_centers = np.arange(CENTER_LAT_MIN, CENTER_LAT_MAX + RES_LAT/2, RES_LAT)
lon_centers = np.arange(CENTER_LON_MIN, CENTER_LON_MAX + RES_LON/2, RES_LON)

os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

def visualize_checkerboard_centered():
    print("📦 Loading data...")
    # ================= 数据处理逻辑 (保持不变) =================
    data_dict = torch.load(DATA_PATH)
    lat_raw = data_dict['lat'].numpy().flatten()
    lon_raw = data_dict['lon'].numpy().flatten()
    
    lat_indices = np.round((lat_raw - CENTER_LAT_MIN) / RES_LAT).astype(int)
    lon_indices = np.round((lon_raw - CENTER_LON_MIN) / RES_LON).astype(int)
    valid_mask = (lat_indices >= 0) & (lat_indices < len(lat_centers)) & \
                 (lon_indices >= 0) & (lon_indices < len(lon_centers))
    
    lat = CENTER_LAT_MIN + lat_indices[valid_mask] * RES_LAT
    lon = CENTER_LON_MIN + lon_indices[valid_mask] * RES_LON
    
    lat_block_idx = np.floor(lat / BLOCK_SIZE_LAT).astype(int)
    lon_block_idx = np.floor(lon / BLOCK_SIZE_LON).astype(int)
    
    df = pd.DataFrame({'lat_val': lat, 'lon_val': lon, 'lat_block': lat_block_idx, 'lon_block': lon_block_idx})
    unique_blocks = df[['lat_block', 'lon_block']].drop_duplicates().reset_index(drop=True)
    
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    block_to_fold = {}
    for fold_id, (_, val_idx) in enumerate(kf.split(unique_blocks)):
        for idx in val_idx:
            block_to_fold[(unique_blocks.iloc[idx]['lat_block'], unique_blocks.iloc[idx]['lon_block'])] = fold_id
    
    df['fold_id'] = df.apply(lambda row: block_to_fold.get((row['lat_block'], row['lon_block']), -1), axis=1)
    
    grid_values = np.full((len(lat_centers), len(lon_centers)), -1, dtype=int)
    for _, row in df.iterrows():
        lat_idx = int(round((row['lat_val'] - CENTER_LAT_MIN) / RES_LAT))
        lon_idx = int(round((row['lon_val'] - CENTER_LON_MIN) / RES_LON))
        if 0 <= lat_idx < len(lat_centers) and 0 <= lon_idx < len(lon_centers):
            grid_values[lat_idx, lon_idx] = row['fold_id']
            
    grid_masked = np.ma.masked_where(grid_values == -1, grid_values)

    # ================= 🎨 绘图核心优化 =================
    extent_lon_min = lon_centers[0] - RES_LON/2
    extent_lon_max = lon_centers[-1] + RES_LON/2
    extent_lat_min = lat_centers[0] - RES_LAT/2
    extent_lat_max = lat_centers[-1] + RES_LAT/2
    FULL_EXTENT = [extent_lon_min, extent_lon_max, extent_lat_min, extent_lat_max]

    print("🎨 Plotting Map with Shapefile Borders...")
    
    fig = plt.figure(figsize=(12, 9)) 
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(FULL_EXTENT, crs=ccrs.PlateCarree())
    
    # 1. 基础填充
    ax.add_feature(cfeature.OCEAN, facecolor='#EBF4FA', zorder=0) 
    ax.add_feature(cfeature.LAND, facecolor='#F5F5F5', zorder=0)

    # 2. 绘制数据 (放在国界线下面)
    cmap_base = plt.get_cmap('Set2')
    colors = cmap_base.colors[:N_SPLITS] 
    cmap = ListedColormap(colors)
    
    lon_edges = np.linspace(extent_lon_min, extent_lon_max, len(lon_centers) + 1)
    lat_edges = np.linspace(extent_lat_min, extent_lat_max, len(lat_centers) + 1)
    
    ax.pcolormesh(
        lon_edges, lat_edges, grid_masked, 
        transform=ccrs.PlateCarree(),
        cmap=cmap, shading='flat', alpha=0.9, edgecolor='none', zorder=5 
    )

    # ================= 🔥 修改：边界叠加策略 =================
    
    # A. 绘制海岸线 (物理边界 - 强调)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='#202020', zorder=10)

    # B. 绘制国界线 (政治边界 - 辅助 - 使用 Shapefile)
    try:
        reader = shpreader.Reader(SHP_PATH)
        shape_feature = cfeature.ShapelyFeature(reader.geometries(), ccrs.PlateCarree())
        ax.add_feature(shape_feature, 
                       facecolor='none', 
                       edgecolor='#B0B0B0', # 浅灰色
                       linewidth=0.4,       # 细线
                       zorder=9)            # 位于海岸线之下，数据之上
        print(f"✅ 已加载本地国界线: {SHP_PATH}")
    except Exception as e:
        print(f"⚠️ 无法加载 Shapefile: {e}，回退到默认边界。")
        ax.add_feature(cfeature.BORDERS, linestyle='-', linewidth=0.5, edgecolor='#A0A0A0', zorder=9)
    # =======================================================
    
    # 网格线设置
    gl = ax.gridlines(draw_labels=True, linestyle='--', color='gray', alpha=0.4, linewidth=0.6, zorder=11)
    gl.top_labels = False
    gl.right_labels = False
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 11}
    gl.ylabel_style = {'size': 11}
    gl.xlocator = mticker.FixedLocator(np.arange(70, 151, 10))
    gl.ylocator = mticker.FixedLocator(np.arange(0, 61, 10))

    # 🏷️ 标题
    #plt.title('Spatial Cross-Validation Folds Distribution', fontsize=18, fontweight='bold', pad=10)

    # ================= 底部布局 =================
    
    # 图例
    legend_patches = [mpatches.Patch(color=colors[i], label=f'Fold {i}') for i in range(N_SPLITS)]
    
    legend = ax.legend(handles=legend_patches, 
                       loc='upper center', 
                       bbox_to_anchor=(0.5, -0.06), 
                       ncol=N_SPLITS, 
                       title=None, 
                       frameon=False, 
                       fontsize=13,
                       handleheight=1.5, handlelength=2.5) 

    # 保存
    plt.savefig(SAVE_PATH, dpi=300, bbox_inches='tight')
    print(f"✅ 最终美化地图已保存到: {SAVE_PATH}")
    plt.show()

if __name__ == "__main__":
    visualize_checkerboard_centered()
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import numpy as np
import pandas as pd
import torch
import os
from sklearn.model_selection import KFold
from matplotlib.colors import ListedColormap
from matplotlib import rcParams

# ================= 🎨 1. ACP 风格全局配置 =================
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
rcParams['font.size'] = 14
rcParams['axes.linewidth'] = 1.0
rcParams['xtick.labelsize'] = 12
rcParams['ytick.labelsize'] = 12

# ================= ⚙️ 2. 路径与参数配置 =================
SHP_PATH = "/home/jjxiong/world/world.shp"
DATA_PATH_B = "/data2/jjxiong/TF_GC_inputdata/train_var2/train_data_exp23.pt"
SAVE_PATH = "/home/jjxiong/figure/DL/Figure1_StudyArea_and_CV_Strategy_ACP_v3.png"

DOMAIN_EXTENT = [70, 150, 0, 60]
RES_LAT, RES_LON = 2.0, 2.5
BLOCK_FACTOR_LAT, BLOCK_FACTOR_LON = 2, 2
N_SPLITS = 5

regions = {
    "NCP":        [115.0, 120.0, 36.0, 42.0],
    "Taklamakan": [80.0,  87.5,  38.0, 42.0],
    "India":        [77.5,  85.0,  26.0, 30.0],
    "Indochina":  [97.5,  105.0, 16.0, 22.0],
    "Tibet":    [85.0,  92.5,  32.0, 36.0],
    "W. Pacific": [130.0, 145.0, 16.0, 24.0],
}
sites = {
    'Taklamakan': {'lat': 38.0, 'lon': 83.0,  'offset': (0, -2.5)}, 
    'Kanpur':            {'lat': 26.5, 'lon': 80.2,  'offset': (0, -2.8)}, 
    'Nong Khai':         {'lat': 17.9, 'lon': 102.7, 'offset': (0, -2.5)} 
}
PROFILE_LAT = 38.0

# ================= 🛠️ 3. 数据准备函数 =================
def prepare_cv_data():
    if not os.path.exists(DATA_PATH_B):
        return None, None, None, None
    data_dict = torch.load(DATA_PATH_B)
    lat_raw = data_dict['lat'].numpy().flatten()
    lon_raw = data_dict['lon'].numpy().flatten()
    lat_centers = np.arange(DOMAIN_EXTENT[2], DOMAIN_EXTENT[3] + RES_LAT/2, RES_LAT)
    lon_centers = np.arange(DOMAIN_EXTENT[0], DOMAIN_EXTENT[1] + RES_LON/2, RES_LON)
    lat_indices = np.round((lat_raw - DOMAIN_EXTENT[2]) / RES_LAT).astype(int)
    lon_indices = np.round((lon_raw - DOMAIN_EXTENT[0]) / RES_LON).astype(int)
    valid_mask = (lat_indices >= 0) & (lat_indices < len(lat_centers)) & \
                 (lon_indices >= 0) & (lon_indices < len(lon_centers))
    lat_curr = DOMAIN_EXTENT[2] + lat_indices[valid_mask] * RES_LAT
    lon_curr = DOMAIN_EXTENT[0] + lon_indices[valid_mask] * RES_LON
    block_size_lat = RES_LAT * BLOCK_FACTOR_LAT
    block_size_lon = RES_LON * BLOCK_FACTOR_LON
    lat_block_idx = np.floor(lat_curr / block_size_lat).astype(int)
    lon_block_idx = np.floor(lon_curr / block_size_lon).astype(int)
    df = pd.DataFrame({'lat_val': lat_curr, 'lon_val': lon_curr, 
                       'lat_block': lat_block_idx, 'lon_block': lon_block_idx})
    unique_blocks = df[['lat_block', 'lon_block']].drop_duplicates().reset_index(drop=True)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    block_to_fold = {}
    for fold_id, (_, val_idx) in enumerate(kf.split(unique_blocks)):
        for idx in val_idx:
            key = (unique_blocks.iloc[idx]['lat_block'], unique_blocks.iloc[idx]['lon_block'])
            block_to_fold[key] = fold_id
    df['fold_id'] = df.apply(lambda row: block_to_fold.get((row['lat_block'], row['lon_block']), -1), axis=1)
    grid_values = np.full((len(lat_centers), len(lon_centers)), -1, dtype=int)
    for _, row in df.iterrows():
        r = int(round((row['lat_val'] - DOMAIN_EXTENT[2]) / RES_LAT))
        c = int(round((row['lon_val'] - DOMAIN_EXTENT[0]) / RES_LON))
        if 0 <= r < len(lat_centers) and 0 <= c < len(lon_centers):
            grid_values[r, c] = row['fold_id']
    grid_masked = np.ma.masked_where(grid_values == -1, grid_values)
    return grid_masked, lat_centers, lon_centers, N_SPLITS

# ================= 🎨 4. 绘图主程序 =================
def plot_merged_figure():
    grid_masked, lat_centers, lon_centers, n_folds = prepare_cv_data()
    
    # 读取 Shapefile
    try:
        reader = shpreader.Reader(SHP_PATH)
        shp_geoms = list(reader.geometries())
    except:
        shp_geoms = []

    # 创建画布
    fig = plt.figure(figsize=(22, 10)) 
    plt.subplots_adjust(wspace=0.15, left=0.05, right=0.95, top=0.95, bottom=0.15) 
    
    # ================= [左图 (a)] =================
    ax1 = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
    ax1.set_extent(DOMAIN_EXTENT, crs=ccrs.PlateCarree())
    
    ax1.add_feature(cfeature.LAND, facecolor='#F8F9FA', zorder=0)
    ax1.add_feature(cfeature.OCEAN, facecolor='#EBF4FA', zorder=0)
    ax1.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='#202020', zorder=10)
    if shp_geoms:
        shape_feature = cfeature.ShapelyFeature(shp_geoms, ccrs.PlateCarree())
        ax1.add_feature(shape_feature, facecolor='none', edgecolor='#B0B0B0', linewidth=0.4, zorder=9)
    
    # 区域框
    cmap_regions = plt.get_cmap('Set2')
    for i, (name, extent) in enumerate(regions.items()):
        width = extent[1] - extent[0]
        height = extent[3] - extent[2]
        color = cmap_regions.colors[i % len(cmap_regions.colors)]
        rect = mpatches.Rectangle((extent[0], extent[2]), width, height,
                                  facecolor=color, alpha=0.4, edgecolor=color, linewidth=2,
                                  transform=ccrs.PlateCarree(), zorder=5)
        ax1.add_patch(rect)
        ax1.text(extent[0] + width/2, extent[3] + 0.8, name, transform=ccrs.PlateCarree(),
                 ha='center', va='bottom', fontsize=11, fontweight='bold', color='#333333', zorder=12,
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1.5, boxstyle='round,pad=0.2'))

    # 站点 & 剖面线
    for name, info in sites.items():
        ax1.scatter(info['lon'], info['lat'], s=250, c='red', marker='*', edgecolors='black', linewidth=0.8, 
                    transform=ccrs.PlateCarree(), zorder=20)
        ax1.text(info['lon'] + info['offset'][0], info['lat'] + info['offset'][1], name, 
                 transform=ccrs.PlateCarree(), ha='center', va='center', fontsize=11, fontweight='bold', color='darkred', zorder=21,
                 bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=0.5))
    
    line_color = '#00008B'
    ax1.plot([70, 150], [PROFILE_LAT, PROFILE_LAT], color=line_color, linewidth=2.5, linestyle='--', 
             transform=ccrs.PlateCarree(), zorder=15)
    ax1.text(149, PROFILE_LAT + 0.5, '38°N Profile', color=line_color, fontweight='bold', fontsize=12, ha='right', 
             transform=ccrs.PlateCarree(), zorder=16)

    # 网格线
    gl1 = ax1.gridlines(draw_labels=True, linestyle='--', alpha=0.4, color='gray', linewidth=0.5)
    gl1.top_labels = False
    gl1.right_labels = False
    
    # 🔥 [修复关键点] 强制将 (a) 标签置顶，zorder=30
    ax1.text(0.02, 0.96, '(a)', transform=ax1.transAxes, 
             fontsize=20, fontweight='bold', va='top', ha='left', zorder=30,
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='none', pad=3))

    site_legend = mlines.Line2D([], [], color='white', marker='*', markerfacecolor='red', markeredgecolor='black', markersize=14, label='AERONET / Study Site')
    line_legend = mlines.Line2D([], [], color=line_color, linewidth=2.5, linestyle='--', label='38°N Cross-section')
    ax1.legend(handles=[site_legend, line_legend], loc='lower right', frameon=True, fancybox=False, edgecolor='gray', fontsize=12, shadow=False)


    # ================= [右图 (b)] =================
    ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
    ax2.set_extent(DOMAIN_EXTENT, crs=ccrs.PlateCarree())
    
    ax2.add_feature(cfeature.LAND, facecolor='#F8F9FA', zorder=0)
    ax2.add_feature(cfeature.OCEAN, facecolor='#EBF4FA', zorder=0)
    ax2.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='#202020', zorder=10)
    if shp_geoms:
        shape_feature = cfeature.ShapelyFeature(shp_geoms, ccrs.PlateCarree())
        ax2.add_feature(shape_feature, facecolor='none', edgecolor='#B0B0B0', linewidth=0.4, zorder=9)

    if grid_masked is not None:
        cmap_cv = ListedColormap(plt.get_cmap('Set2').colors[:n_folds])
        lon_edges = np.linspace(lon_centers[0] - RES_LON/2, lon_centers[-1] + RES_LON/2, len(lon_centers) + 1)
        lat_edges = np.linspace(lat_centers[0] - RES_LAT/2, lat_centers[-1] + RES_LAT/2, len(lat_centers) + 1)
        
        # 彩色网格 zorder=5
        ax2.pcolormesh(lon_edges, lat_edges, grid_masked, transform=ccrs.PlateCarree(),
                       cmap=cmap_cv, shading='flat', alpha=0.9, zorder=5)
        
        patches = [mpatches.Patch(color=cmap_cv.colors[i], label=f'Fold {i}') for i in range(n_folds)]
        ax2.legend(handles=patches, loc='upper center', bbox_to_anchor=(0.5, -0.08), 
                   ncol=n_folds, frameon=False, fontsize=14, handleheight=1.5, handlelength=2.5)

    gl2 = ax2.gridlines(draw_labels=True, linestyle='--', alpha=0.4, color='gray', linewidth=0.5)
    gl2.top_labels = False
    gl2.right_labels = False
    gl2.left_labels = False  
    
    # 🔥 [修复关键点] 强制将 (b) 标签置顶，zorder=30
    ax2.text(0.02, 0.96, '(b)', transform=ax2.transAxes, 
             fontsize=20, fontweight='bold', va='top', ha='left', zorder=30,
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='none', pad=3))

    # 保存
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    plt.savefig(SAVE_PATH, dpi=300, bbox_inches='tight')
    print(f"✅ 修复后的图已保存至: {SAVE_PATH}")
    plt.show()

if __name__ == "__main__":
    plot_merged_figure()
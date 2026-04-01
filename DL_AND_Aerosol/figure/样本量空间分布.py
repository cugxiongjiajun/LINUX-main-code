import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from matplotlib import rcParams
import os
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors

# ================= 🎨 样式配置 =================
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
rcParams['font.size'] = 12
rcParams['axes.linewidth'] = 1.0

# ================= ⚙️ 配置区域 =================
NC_FILE = "/data2/jjxiong/TF_GC_outputdata/correction/correction_2019.nc"
OUT_DIR = "/home/jjxiong/figure/DL/supplementary" 
SHP_PATH = "/home/jjxiong/world/world.shp"

HEIGHT_THRESHOLD = 6.0

def get_data_point_count_grid(nc_file_path):
    """
    读取 NC 文件并统计每个网格的【有效数据点总数】
    """
    print(f"📖 Reading file: {os.path.basename(nc_file_path)} ...")
    if not os.path.exists(nc_file_path):
        return None
    
    ds = xr.open_dataset(nc_file_path)
    
    # 加载变量
    lat_sample = ds['lat'].values
    lon_sample = ds['lon'].values
    heights = ds['height'].values
    target_all = ds['target'].values 
    
    # 1. 确定垂直层 (0-6 km)
    layer_indices = np.where(heights < HEIGHT_THRESHOLD)[0]
    
    # 2. 定义网格
    unique_lats = np.unique(np.round(lat_sample, 2))
    unique_lons = np.unique(np.round(lon_sample, 2))
    lat_map = {lat: i for i, lat in enumerate(unique_lats)}
    lon_map = {lon: i for i, lon in enumerate(unique_lons)}
    
    n_lat, n_lon = len(unique_lats), len(unique_lons)
    
    # 初始化网格计数器
    grid_count = np.zeros((n_lat, n_lon))
    
    print("  Calculating valid data point counts...")
    
    # 3. 统计逻辑
    sub_data = target_all[:, layer_indices]
    points_per_profile = np.sum(~np.isnan(sub_data), axis=1)
    
    # 筛选出至少有1个有效点的样本
    valid_mask = points_per_profile > 0
    
    # 提取数据用于循环
    valid_lats = np.round(lat_sample[valid_mask], 2)
    valid_lons = np.round(lon_sample[valid_mask], 2)
    valid_counts = points_per_profile[valid_mask]
    
    # 累加到网格
    for lat, lon, count in zip(valid_lats, valid_lons, valid_counts):
        r = lat_map.get(lat)
        c = lon_map.get(lon)
        if r is not None and c is not None:
            grid_count[r, c] += count
            
    # 将 0 值设为 NaN
    grid_count[grid_count == 0] = np.nan
    
    ds.close()
    return {'lats': unique_lats, 'lons': unique_lons, 'count': grid_count}

def plot_sample_distribution(grid_info, output_dir):
    if not grid_info: return
    
    lats = grid_info['lats']
    lons = grid_info['lons']
    count_data = grid_info['count']
    X, Y = np.meshgrid(lons, lats)
    
    # --- 绘图设置 ---
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), 
                           subplot_kw={'projection': ccrs.PlateCarree()})
    
    extent = [70, 150, 0, 60]
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    
    # --- 地图要素 ---
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=1.0, edgecolor='black', zorder=10)
    
    try:
        reader = shpreader.Reader(SHP_PATH)
        shp_geoms = list(reader.geometries())
        shape_feature = cfeature.ShapelyFeature(shp_geoms, ccrs.PlateCarree())
        ax.add_feature(shape_feature, facecolor='none', edgecolor='black', linewidth=0.8, zorder=9)
    except:
        ax.add_feature(cfeature.BORDERS, linewidth=0.8, edgecolor='black')

    # --- 绘制热力图 ---
    cmap = 'YlGnBu' 
    mesh = ax.pcolormesh(X, Y, count_data, cmap=cmap, 
                         vmin=200, vmax=900,  # 固定范围
                         shading='nearest', transform=ccrs.PlateCarree())
    
    # --- 🚫 标题 (已注释) ---
    # ax.set_title("(a) Number of Valid CALIOP Data Points (0-6km, 2019)", 
    #              loc='left', fontsize=14, fontweight='bold')
    
    # --- 网格线 ---
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([80, 100, 120, 140])
    gl.ylocator = mticker.FixedLocator([10, 20, 30, 40, 50])
    gl.xlabel_style = {'size': 11, 'color': 'black'}
    gl.ylabel_style = {'size': 11, 'color': 'black'}

    # ================= 🔴 核心修改：精准控制色棒长度 =================
    # 1. 强制绘制当前布局，以获取 ax 的准确位置
    # fig.canvas.draw() # 有时需要这一步，但在 savefig 时通常会自动处理
    
    # 2. 获取地图(ax)的位置信息 [left, bottom, width, height]
    pos = ax.get_position()
    
    # 3. 手动创建一个新的 axes 用于放色棒 (cax)
    # 宽度 (pos.width) 与地图完全一致
    # left (pos.x0) 与地图左对齐
    # bottom (pos.y0 - 0.09) 在地图下方一定距离
    # height (0.03) 色棒的厚度
    cbar_height = 0.03
    cbar_bottom = pos.y0 - 0.09
    cax = fig.add_axes([pos.x0, cbar_bottom, pos.width, cbar_height])
    
    # 4. 在 cax 上绘制色棒
    cbar = plt.colorbar(mesh, cax=cax, orientation='horizontal', extend='both')
    
    cbar.set_label('Total Valid Data Points', fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    # 保存
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        # 更新文件名
        save_path = os.path.join(output_dir, 'S_Fig_DataPoint_Count_2019_NoTitle.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"🎉 Valid data points map saved to: {save_path}")
    
    plt.close()

if __name__ == "__main__":
    grid_res = get_data_point_count_grid(NC_FILE)
    if grid_res:
        plot_sample_distribution(grid_res, OUT_DIR)
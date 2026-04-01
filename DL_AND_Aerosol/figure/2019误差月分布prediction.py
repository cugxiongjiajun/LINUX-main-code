import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from matplotlib import rcParams
import os
import matplotlib.ticker as mticker
from collections import defaultdict

# ================= 🎨 ACP 风格配置 =================
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
rcParams['font.size'] = 12
rcParams['axes.linewidth'] = 1.0

# ================= ⚙️ 配置区域 =================
NC_FILE = "/data2/jjxiong/TF_GC_outputdata/correction/correction_2019.nc"
OUT_DIR = "/home/jjxiong/figure/DL/monthly_spatial_bias" 
SHP_PATH = "/home/jjxiong/world/world.shp"

HEIGHT_THRESHOLD = 6.0
MIN_SAMPLES = 1

def get_monthly_grid_data(nc_file_path):
    """
    读取 NC 文件并按月份 (1-12) 网格化 Prediction 数据
    """
    print(f"📖 Reading file: {os.path.basename(nc_file_path)} ...")
    if not os.path.exists(nc_file_path):
        return None
    
    ds = xr.open_dataset(nc_file_path)
    
    # 加载变量
    lat_sample = ds['lat'].values
    lon_sample = ds['lon'].values
    month_sample = ds['month'].values
    heights = ds['height'].values
    
    # 🔴【修改点 1】读取预测值 (Prediction) 而不是 Target
    # 原代码: data_all = ds['target'].values
    data_all = ds['prediction'].values 
    
    # 1. 确定垂直层 (0-6 km)
    layer_indices = np.where(heights < HEIGHT_THRESHOLD)[0]
    
    # 2. 定义网格
    unique_lats = np.unique(np.round(lat_sample, 2))
    unique_lons = np.unique(np.round(lon_sample, 2))
    lat_map = {lat: i for i, lat in enumerate(unique_lats)}
    lon_map = {lon: i for i, lon in enumerate(unique_lons)}
    
    n_lat, n_lon = len(unique_lats), len(unique_lons)
    monthly_grids = {}

    # 3. 循环处理 12 个月
    for m in range(1, 13):
        print(f"  Processing Month {m}/12 (Prediction)...")
        
        month_mask = (month_sample == m)
        if np.sum(month_mask) == 0:
            monthly_grids[m] = np.full((n_lat, n_lon), np.nan)
            continue
        
        lats_m = np.round(lat_sample[month_mask], 2)
        lons_m = np.round(lon_sample[month_mask], 2)
        
        # 计算垂直平均
        vals_m = np.nanmean(data_all[month_mask][:, layer_indices], axis=1)
        
        grid_accum = defaultdict(list)
        for lat, lon, val in zip(lats_m, lons_m, vals_m):
            if not np.isnan(val):
                r = lat_map.get(lat)
                c = lon_map.get(lon)
                if r is not None and c is not None:
                    grid_accum[(r, c)].append(val)
        
        grid_final = np.full((n_lat, n_lon), np.nan)
        for (r, c), vals in grid_accum.items():
            if len(vals) >= MIN_SAMPLES:
                grid_final[r, c] = np.mean(vals)
                
        monthly_grids[m] = grid_final
        
    ds.close()
    return {'lats': unique_lats, 'lons': unique_lons, 'data': monthly_grids}

def plot_12_months(grid_info, output_dir):
    if not grid_info: return
    
    lats = grid_info['lats']
    lons = grid_info['lons']
    data_dict = grid_info['data']
    X, Y = np.meshgrid(lons, lats)
    
    # --- 自动计算色棒范围 (保持稳健的百分位数策略) ---
    all_values = []
    for m in range(1, 13):
        vals = data_dict[m].flatten()
        all_values.append(vals[~np.isnan(vals)])
    
    if all_values:
        concat_vals = np.concatenate(all_values)
        # 使用 98% 分位数来确定最大值，防止极值影响色棒
        limit = np.percentile(np.abs(concat_vals), 98) 
        vmax = np.ceil(limit * 100) / 100.0
        if vmax < 0.02: vmax = 0.05
        vmin = -vmax
    else:
        vmin, vmax = -0.1, 0.1
        
    print(f"🎨 Prediction Colorbar range: [{vmin}, {vmax}]")

    # --- 设置绘图: 3行 x 4列 ---
    fig, axes = plt.subplots(3, 4, figsize=(20, 12), 
                             subplot_kw={'projection': ccrs.PlateCarree()})
    axes = axes.flatten()
    
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.12, wspace=0.1, hspace=0.2)
    
    shp_geoms = []
    try:
        reader = shpreader.Reader(SHP_PATH)
        shp_geoms = list(reader.geometries())
    except: pass
    
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    mesh = None
    
    for i in range(12):
        month_idx = i + 1
        ax = axes[i]
        
        # 1. 地图要素
        ax.set_extent([70, 150, 0, 60], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=1.0, edgecolor='black', zorder=10)
        
        if shp_geoms:
            shape_feature = cfeature.ShapelyFeature(shp_geoms, ccrs.PlateCarree())
            ax.add_feature(shape_feature, facecolor='none', edgecolor='black', linewidth=0.8, zorder=9)
        else:
            ax.add_feature(cfeature.BORDERS, linewidth=0.8, edgecolor='black')

        # 2. 绘制数据
        grid_data = data_dict[month_idx]
        mesh = ax.pcolormesh(X, Y, grid_data, cmap='RdBu_r', 
                             vmin=vmin, vmax=vmax, shading='nearest',
                             transform=ccrs.PlateCarree())
        
        # 3. 标题 (a)-(l)
        label_char = chr(97 + i) 
        ax.set_title(f"({label_char}) {month_labels[i]}", loc='left', fontsize=14)
        
        # 4. 网格线
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
        gl.left_labels = (i % 4 == 0)
        gl.bottom_labels = (i >= 8)
        gl.xlocator = mticker.FixedLocator([80, 100, 120, 140])
        gl.ylocator = mticker.FixedLocator([10, 30, 50])
        gl.xlabel_style = {'size': 11, 'color': 'black'}
        gl.ylabel_style = {'size': 11, 'color': 'black'}

    # --- 共享色棒 ---
    cbar_ax = fig.add_axes([0.2, 0.06, 0.6, 0.025])
    cb = plt.colorbar(mesh, cax=cbar_ax, orientation='horizontal', extend='both')
    
    # 🔴【修改点 2】更新色棒标签
    cb.set_label('Predicted AEC Bias (GEOS-Chem - CALIOP) [$km^{-1}$]', fontsize=16)
    cb.ax.tick_params(labelsize=14)
    
    # 保存
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        # 🔴【修改点 3】更新文件名
        save_path = os.path.join(output_dir, '2019_Monthly_Predicted_Bias.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"🎉 Predicted monthly bias plot saved to: {save_path}")
    
    plt.close()

if __name__ == "__main__":
    grid_res = get_monthly_grid_data(NC_FILE)
    if grid_res:
        plot_12_months(grid_res, OUT_DIR)
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from matplotlib import rcParams
import os
import matplotlib.ticker as mticker

# ================= 🎨 ACP 风格配置 =================
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
rcParams['font.size'] = 12
rcParams['axes.linewidth'] = 1.0

# ================= 配置区域 =================
BASE_DIR = "/data2/jjxiong/TF_GC_outputdata/correction"
OUT_DIR = "/home/jjxiong/figure/DL/spatial_summary_4Cols_Aligned_Gap" 
SHP_PATH = "/home/jjxiong/world/world.shp"

HEIGHT_THRESHOLD = 6.0
MIN_SAMPLES = 1

COLUMN_CONFIGS = [
    {'name': 2017, 'file': os.path.join(BASE_DIR, "correction_2017.nc"), 'type': 'Asia'},
    {'name': 2018, 'file': os.path.join(BASE_DIR, "correction_2018.nc"), 'type': 'Asia'},
    {'name': 2019, 'file': os.path.join(BASE_DIR, "correction_2019.nc"), 'type': 'Asia'},
    {'name': '2018 NA', 'file': os.path.join(BASE_DIR, "correction_2018_NA2018.nc"), 'type': 'NA'}
]

def get_grid_data(nc_file_path):
    """读取数据 (代码保持不变)"""
    print(f"📖 处理文件: {os.path.basename(nc_file_path)} ...")
    if not os.path.exists(nc_file_path):
        return None
    ds = xr.open_dataset(nc_file_path)
    lat_sample = ds['lat'].values
    lon_sample = ds['lon'].values
    heights = ds['height'].values
    layer_indices = np.where(heights < HEIGHT_THRESHOLD)[0]
    target_all = ds['target'].values
    prediction_all = ds['prediction'].values
    unique_lats = np.unique(np.round(lat_sample, 2))
    unique_lons = np.unique(np.round(lon_sample, 2))
    n_lat, n_lon = len(unique_lats), len(unique_lons)
    grid_target = np.full((n_lat, n_lon), np.nan)
    grid_prediction = np.full((n_lat, n_lon), np.nan)
    lat_sample_rounded = np.round(lat_sample, 2)
    lon_sample_rounded = np.round(lon_sample, 2)
    for i, lat in enumerate(unique_lats):
        for j, lon in enumerate(unique_lons):
            mask = (lat_sample_rounded == lat) & (lon_sample_rounded == lon)
            if not np.any(mask): continue
            t_grid = target_all[mask][:, layer_indices]
            p_grid = prediction_all[mask][:, layer_indices]
            targets, preds = [], []
            for k in range(t_grid.shape[1]): 
                t_layer = t_grid[:, k]
                p_layer = p_grid[:, k]
                valid = ~np.isnan(t_layer) & ~np.isnan(p_layer)
                if np.sum(valid) < MIN_SAMPLES: continue
                t_v, p_v = t_layer[valid], p_layer[valid]
                targets.append(np.mean(t_v))
                preds.append(np.mean(p_v))
            if targets:
                grid_target[i, j] = np.nanmean(targets)
                grid_prediction[i, j] = np.nanmean(preds)
    ds.close()
    return {'lats': unique_lats, 'lons': unique_lons, 'Target': grid_target, 'Prediction': grid_prediction}

def ceil_decimal(value, precision=2):
    factor = 10 ** precision
    return np.ceil(value * factor) / factor

def plot_combined_map(data_store, output_dir):
    if not data_store: return
    
    GAP_WIDTH = 0.05  # 你可以调整这个值来改变间距大小 (0.1 - 0.5 之间)
    
    # width_ratios: [图, 图, 图, 空白, 图]
    ratios = [1, 1, 1, GAP_WIDTH, 1]
    
    fig, axes_all = plt.subplots(2, 5, figsize=(19, 8.5), # 稍微加宽 figsize 以容纳空隙
                                 gridspec_kw={'width_ratios': ratios},
                                 subplot_kw={'projection': ccrs.PlateCarree()})
    
    plt.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.15, 
                        wspace=0.05, hspace=0.05) # 基础间距设小一点

    # --- 隐藏中间的空白列 ---
    for ax in axes_all[:, 3]:
        ax.set_visible(False)

    # --- 定义列索引映射：逻辑索引(0-3) -> 物理索引(0,1,2,4) ---
    col_map = {0: 0, 1: 1, 2: 2, 3: 4}

    metrics_rows = ['Target', 'Prediction']
    
    # 准备 labels 列表：(a) 到 (h)
    # 顺序：第一行从左到右，第二行从左到右
    labels_list = [f"({chr(97 + i)})" for i in range(8)] # ['(a)', '(b)', ... '(h)']
    plot_counter = 0 # 计数器

    # Colorbar 范围设定
    asia_vals = []
    for cfg in COLUMN_CONFIGS[:3]:
        d = data_store.get(cfg['name'])
        if d: asia_vals.extend([d['Target'].flatten(), d['Prediction'].flatten()])
    
    if asia_vals:
        asia_vals = np.concatenate(asia_vals)
        raw_max_val = np.nanpercentile(np.abs(asia_vals), 98)
        nice_val = ceil_decimal(raw_max_val, 2)
        vmin_asia, vmax_asia = -nice_val, nice_val
    else:
        vmin_asia, vmax_asia = -0.1, 0.1

    vmin_na, vmax_na = -0.02, 0.02 

    shp_geoms = []
    try:
        reader = shpreader.Reader(SHP_PATH)
        shp_geoms = list(reader.geometries())
    except Exception: pass

    mesh_asia = None
    mesh_na = None

    for i, metric in enumerate(metrics_rows):
        for j_logic, config in enumerate(COLUMN_CONFIGS): # j_logic 是 0,1,2,3
            
            # 获取实际的物理列索引 (跳过中间的空列)
            j_phys = col_map[j_logic] 
            ax = axes_all[i, j_phys]
            
            col_name = config['name']
            region_type = config['type']
            data = data_store.get(col_name)
            if data is None: continue
            
            lons, lats = data['lons'], data['lats']
            X, Y = np.meshgrid(lons, lats)
            
            # Extent 设置 (保持之前的对齐逻辑)
            if region_type == 'Asia':
                extent = [70, 150, 0, 60]
                vmin, vmax = vmin_asia, vmax_asia
                x_ticks = [80, 100, 120, 140]
            else: 
                # NA 高度对齐
                extent = [-130, -70, 17.5, 62.5] 
                vmin, vmax = vmin_na, vmax_na
                x_ticks = [-120, -100, -80]

            ax.set_extent(extent, crs=ccrs.PlateCarree())
            
            # --- 绘图要素 ---
            ax.add_feature(cfeature.COASTLINE.with_scale('50m'), 
                           linewidth=1.0, edgecolor='black', zorder=10)
            
            if shp_geoms:
                shape_feature = cfeature.ShapelyFeature(shp_geoms, ccrs.PlateCarree())
                ax.add_feature(shape_feature, facecolor='none', edgecolor='black', 
                               linewidth=0.8, zorder=9)
            else:
                ax.add_feature(cfeature.BORDERS.with_scale('50m'), linestyle='-', linewidth=0.8, edgecolor='black', zorder=9)

            # --- Gridlines ---
            gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.4, linestyle='--')
            gl.xlocator = mticker.FixedLocator(x_ticks)
            gl.top_labels = False
            gl.right_labels = False
            
            # 只有逻辑上的第0列(物理0)和逻辑上的第3列(物理4)显示左侧纬度
            gl.left_labels = (j_logic == 0 or j_logic == 3) 
            gl.bottom_labels = (i == 1) 
            gl.xlabel_style = {'size': 11, 'color': 'black'}
            gl.ylabel_style = {'size': 11, 'color': 'black'}

            cmap = 'RdBu_r'
            mesh = ax.pcolormesh(X, Y, data[metric], 
                                 cmap=cmap, 
                                 transform=ccrs.PlateCarree(),
                                 shading='nearest',
                                 vmin=vmin, vmax=vmax)
            
            if region_type == 'Asia': mesh_asia = mesh
            else: mesh_na = mesh

            if j_logic == 0:
                ax.text(-0.15, 0.5, metric, transform=ax.transAxes, 
                        fontsize=20, rotation=90, va='center', ha='center')
            if i == 0:
                ax.set_title(str(col_name), fontsize=20, pad=15)
            
            current_label = labels_list[plot_counter]
            ax.text(0.02, 0.98, current_label, transform=ax.transAxes, 
                    fontsize=16, fontweight='bold', va='top', ha='left',
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2)) 
            
            plot_counter += 1

    # ================= Colorbars =================
    
    # 1. Asia Colorbar (跨越物理列 0 到 2)
    if mesh_asia:
        pos_left = axes_all[1, 0].get_position() # 左下角图的位置
        pos_right = axes_all[1, 2].get_position() # 第三列图的位置
        
        cbar_width = pos_right.x1 - pos_left.x0
        cax_asia = fig.add_axes([pos_left.x0, 0.08, cbar_width, 0.02])
        
        cb1 = plt.colorbar(mesh_asia, cax=cax_asia, orientation='horizontal')
        cb1.set_label(f'Asia EC Bias (GC-CAL) ($km^{{-1}}$)', fontsize=14)
        cb1.set_ticks(np.linspace(vmin_asia, vmax_asia, 5))
        cb1.ax.tick_params(labelsize=12)

    # 2. NA Colorbar (仅对应物理列 4)
    if mesh_na:
        pos_na = axes_all[1, 4].get_position() # 物理索引 4 是最后一列
        
        cax_na = fig.add_axes([pos_na.x0, 0.08, pos_na.x1 - pos_na.x0, 0.02])
        
        cb2 = plt.colorbar(mesh_na, cax=cax_na, orientation='horizontal')
        cb2.set_label(f'NA EC Bias (GC-CAL) ($km^{{-1}}$)', fontsize=14)
        ticks_na = np.linspace(vmin_na, vmax_na, 5)
        cb2.set_ticks(ticks_na)
        cb2.ax.set_xticklabels([f"{t:.3g}" for t in ticks_na])
        cb2.ax.tick_params(labelsize=12)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, 'spatial_summary_4Cols_Aligned_Gap.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"🎉 图已保存至: {save_path}")
    
    plt.close()

if __name__ == "__main__":
    all_data = {}
    for config in COLUMN_CONFIGS:
        data = get_grid_data(config['file'])
        if data: all_data[config['name']] = data
    if all_data: plot_combined_map(all_data, OUT_DIR)
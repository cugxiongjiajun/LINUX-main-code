import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib import rcParams
import os

# ================= 🎨 ACP 风格配置 =================
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
rcParams['font.size'] = 12
rcParams['axes.linewidth'] = 1.0

# ================= 配置区域 =================
BASE_DIR = "/data2/jjxiong/TF_GC_outputdata/correction"
YEARS = [2019] 
FILES = [os.path.join(BASE_DIR, f"correction_{year}.nc") for year in YEARS]
OUT_DIR = "/home/jjxiong/figure/DL/spatial_summary_Jan2019_3Panel"

HEIGHT_THRESHOLD = 6.0 
MIN_SAMPLES = 1
TARGET_MONTH = 1

def get_grid_data(nc_file_path):
    """读取数据 (只计算 Target, Prediction, Bias)"""
    print(f"📖 处理文件: {os.path.basename(nc_file_path)} ...")
    if not os.path.exists(nc_file_path): return None

    ds = xr.open_dataset(nc_file_path)
    
    # 筛选 1 月
    jan_mask = ds['month'].values == TARGET_MONTH
    ds_subset = ds.isel(sample=jan_mask)
    if ds_subset.sizes['sample'] == 0: return None
    
    # 提取数据
    lat_sample = ds_subset['lat'].values
    lon_sample = ds_subset['lon'].values
    heights = ds_subset['height'].values
    layer_indices = np.where(heights < HEIGHT_THRESHOLD)[0]
    
    target_all = ds_subset['target'].values
    prediction_all = ds_subset['prediction'].values
    
    unique_lats = np.unique(np.round(lat_sample, 2))
    unique_lons = np.unique(np.round(lon_sample, 2))
    n_lat, n_lon = len(unique_lats), len(unique_lons)
    
    grid_target = np.full((n_lat, n_lon), np.nan)
    grid_prediction = np.full((n_lat, n_lon), np.nan)
    grid_bias = np.full((n_lat, n_lon), np.nan)
    
    lat_sample_rounded = np.round(lat_sample, 2)
    lon_sample_rounded = np.round(lon_sample, 2)
    
    for i, lat in enumerate(unique_lats):
        for j, lon in enumerate(unique_lons):
            mask = (lat_sample_rounded == lat) & (lon_sample_rounded == lon)
            if not np.any(mask): continue
            
            t_grid = target_all[mask][:, layer_indices]
            p_grid = prediction_all[mask][:, layer_indices]
            
            targets, preds, biases = [], [], []
            
            for k in range(t_grid.shape[1]): 
                t_layer = t_grid[:, k]
                p_layer = p_grid[:, k]
                valid = ~np.isnan(t_layer) & ~np.isnan(p_layer)
                
                if np.sum(valid) < MIN_SAMPLES: continue
                
                t_v, p_v = t_layer[valid], p_layer[valid]
                
                targets.append(np.mean(t_v))
                preds.append(np.mean(p_v))
                biases.append(np.mean(p_v - t_v))
            
            if targets:
                grid_target[i, j] = np.nanmean(targets)
                grid_prediction[i, j] = np.nanmean(preds)
                grid_bias[i, j] = np.nanmean(biases)
                
    ds.close()
    return {'lats': unique_lats, 'lons': unique_lons, 
            'Target': grid_target, 'Prediction': grid_prediction, 'Bias': grid_bias}

def ceil_decimal(value, precision=2):
    factor = 10 ** precision
    return np.ceil(value * factor) / factor

def plot_combined_map(data_store, output_dir):
    if not data_store: return
    
    # 🔥 修改: 改为 1行3列
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), 
                             subplot_kw={'projection': ccrs.PlateCarree()})
    plt.subplots_adjust(left=0.05, right=0.96, top=0.85, bottom=0.25, wspace=0.15)

    year = 2019
    data = data_store.get(year)
    if data is None: return

    # 准备数据范围
    all_target = data['Target'].flatten()
    all_pred = data['Prediction'].flatten()
    all_bias = data['Bias'].flatten()

    # 🔥 统一色标：找出三者中最大的绝对值
    all_vals = np.concatenate([all_target, all_pred, all_bias])
    raw_max_val = np.nanpercentile(np.abs(all_vals), 98)
    nice_val = ceil_decimal(raw_max_val, 2)
    vmin_common, vmax_common = -nice_val, nice_val

    # 定义 3 列指标
    metrics = ['Target', 'Prediction', 'Bias']
    vmins = [vmin_common] * 3
    vmaxs = [vmax_common] * 3
    cmaps = ['RdBu_r'] * 3 

    lons, lats = data['lons'], data['lats']
    X, Y = np.meshgrid(lons, lats)
    
    for j, metric in enumerate(metrics):
        ax = axes[j]
        
        ax.set_extent([70, 150, 0, 60], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.6, edgecolor='black')
        ax.add_feature(cfeature.BORDERS.with_scale('50m'), linestyle='-', linewidth=0.4, edgecolor='gray')
        
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.4, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
        gl.left_labels = (j == 0)
        gl.bottom_labels = True
        
        mesh = ax.pcolormesh(X, Y, data[metric], 
                             cmap=cmaps[j], 
                             transform=ccrs.PlateCarree(),
                             shading='nearest',
                             vmin=vmins[j], vmax=vmaxs[j])
        
        # 标题优化
        if metric == 'Target':
            title_text = "Target (True Residual)"
        elif metric == 'Prediction':
            title_text = "Prediction (Model Output)"
        else:
            title_text = "Bias (Pred - Target)"
        ax.set_title(title_text, fontsize=16, fontweight='bold', pad=10)

        # 色棒
        pos = ax.get_position()
        cbar_height = 0.03
        pad = 0.08
        cbar_bottom = pos.y0 - pad - cbar_height
        
        cax = fig.add_axes([pos.x0, cbar_bottom, pos.width, cbar_height])
        cbar = plt.colorbar(mesh, cax=cax, orientation='horizontal')
        
        custom_ticks = np.linspace(vmins[j], vmaxs[j], 5)
        cbar.set_ticks(custom_ticks)
        
        labels = [f"{t:.2f}" for t in custom_ticks]
        cbar.ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
        
        cbar.set_label(f'{metric} ($km^{{-1}}$)', fontsize=12, fontweight='bold')
        cbar.outline.set_linewidth(0.8)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, 'spatial_distribution_Jan2019_3Panel.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"🎉 3面板图已保存至: {save_path}")
    
    plt.show()
    plt.close()

if __name__ == "__main__":
    all_data = {}
    for year, file_path in zip(YEARS, FILES):
        data = get_grid_data(file_path)
        if data: all_data[year] = data
    
    if all_data:
        plot_combined_map(all_data, OUT_DIR)
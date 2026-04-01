import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader  # <--- 新增引用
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
YEARS = [2017, 2018, 2019]
FILES = [os.path.join(BASE_DIR, f"correction_{year}.nc") for year in YEARS]
OUT_DIR = "/home/jjxiong/figure/DL/spatial_summary_3Years_2Rows" 
SHP_PATH = "/home/jjxiong/world/world.shp"  # <--- 本地 Shapefile 路径

HEIGHT_THRESHOLD = 6.0
MIN_SAMPLES = 1

def get_grid_data(nc_file_path):
    """读取并计算单个年份(全年)的网格数据"""
    print(f"📖 处理文件: {os.path.basename(nc_file_path)} ...")
    if not os.path.exists(nc_file_path):
        print(f"❌ 文件不存在: {nc_file_path}")
        return None

    ds = xr.open_dataset(nc_file_path)
    
    # 提取数据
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
    return {'lats': unique_lats, 'lons': unique_lons, 
            'Target': grid_target, 'Prediction': grid_prediction}

def ceil_decimal(value, precision=2):
    factor = 10 ** precision
    return np.ceil(value * factor) / factor

def plot_combined_map(data_store, output_dir):
    if not data_store: return
    
    # 2行 x 3列
    fig, axes = plt.subplots(2, 3, figsize=(18, 8.5), 
                             subplot_kw={'projection': ccrs.PlateCarree()})
    
    plt.subplots_adjust(left=0.08, right=0.88, top=0.92, bottom=0.05, 
                    wspace=0.05, hspace=0.05)

    metrics_rows = ['Target', 'Prediction']
    
    # 统一色标范围
    all_vals = []
    for d in data_store.values():
        all_vals.extend([d['Target'].flatten(), d['Prediction'].flatten()])
    all_vals = np.concatenate(all_vals)
    
    raw_max_val = np.nanpercentile(np.abs(all_vals), 98)
    nice_val = ceil_decimal(raw_max_val, 2)
    vmin_common, vmax_common = -nice_val, nice_val

    cmaps = ['RdBu_r', 'RdBu_r'] 
    last_mesh = None 

    # ================= 预加载 Shapefile (性能优化) =================
    # 为了避免在循环中重复读取文件6次，我们在循环外读取一次几何体
    shp_geoms = []
    try:
        reader = shpreader.Reader(SHP_PATH)
        shp_geoms = list(reader.geometries())
        print(f"✅ 成功加载本地国界线数据: {SHP_PATH}")
    except Exception as e:
        print(f"⚠️ Shapefile 加载失败: {e}，将回退到默认边界。")

    # ================= 绘图循环 =================
    for i, metric in enumerate(metrics_rows):
        for j, year in enumerate(YEARS):
            
            data = data_store[year]
            if data is None: continue
            
            ax = axes[i, j]
            
            lons, lats = data['lons'], data['lats']
            X, Y = np.meshgrid(lons, lats)
            
            ax.set_extent([70, 150, 0, 60], crs=ccrs.PlateCarree())
            
            # --- 核心修改：ACP 风格边界叠加策略 ---
            
            # 1. 绘制海岸线 (主视觉，物理边界)
            # 颜色较深 (#202020)，线条稍粗 (0.8)，层级较高 (zorder=10)
            ax.add_feature(cfeature.COASTLINE.with_scale('50m'), 
                           linewidth=0.8, edgecolor='#202020', zorder=10)
            
            # 2. 绘制国界线 (辅助视觉，政治边界)
            if shp_geoms:
                # 使用本地 Shapefile
                # 颜色较淡 (#B0B0B0)，线条较细 (0.4)，层级较低 (zorder=9)，放在海岸线下面
                shape_feature = cfeature.ShapelyFeature(shp_geoms, ccrs.PlateCarree())
                ax.add_feature(shape_feature, 
                               facecolor='none', 
                               edgecolor='#B0B0B0', 
                               linewidth=0.4, 
                               zorder=9)
            else:
                # 回退方案
                ax.add_feature(cfeature.BORDERS.with_scale('50m'), 
                               linestyle='-', linewidth=0.4, edgecolor='gray')
            # --------------------------------------

            # ---------------- 修改开始 ----------------
            gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.4, linestyle='--')
            
            # 1. 精准控制横坐标刻度位置 (80, 100, 120, 140)
            gl.xlocator = mticker.FixedLocator([80, 100, 120, 140])
            
            # 2. (可选) 如果想控制纵坐标间隔 (例如每10度一个: 0, 10, 20... 60)
            # gl.ylocator = mticker.FixedLocator(np.arange(0, 61, 10))

            # 3. 标签显示控制 (保持之前的逻辑)
            gl.top_labels = False
            gl.right_labels = False
            gl.left_labels = (j == 0)  # 只在第一列显示纬度
            gl.bottom_labels = (i == 1) # 只在最后一行显示经度
            
            # 4. 字体样式调整 (可选)
            gl.xlabel_style = {'size': 12, 'color': 'black'}
            gl.ylabel_style = {'size': 12, 'color': 'black'}
            # ---------------- 修改结束 ----------------
            
            mesh = ax.pcolormesh(X, Y, data[metric], 
                                 cmap=cmaps[i], 
                                 transform=ccrs.PlateCarree(),
                                 shading='nearest',
                                 vmin=vmin_common, vmax=vmax_common)
            last_mesh = mesh 
            
            # 标签设置
            if j == 0:
                label_text = metric 
                if metric == 'Target': label_text = "Target"
                if metric == 'Prediction': label_text = "Prediction"
                
                ax.text(-0.15, 0.5, label_text, transform=ax.transAxes, 
                        fontsize=20, rotation=90, 
                        verticalalignment='center', horizontalalignment='center')
            
            if i == 0:
                ax.set_title(str(year), fontsize=20, pad=15)

    # 动态对齐色棒 (Align Colorbar)
    if last_mesh:
        pos_top_right = axes[0, -1].get_position()
        pos_bottom_right = axes[-1, -1].get_position()
        
        cbar_left = pos_top_right.x1 + 0.02 
        cbar_bottom = pos_bottom_right.y0 
        cbar_width = 0.015 
        cbar_height = pos_top_right.y1 - pos_bottom_right.y0 
        
        cax_rect = [cbar_left, cbar_bottom, cbar_width, cbar_height]
        cax = fig.add_axes(cax_rect)
        
        cbar = plt.colorbar(last_mesh, cax=cax, orientation='vertical')
        
        custom_ticks = np.linspace(vmin_common, vmax_common, 5)
        cbar.set_ticks(custom_ticks)
        
        labels = [f"{t:.2f}" for t in custom_ticks]
        cbar.ax.set_yticklabels(labels, fontsize=12)
        cbar.set_label(f'Extinction Coefficient ($km^{{-1}}$)', fontsize=14)
        cbar.outline.set_linewidth(0.8)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, 'spatial_summary_2Rows_Shapefile.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"🎉 2行3列汇总图(含本地国界线)已保存至: {save_path}")
    
    plt.close()

if __name__ == "__main__":
    all_data = {}
    for year, file_path in zip(YEARS, FILES):
        data = get_grid_data(file_path)
        if data: all_data[year] = data
    
    if all_data:
        plot_combined_map(all_data, OUT_DIR)
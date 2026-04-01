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
# 🔥 修改 1: 恢复为 3 年
YEARS = [2017, 2018, 2019]
FILES = [os.path.join(BASE_DIR, f"correction_{year}.nc") for year in YEARS]
# 🔥 修改 输出路径名
OUT_DIR = "/home/jjxiong/figure/DL/spatial_summary_3Years_5Panel"

HEIGHT_THRESHOLD = 2.0
# 🔥 修改 2: 提高最小样本数阈值 (因为是全年数据，数据量大，要求更严谨)
MIN_SAMPLES = 1
# TARGET_MONTH = 1 # 不再需要指定月份

def get_grid_data(nc_file_path):
    """读取并计算单个年份(全年)的网格数据"""
    print(f"📖 处理文件: {os.path.basename(nc_file_path)} ...")
    if not os.path.exists(nc_file_path):
        print(f"❌ 文件不存在: {nc_file_path}")
        return None

    ds = xr.open_dataset(nc_file_path)

    # 🔥 修改 3: 移除月份筛选逻辑，直接使用全部数据
    # jan_mask = ds['month'].values == TARGET_MONTH
    # ds_subset = ds.isel(sample=jan_mask)

    print(f"   全年样本数: {ds.sizes['sample']}")

    # 提取数据 (直接用 ds)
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
    grid_r = np.full((n_lat, n_lon), np.nan)
    grid_nrmse = np.full((n_lat, n_lon), np.nan)
    grid_bias = np.full((n_lat, n_lon), np.nan)

    lat_sample_rounded = np.round(lat_sample, 2)
    lon_sample_rounded = np.round(lon_sample, 2)

    for i, lat in enumerate(unique_lats):
        for j, lon in enumerate(unique_lons):
            mask = (lat_sample_rounded == lat) & (lon_sample_rounded == lon)
            if not np.any(mask): continue

            t_grid = target_all[mask][:, layer_indices]
            p_grid = prediction_all[mask][:, layer_indices]

            rs, nrmses, biases, targets, preds = [], [], [], [], []

            for k in range(t_grid.shape[1]):
                t_layer = t_grid[:, k]
                p_layer = p_grid[:, k]
                valid = ~np.isnan(t_layer) & ~np.isnan(p_layer)

                if np.sum(valid) < MIN_SAMPLES: continue

                t_v, p_v = t_layer[valid], p_layer[valid]

                obs_max = np.max(t_v)
                obs_min = np.min(t_v)
                obs_range = obs_max - obs_min
                rmse_val = np.sqrt(np.mean((p_v - t_v)**2))

                if obs_range > 1e-5:
                    nrmse_val = (rmse_val / obs_range) * 100
                else:
                    nrmse_val = np.nan

                rs.append(np.corrcoef(t_v, p_v)[0, 1])
                nrmses.append(nrmse_val)
                biases.append(np.mean(p_v - t_v))
                targets.append(np.mean(t_v))
                preds.append(np.mean(p_v))

            if rs:
                # 处理可能出现的 NaN R值 (方差为0时)
                r_mean = np.nanmean(rs)
                grid_r[i, j] = np.nan_to_num(r_mean, nan=0.0)

                grid_nrmse[i, j] = np.nanmean(nrmses)
                grid_bias[i, j] = np.nanmean(biases)
                grid_target[i, j] = np.nanmean(targets)
                grid_prediction[i, j] = np.nanmean(preds)

    ds.close()
    return {'lats': unique_lats, 'lons': unique_lons,
            'Target': grid_target, 'Prediction': grid_prediction,
            'R': grid_r, 'NRMSE': grid_nrmse, 'Bias': grid_bias}

def ceil_decimal(value, precision=2):
    factor = 10 ** precision
    return np.ceil(value * factor) / factor

def plot_combined_map(data_store, output_dir):
    if not data_store: return

    # 🔥 修改 4: 改为 3行5列，调整画布大小
    fig, axes = plt.subplots(3, 5, figsize=(26, 15),
                             subplot_kw={'projection': ccrs.PlateCarree()})
    # 调整间距，为左侧年份标签和底部色棒留空间
    plt.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.12, wspace=0.12, hspace=0.15)

    # 🔥 修改 5: 计算所有年份的全局统一色标范围
    # Target 和 Prediction 必须共用一个 Scale
    all_target_global = np.concatenate([d['Target'].flatten() for d in data_store.values()])
    all_pred_global = np.concatenate([d['Prediction'].flatten() for d in data_store.values()])
    # 合并两者找最大绝对值
    all_val_global = np.concatenate([all_target_global, all_pred_global])
    raw_max_val = np.nanpercentile(np.abs(all_val_global), 98)
    nice_val = ceil_decimal(raw_max_val, 2)
    vmin_common, vmax_common = -nice_val, nice_val

    # 其他指标范围 (R, NRMSE, Bias)
    all_r_global = np.concatenate([d['R'].flatten() for d in data_store.values()])
    all_nrmse_global = np.concatenate([d['NRMSE'].flatten() for d in data_store.values()])
    all_bias_global = np.concatenate([d['Bias'].flatten() for d in data_store.values()])

    vmin_r, vmax_r = 0.0, 1.0

    raw_max_nrmse = np.nanpercentile(all_nrmse_global, 96)
    vmax_nrmse = ceil_decimal(raw_max_nrmse, 0)
    vmin_nrmse = 0.0

    raw_max_bias = np.nanpercentile(np.abs(all_bias_global), 98)
    nice_bias = ceil_decimal(raw_max_bias, 2)
    vmin_bias, vmax_bias = -nice_bias, nice_bias

    # 定义 5 列指标及其范围和色盘
    metrics = ['Target', 'Prediction', 'R', 'NRMSE', 'Bias']
    # 注意：Target 和 Prediction 使用相同的 global vmin/vmax
    vmins = [vmin_common, vmin_common, vmin_r, vmin_nrmse, vmin_bias]
    vmaxs = [vmax_common, vmax_common, vmax_r, vmax_nrmse, vmax_bias]
    cmaps = ['RdBu_r', 'RdBu_r', 'RdYlBu_r', 'viridis', 'RdBu_r']

    # 🔥 修改 6: 双重循环 (年份 x 指标)
    for i, year in enumerate(YEARS):
        data = data_store[year]
        if data is None: continue

        lons, lats = data['lons'], data['lats']
        X, Y = np.meshgrid(lons, lats)

        for j, metric in enumerate(metrics):
            ax = axes[i, j]

            ax.set_extent([70, 150, 0, 60], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.6, edgecolor='black')
            ax.add_feature(cfeature.BORDERS.with_scale('50m'), linestyle='-', linewidth=0.4, edgecolor='gray')

            gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.4, linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            # 只在第一列显示经度标签
            gl.left_labels = (j == 0)
            # 只在最后一行显示纬度标签
            gl.bottom_labels = (i == len(YEARS) - 1)

            mesh = ax.pcolormesh(X, Y, data[metric],
                                 cmap=cmaps[j],
                                 transform=ccrs.PlateCarree(),
                                 shading='nearest',
                                 vmin=vmins[j], vmax=vmaxs[j])

            # 🔥 修改 7: 添加年份标签 (在每行的最左侧)
            if j == 0:
                ax.text(-0.25, 0.5, str(year), transform=ax.transAxes,
                        fontsize=18, fontweight='bold', rotation=90,
                        verticalalignment='center')

            # 🔥 修改 8: 添加指标标题 (只在第一行)
            if i == 0:
                if metric == 'Target':
                    title_text = "Target (True Residual)"
                elif metric == 'Prediction':
                    title_text = "Prediction (Model Output)"
                elif metric == 'NRMSE':
                    title_text = "NRMSE (%)"
                else:
                    title_text = metric
                ax.set_title(title_text, fontsize=16, fontweight='bold', pad=10)

            # 🔥 修改 9: 添加色棒 (只在最后一行)
            if i == len(YEARS) - 1:
                pos = ax.get_position()
                cbar_height = 0.02
                pad = 0.06
                cbar_bottom = pos.y0 - pad - cbar_height

                cax = fig.add_axes([pos.x0, cbar_bottom, pos.width, cbar_height])
                cbar = plt.colorbar(mesh, cax=cax, orientation='horizontal')

                custom_ticks = np.linspace(vmins[j], vmaxs[j], 5)
                cbar.set_ticks(custom_ticks)

                if metric in ['Bias', 'Target', 'Prediction']:
                    labels = [f"{t:.2f}" for t in custom_ticks]
                elif metric == 'NRMSE':
                    labels = [f"{t:.1f}" for t in custom_ticks]
                else:
                    labels = [f"{t:.1f}" for t in custom_ticks]

                cbar.ax.set_xticklabels(labels, fontsize=12, fontweight='bold')

                # 在色棒下方添加标签
                if metric == 'NRMSE':
                    cbar.set_label('NRMSE (% of Range)', fontsize=12, fontweight='bold')
                else:
                    cbar.set_label(metric, fontsize=12, fontweight='bold')

                cbar.outline.set_linewidth(0.8)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, 'spatial_distribution_3Years_5Panel.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"🎉 3年x5面板汇总图已保存至: {save_path}")

    plt.close()

if __name__ == "__main__":
    all_data = {}
    # 循环处理所有年份
    for year, file_path in zip(YEARS, FILES):
        data = get_grid_data(file_path)
        if data: all_data[year] = data

    if all_data:
        plot_combined_map(all_data, OUT_DIR)
    else:
        print("❌ 没有有效数据，无法绘图")
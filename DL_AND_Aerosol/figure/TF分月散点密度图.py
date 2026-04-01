import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import matplotlib.colors as colors
import matplotlib as mpl
import os

# ================= 🎨 ACP 期刊风格全局配置 =================
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
mpl.rcParams['mathtext.fontset'] = 'stixsans'
mpl.rcParams['axes.linewidth'] = 0.8
mpl.rcParams['xtick.major.width'] = 0.8
mpl.rcParams['ytick.major.width'] = 0.8
mpl.rcParams['font.size'] = 12

# ================= ⚙️ 用户配置区域 =================
BASE_DIR = "/data2/jjxiong/TF_GC_outputdata/correction"
OUTPUT_DIR = "/home/jjxiong/figure/DL/monthly_residuals"
YEARS = [2017, 2018, 2019]

# 残差图范围 (根据需要调整，例如 -1.5 到 1.5)
LIMITS = (-1.5, 1.5)

# 色棒范围 (上限 10^5)
DENSITY_VMIN = 1
DENSITY_VMAX = 1e5

def get_monthly_data(ds, month_idx):
    """提取指定月份的 True Residual 和 Predicted Residual"""
    # month 维度是 (sample,)
    # target/prediction 维度是 (sample, layer)
    mask = (ds['month'].values == month_idx)
    
    if np.sum(mask) == 0:
        return None, None
        
    t_data = ds['target'].values[mask, :]
    p_data = ds['prediction'].values[mask, :]
    
    t_flat = t_data.flatten()
    p_flat = p_data.flatten()
    
    valid = ~(np.isnan(t_flat) | np.isnan(p_flat))
    return t_flat[valid], p_flat[valid]

def calculate_stats(x, y):
    if len(x) < 2: return np.nan, np.nan, np.nan, 0
    r_value = np.corrcoef(x, y)[0, 1]
    mae = np.mean(np.abs(y - x))
    rmse = np.sqrt(np.mean((y - x)**2))
    return r_value, mae, rmse, len(x)

def plot_monthly_residuals(year, nc_file, output_dir):
    """绘制单一年份 12 个月的残差图"""
    if not os.path.exists(nc_file):
        print(f"❌ File not found: {nc_file}")
        return

    print(f"📖 Processing {year}...")
    ds = xr.open_dataset(nc_file)
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    plt.subplots_adjust(left=0.08, right=0.90, top=0.92, bottom=0.08, wspace=0.15, hspace=0.15)
    
    cmap = 'jet'
    norm = colors.LogNorm(vmin=DENSITY_VMIN, vmax=DENSITY_VMAX)
    last_img = None
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    for i in range(3):
        for j in range(4):
            month_idx = i * 4 + j + 1
            ax = axes[i, j]
            ax.set_aspect('equal') # 强制正方形
            
            x_val, y_val = get_monthly_data(ds, month_idx)
            
            if x_val is None or len(x_val) < 10:
                ax.text(0.5, 0.5, "No Data", ha='center', va='center')
                continue
            
            # 🔥 关键: cmin=1 去除背景色
            h, xedges, yedges, img = ax.hist2d(x_val, y_val, 
                                               bins=120, 
                                               range=[LIMITS, LIMITS], 
                                               cmap=cmap, 
                                               norm=norm,
                                               cmin=1)
            last_img = img
            
            # 辅助线
            ax.axhline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
            ax.axvline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
            ax.plot(LIMITS, LIMITS, 'k--', linewidth=1.0, alpha=0.6)
            
            # 拟合线与方程
            slope, intercept, r_val, p_val, std_err = stats.linregress(x_val, y_val)
            reg_y = slope * np.array(LIMITS) + intercept
            ax.plot(LIMITS, reg_y, 'r-', linewidth=1.5, alpha=0.9)
            
            r, mae, rmse, n = calculate_stats(x_val, y_val)
            sign = '+' if intercept >= 0 else '-'
            equation = f"y={slope:.2f}x{sign}{abs(intercept):.2f}"
            
            stats_text = (f'{equation}\n'
                          f'R={r:.3f}\n'
                          f'MAE={mae:.3f}\n'
                          f'RMSE={rmse:.3f}')
            
            ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='silver'))
            
            ax.set_title(month_names[month_idx-1], fontsize=14, pad=8)
            ax.set_xlim(LIMITS)
            ax.set_ylim(LIMITS)
            
            if j == 0: ax.set_ylabel("Predicted Residual ($km^{-1}$)", fontsize=12)
            else: ax.set_yticklabels([])
            
            if i == 2: ax.set_xlabel("True Residual ($km^{-1}$)", fontsize=12)
            else: ax.set_xticklabels([])
            
            ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
            
    ds.close()
    
    fig.suptitle(f"{year}", fontsize=22, y=0.96)
    
    # ================= 🎨 绘制统一色棒 =================
    if last_img:
        cax_rect = [0.91, 0.15, 0.015, 0.7]
        cax = fig.add_axes(cax_rect)
        cbar = plt.colorbar(last_img, cax=cax)
        
        # 🔥 关键: 强制显示刻度 10^0 到 10^5
        ticks = np.logspace(0, int(np.log10(DENSITY_VMAX)), int(np.log10(DENSITY_VMAX)) + 1)
        cbar.set_ticks(ticks)
        cbar.ax.set_yticklabels([f"$10^{int(np.log10(t))}$" for t in ticks])
        
        cbar.set_label('Count Density', fontsize=14)
        cbar.outline.set_linewidth(0.8)
        
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f"Monthly_Residuals_{year}_ACP.png")
        plt.savefig(save_path, dpi=400, bbox_inches='tight', facecolor='white')
        print(f"🎉 Saved: {save_path}")
    
    plt.close()

if __name__ == "__main__":
    for year in YEARS:
        nc_path = os.path.join(BASE_DIR, f"correction_{year}.nc")
        plot_monthly_residuals(year, nc_path, OUTPUT_DIR)
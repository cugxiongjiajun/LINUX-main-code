# ------------------------------------
# @ project     : scatter_ec_3years_summary
# @ Author      : JJXiong (Modified by Assistant)
# @ Time        : 2025/11/18
# ------------------------------------

import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import matplotlib.colors as colors
from matplotlib import rcParams
import matplotlib as mpl
import os

# ================= 🎨 1. ACP 风格全局配置 =================
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Arial'
mpl.rcParams['mathtext.it'] = 'Arial:italic'
mpl.rcParams['axes.linewidth'] = 1.0        # 边框稍粗，更有质感
mpl.rcParams['xtick.major.width'] = 1.0
mpl.rcParams['ytick.major.width'] = 1.0
mpl.rcParams['xtick.direction'] = 'in'      # 刻度朝内 (ACP 风格)
mpl.rcParams['ytick.direction'] = 'in'
mpl.rcParams['xtick.major.size'] = 4
mpl.rcParams['ytick.major.size'] = 4

# ================= ⚙️ 配置区域 =================
BASE_PATH = "/data2/jjxiong/TF_GC_outputdata"
YEARS = [2017, 2018, 2019]
EXP_MAP = {2017: 'exp21', 2018: 'exp22', 2019: 'exp23'}
OUTPUT_DIR = "/home/jjxiong/figure/DL/scatter_summary"
XLIM = (0, 1)
YLIM = (0, 1)

def get_year_data(year):
    """读取指定年份的数据"""
    exp_id = EXP_MAP[year]
    input_nc_path = os.path.join(BASE_PATH, f"{exp_id}_cv", f"{exp_id}_cv_input_ec_Data.nc")
    corr_nc_path = os.path.join(BASE_PATH, f"{exp_id}_cv", f"correction_{year}.nc")
    
    print(f"📖 处理 {year} ({exp_id})...")
    if not os.path.exists(input_nc_path) or not os.path.exists(corr_nc_path):
        return None, None, None

    try:
        ds_in = xr.open_dataset(input_nc_path)
        if f'CAL_EC_{year}' in ds_in:
            cal_raw = ds_in[f'CAL_EC_{year}'].values
            gc_raw = ds_in[f'GC_EC_{year}'].values
        else:
            cal_raw = ds_in['CAL_EC_train'].values
            gc_raw = ds_in['GC_EC_train'].values
        ds_in.close()

        ds_corr = xr.open_dataset(corr_nc_path)
        pred_residual = ds_corr['prediction'].values
        ds_corr.close()

        gc_corrected = gc_raw - pred_residual
        return cal_raw.flatten(), gc_raw.flatten(), gc_corrected.flatten()
    except Exception as e:
        print(f"❌ 读取 {year} 数据出错: {e}")
        return None, None, None

def calculate_stats(x, y):
    mask = ~(np.isnan(x) | np.isnan(y))
    x_valid, y_valid = x[mask], y[mask]
    if len(x_valid) < 2: return np.nan, np.nan, np.nan, 0
    r_value = np.corrcoef(x_valid, y_valid)[0, 1]
    mae = np.mean(np.abs(y_valid - x_valid))
    rmse = np.sqrt(np.mean((y_valid - x_valid)**2))
    return r_value, mae, rmse, len(x_valid)

def plot_2rows_3cols_density(years_data, output_path):
    """
    绘制 2x3 面板 (ACP投稿美化版 - 正方形轴 + 固定色标)
    """
    # 调整figsize以适应正方形子图 (宽:高 ≈ 3:2)
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))

    # 调整间距
    plt.subplots_adjust(left=0.1, right=0.88, top=0.93, bottom=0.08, wspace=0.1, hspace=0.15)

    row_titles = ["Original", "Corrected"]

    cmap = 'rainbow'
    # 🔥 修改 3: 色棒最大值设为 1e6 (vmax=1e6)
    norm = colors.LogNorm(vmin=1, vmax=1e6)
    last_image = None

    for col_idx, year in enumerate(YEARS):
        cal_data, gc_raw, gc_corr = years_data[year]
        if cal_data is None: continue

        data_pairs = [(cal_data, gc_raw), (cal_data, gc_corr)]

        for row_idx, (x_val, y_val) in enumerate(data_pairs):
            ax = axes[row_idx, col_idx]

            # 🔥 修改 1: 强制横纵坐标轴等长 (正方形)
            ax.set_aspect('equal')

            mask = ~(np.isnan(x_val) | np.isnan(y_val))
            x_clean, y_clean = x_val[mask], y_val[mask]

            # 绘制密度图
            h, xedges, yedges, img = ax.hist2d(x_clean, y_clean,
                                               bins=150, 
                                               range=[XLIM, YLIM],
                                               cmap=cmap,
                                               norm=norm)
            last_image = img

            # 辅助线
            ax.plot(XLIM, YLIM, color='gray', linestyle='--', linewidth=1.0, alpha=0.8)

            # 线性回归
            slope, intercept, r_val, p_val, std_err = stats.linregress(x_clean, y_clean)
            reg_y = slope * np.array(XLIM) + intercept
            ax.plot(XLIM, reg_y, 'r-', linewidth=1.5, alpha=0.9, label='Fit')

            # 统计指标计算
            r, mae, rmse, n = calculate_stats(x_clean, y_clean)
            
            # 🔥 修改 2: 添加回归方程 y = kx + b
            # 判断截距正负号以优化显示
            sign = '+' if intercept >= 0 else '-'
            equation = f"y = {slope:.2f}x {sign} {abs(intercept):.2f}"
            
            stats_text = (f'{equation}\n'  # 把方程放在第一行
                          f'R = {r:.3f}\n'
                          f'MAE = {mae:.3f}\n'
                          f'RMSE = {rmse:.3f}\n'
                          f'N = {n:,}')

            # 统计框
            ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
                    fontsize=10.5, verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.5', 
                              facecolor='white', alpha=0.8, 
                              edgecolor='silver', linewidth=0.5))

            # 标题设置
            if row_idx == 0:
                ax.set_title(f"{year}", fontsize=18, pad=12)

            if row_idx == 1:
                ax.set_xlabel("CALIOP ($km^{-1}$)", fontsize=14)
            else:
                ax.set_xticklabels([])

            if col_idx == 0:
                ax.set_ylabel("GEOS-Chem ($km^{-1}$)", fontsize=14)
                # 行标题
                ax.text(-0.4, 0.5, row_titles[row_idx], transform=ax.transAxes,
                        fontsize=16, rotation=90,
                        verticalalignment='center', horizontalalignment='center')
            else:
                ax.set_yticklabels([])

            ax.set_xlim(XLIM)
            ax.set_ylim(YLIM)
            ax.grid(True, linestyle=':', linewidth=0.5, color='gray', alpha=0.5)

    # ================= 🎨 添加统一色棒 =================
    if last_image:
        # 动态计算位置
        pos_top_right = axes[0, -1].get_position()
        pos_bottom_right = axes[-1, -1].get_position()
        
        # 因为设了 aspect='equal'，子图的实际宽度可能小于 axes 分配的宽度
        # 所以我们需要稍微小心一点定位色棒，将其靠在最右边子图的旁边
        
        cbar_left = pos_top_right.x1 + 0.02
        cbar_bottom = pos_bottom_right.y0
        cbar_width = 0.015
        cbar_height = pos_top_right.y1 - pos_bottom_right.y0

        cax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])
        
        cbar = plt.colorbar(last_image, cax=cax)
        cbar.set_label('Number of Points', fontsize=14, labelpad=10)
        cbar.ax.tick_params(labelsize=11)
        cbar.outline.set_linewidth(0.8)

    # 保存
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        save_path = os.path.join(output_path, "Scatter_Density_Square_FixedScale.png")
        plt.savefig(save_path, dpi=400, bbox_inches='tight', facecolor='white')
        print(f"🎉 修正图已保存至: {save_path}")
    
    plt.close()

def plot_acp_style(years_data, output_path):
    # 宽:高 = 12:9 英寸，适合双栏排版
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.5), sharex=True, sharey=True)
    
    # 紧凑布局
    plt.subplots_adjust(left=0.08, right=0.90, top=0.92, bottom=0.10, wspace=0.08, hspace=0.08)

    row_titles = ["Original", "Corrected"]
    cmap = get_density_cmap()
    norm = colors.LogNorm(vmin=1, vmax=1e5) # 调整 vmax 避免过度饱和
    
    # 面板编号 (a), (b), (c)...
    panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

    last_image = None

    for col_idx, year in enumerate(YEARS):
        cal_data, gc_raw, gc_corr = years_data[year]
        if cal_data is None: continue

        data_pairs = [(cal_data, gc_raw), (cal_data, gc_corr)]

        for row_idx, (x_val, y_val) in enumerate(data_pairs):
            ax = axes[row_idx, col_idx]
            
            # 获取当前面板编号
            panel_idx = row_idx * 3 + col_idx
            
            mask = ~(np.isnan(x_val) | np.isnan(y_val))
            x_clean, y_clean = x_val[mask], y_val[mask]

            # 1. 绘制密度图
            h, xedges, yedges, img = ax.hist2d(x_clean, y_clean,
                                               bins=100, 
                                               range=[XLIM, YLIM],
                                               cmap=cmap,
                                               norm=norm)
            last_image = img

            # 2. 绘制参考线
            ax.plot(XLIM, YLIM, color='k', linestyle='--', linewidth=0.8, alpha=0.6)

            # 3. 绘制拟合线
            slope, intercept, r_val, p_val, std_err = stats.linregress(x_clean, y_clean)
            reg_y = slope * np.array(XLIM) + intercept
            ax.plot(XLIM, reg_y, color='#d62728', linestyle='-', linewidth=1.5, alpha=0.9)

            # ================= 🔧 修正重叠问题的核心部分 =================
            
            # 4. 面板编号 (a), (b)... 保持在左上角顶点
            # zorder=10 确保它浮在最上层
            ax.text(0.03, 0.97, panel_labels[panel_idx], transform=ax.transAxes,
                    fontsize=14, va='top', ha='left', zorder=10)

            # 5. 统计数据框 (向下移动)
    
            r, mae, rmse, n = calculate_stats(x_clean, y_clean)
            sign = '+' if intercept >= 0 else '-'
            
            stats_text = (f"$y = {slope:.2f}x {sign} {abs(intercept):.2f}$\n"
                          f"$R = {r:.3f}$\n"
                          f"MAE = {mae:.3f}\n"
                          f"RMSE = {rmse:.3f}\n"
                          f"$N = {n:,}$")

            ax.text(0.03, 0.90, stats_text, transform=ax.transAxes,
                    fontsize=10, 
                    verticalalignment='top',   # 顶部对齐
                    horizontalalignment='left', 
                    bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=2))
            
            # ==========================================================

            # 6. 设置网格
            ax.grid(True, linestyle='-', linewidth=0.3, color='gray', alpha=0.2)

            # 7. 标题处理
            if row_idx == 0:
                ax.set_title(f"{year}", fontsize=14, pad=8)
            
            # 行标签 (Original/Corrected) - 放在最右侧或者最左侧
            if col_idx == 0:
                ax.text(-0.25, 0.5, row_titles[row_idx], transform=ax.transAxes,
                        fontsize=14, rotation=90,
                        va='center', ha='center')

    # 设置轴标签 (只在边缘设置)
    for ax in axes[-1, :]:
        ax.set_xlabel("CALIOP EC ($\mathrm{km}^{-1}$)", fontsize=12)
    for ax in axes[:, 0]:
        ax.set_ylabel("GEOS-Chem EC ($\mathrm{km}^{-1}$)", fontsize=12)

    # ================= 🎨 统一色棒 =================
    if last_image:
        # 在右侧添加色棒轴
        pos_top = axes[0, -1].get_position()
        pos_bot = axes[-1, -1].get_position()
        
        cbar_left = pos_top.x1 + 0.02
        cbar_height = pos_top.y1 - pos_bot.y0
        cbar_ax = fig.add_axes([cbar_left, pos_bot.y0, 0.015, cbar_height])
        
        cbar = plt.colorbar(last_image, cax=cbar_ax)
        cbar.set_label('Number of Points', fontsize=12, labelpad=5)
        cbar.ax.tick_params(labelsize=10)

    # 保存
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        save_path = os.path.join(output_path, "Scatter_ACP_Final.png")
        # 建议保存为 PDF 或 EPS 用于最终投稿
        plt.savefig(save_path, dpi=400, bbox_inches='tight')
        plt.savefig(os.path.join(output_path, "Scatter_ACP_Final.pdf"), bbox_inches='tight')
        print(f"🎉 ACP 投稿级图表已保存至: {save_path}")
    
    plt.close()
    
def calculate_stats(x, y):
    mask = ~(np.isnan(x) | np.isnan(y))
    x_valid, y_valid = x[mask], y[mask]
    if len(x_valid) < 2: return np.nan, np.nan, np.nan, 0
    r_value = np.corrcoef(x_valid, y_valid)[0, 1]
    mae = np.mean(np.abs(y_valid - x_valid))
    rmse = np.sqrt(np.mean((y_valid - x_valid)**2))
    return r_value, mae, rmse, len(x_valid)

def get_density_cmap():
    """
    创建适合科学论文的密度色标：
    白色(背景) -> 蓝色(低) -> 绿色 -> 黄色 -> 红色(高)
    """
    # 定义颜色节点：(位置, 颜色)
    cdict = {
        'red':   ((0.0, 1.0, 1.0), (0.001, 1.0, 0.0), (0.35, 0.0, 0.0), (0.66, 1.0, 1.0), (1.0, 0.6, 0.6)),
        'green': ((0.0, 1.0, 1.0), (0.001, 1.0, 0.0), (0.15, 1.0, 1.0), (0.35, 1.0, 1.0), (0.66, 1.0, 1.0), (1.0, 0.0, 0.0)),
        'blue':  ((0.0, 1.0, 1.0), (0.001, 1.0, 1.0), (0.15, 1.0, 1.0), (0.35, 0.0, 0.0), (1.0, 0.0, 0.0))
    }
    # 也可以直接用 mpl.cm.jet 并将底层设为白色，这里为了美观用自定义
    # 简单方案：使用 'WhBlGrYeRe' (White-Blue-Green-Yellow-Red)
    colors_list = ['#ffffff', '#2c7bb6', '#abd9e9', '#ffffbf', '#fdae61', '#d7191c']
    cmap = colors.LinearSegmentedColormap.from_list('ACP_Density', colors_list, N=256)
    return cmap
# ================= 🚀 主程序 =================
if __name__ == "__main__":
    all_data = {}
    print("🚀 开始读取数据...")
    for year in YEARS:
        cal, gc_raw, gc_corr = get_year_data(year)
        if cal is not None:
            all_data[year] = (cal, gc_raw, gc_corr)
    
    #if all_data:
    #    plot_2rows_3cols_density(all_data, OUTPUT_DIR)
    #else:
    #    print("❌ 没有读取到有效数据。")
    plot_acp_style(all_data, OUTPUT_DIR)
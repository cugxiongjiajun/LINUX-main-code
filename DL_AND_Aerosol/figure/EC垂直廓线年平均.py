import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as colors
import matplotlib as mpl
import os
import glob
from tqdm import tqdm  # 用于显示进度条

# ================= 🎨 ACP 期刊风格全局配置 =================
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
mpl.rcParams['mathtext.fontset'] = 'stixsans'
mpl.rcParams['axes.linewidth'] = 1.0        # 坐标轴线宽
mpl.rcParams['xtick.major.width'] = 1.0     # 刻度线宽
mpl.rcParams['ytick.major.width'] = 1.0
mpl.rcParams['xtick.direction'] = 'in'      # 刻度朝内
mpl.rcParams['ytick.direction'] = 'in'
mpl.rcParams['font.size'] = 14              # 字体大小

# ================= ⚙️ 配置区域 =================
BASE_DIR = "/data2/jjxiong/TF_GC_outputdata/resample"
YEARS = [2017, 2018, 2019]

# 文件夹映射
EXP_MAP = {
    2017: 'exp21_cv',
    2018: 'exp22_cv',
    2019: 'exp23_cv'
}

# 子文件夹名称
SUB_DIR = "v28"

def get_yearly_profile_stats(year):
    """
    计算指定年份的年平均垂直廓线和标准差
    """
    exp_folder = EXP_MAP[year]
    search_path = os.path.join(BASE_DIR, exp_folder, SUB_DIR, f"TF-GC-outputdata-EC-{year}*-v28.nc")
    files = sorted(glob.glob(search_path))
    
    print(f"📖 正在处理 {year} 年 (共找到 {len(files)} 个文件)...")
    
    if not files:
        print(f"❌ 未找到文件: {search_path}")
        return None

    # 用于存储每天的平均廓线
    daily_profiles_cal = []
    daily_profiles_gc = []
    daily_profiles_tf = []
    altitude_levels = None

    # 循环读取文件 (为了节省内存，我们先算日平均，再算年平均)
    for f in tqdm(files, desc=f"Reading {year}"):
        try:
            with xr.open_dataset(f) as ds:
                # 获取高度层 (只读一次)
                if altitude_levels is None:
                    altitude_levels = ds['al'].values
                
                # 读取变量
                # 原始维度: (time, lon, lat, altitude) -> 或者是 (time, altitude, lat, lon)?
                # 根据您的ncdump: EC_cal(time, lon, lat, altitude)
                
                # 计算该文件的空间和时间平均 -> 得到 (altitude,)
                # 注意：使用 nanmean 忽略缺测值
                prof_cal = np.nanmean(ds['EC_cal'].values, axis=(0, 1, 2))
                prof_gc = np.nanmean(ds['EC_gc'].values, axis=(0, 1, 2))
                prof_tf = np.nanmean(ds['EC_tf'].values, axis=(0, 1, 2))
                
                daily_profiles_cal.append(prof_cal)
                daily_profiles_gc.append(prof_gc)
                daily_profiles_tf.append(prof_tf)
                
        except Exception as e:
            print(f"⚠️ 读取错误 {os.path.basename(f)}: {e}")
            continue

    # 将列表转换为数组: (days, altitude)
    arr_cal = np.array(daily_profiles_cal)
    arr_gc = np.array(daily_profiles_gc)
    arr_tf = np.array(daily_profiles_tf)
    
    # 计算年统计量: 平均值 (Mean) 和 标准差 (Std)
    stats = {
        'alt': altitude_levels,
        'cal_mean': np.nanmean(arr_cal, axis=0),
        'cal_std': np.nanstd(arr_cal, axis=0),
        'gc_mean': np.nanmean(arr_gc, axis=0),
        'gc_std': np.nanstd(arr_gc, axis=0),
        'tf_mean': np.nanmean(arr_tf, axis=0),
        'tf_std': np.nanstd(arr_tf, axis=0)
    }
    
    return stats

def plot_vertical_profiles(data_store, output_path=None):
    """
    绘制垂直廓线图 (ACP Style)
    """
    # 创建 1行3列 的布局
    fig, axes = plt.subplots(1, 3, figsize=(18, 8), sharey=True)
    plt.subplots_adjust(left=0.08, right=0.95, top=0.90, bottom=0.12, wspace=0.1)

    # 定义绘图样式
    # CALIOP (Obs): 黑色
    # GEOS-Chem (Model): 蓝色
    # Transformer (Corrected): 红色
    styles = {
        'CALIOP': {'color': 'black', 'label': 'CALIOP (Obs)', 'ls': '-'},
        'GEOS-Chem': {'color': '#1f77b4', 'label': 'GEOS-Chem (Ori)', 'ls': '-'},
        'Corrected': {'color': '#d62728', 'label': 'Corrected (TF)', 'ls': '-'}
    }
    # 定义标签列表
    labels_list = ['(a)', '(b)', '(c)']
    for i, year in enumerate(YEARS):
        ax = axes[i]
        d = data_store.get(year)
        
        if d is None:
            ax.text(0.5, 0.5, "No Data", ha='center')
            continue

        alt = d['alt']
        
        # 为了美观，通常去掉近地面的极其异常的高值（如果有），或者直接绘图
        # 这里假设数据质量已经控制好
        
        alpha_fill = 0.15
        ax.fill_betweenx(alt, d['cal_mean'] - d['cal_std']*0.5, d['cal_mean'] + d['cal_std']*0.5, 
                         color=styles['CALIOP']['color'], alpha=alpha_fill, edgecolor='none')
        ax.fill_betweenx(alt, d['gc_mean'] - d['gc_std']*0.5, d['gc_mean'] + d['gc_std']*0.5, 
                         color=styles['GEOS-Chem']['color'], alpha=alpha_fill, edgecolor='none')
        ax.fill_betweenx(alt, d['tf_mean'] - d['tf_std']*0.5, d['tf_mean'] + d['tf_std']*0.5, 
                         color=styles['Corrected']['color'], alpha=alpha_fill, edgecolor='none')

        # --- 绘制均值线 (Mean Lines) ---
        # 注意：plot(x, y) -> x是EC, y是高度
        l1, = ax.plot(d['cal_mean'], alt, color=styles['CALIOP']['color'], 
                      linestyle=styles['CALIOP']['ls'], linewidth=2.5, label=styles['CALIOP']['label'])
        
        l2, = ax.plot(d['gc_mean'], alt, color=styles['GEOS-Chem']['color'], 
                      linestyle=styles['GEOS-Chem']['ls'], linewidth=2, label=styles['GEOS-Chem']['label'])
        
        l3, = ax.plot(d['tf_mean'], alt, color=styles['Corrected']['color'], 
                      linestyle=styles['Corrected']['ls'], linewidth=2.5, label=styles['Corrected']['label'])

        # --- 设置坐标轴 ---
        ax.set_ylim(0, 6)  
        ax.set_xlim(0, 0.16) # 如果需要固定X轴范围，请在这里设置
        
        # 标题和标签
        ax.set_title(f"{year}", fontsize=18, pad=15)
        ax.set_xlabel("Extinction Coefficient ($km^{-1}$)", fontsize=16)
        
        if i == 0:
            ax.set_ylabel("Height (km AGL)", fontsize=16)
        
        # 网格
        ax.grid(True, linestyle=':', linewidth=0.5, color='gray', alpha=0.6)
        
        # 图例 (只在第一个图显示，或者在图外显示)
        if i == 0:
            ax.legend(handles=[l1, l2, l3], loc='upper right', frameon=False, fontsize=14)
        
        ax.text(0.04, 0.96, labels_list[i], transform=ax.transAxes, 
                fontsize=18, fontweight='bold', va='top', ha='left',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=3))

    # 保存图片
    if output_path:
        # os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"🎉 垂直廓线图已保存至: {output_path}")
    
    plt.show()

# ================= 🚀 主程序 =================
if __name__ == "__main__":
    
    # 1. 计算每一年的数据
    all_year_data = {}
    
    for year in YEARS:
        stats_res = get_yearly_profile_stats(year)
        if stats_res:
            all_year_data[year] = stats_res
            
            alt = stats_res['alt']
            # 1. 找到 0-1 km 高度的索引 (假设高度单位是 km)
            # 注意：取决于你的高度数组顺序，如果是从地面到高空，通常是前几个索引
            idx_1km = np.where((alt >= 0) & (alt <= 1.0))[0]
            
            # 2. 获取该高度层的平均廓线数据
            cal_1km = stats_res['cal_mean'][idx_1km]
            gc_1km = stats_res['gc_mean'][idx_1km]
            tf_1km = stats_res['tf_mean'][idx_1km]
            
            # 3. 计算平均绝对偏差 (Mean Absolute Bias) 或 简单平均偏差 (Mean Bias)
            # 这里建议用绝对偏差来衡量“误差的大小”
            bias_gc = np.mean(np.abs(gc_1km - cal_1km))
            bias_tf = np.mean(np.abs(tf_1km - cal_1km))
            
            # 4. 计算减少比例
            reduction_percent = (bias_gc - bias_tf) / bias_gc * 100
            
            print(f"📊 [{year}年] 0-1km 统计:")
            print(f"   - 原始误差 (GC Bias): {bias_gc:.4f}")
            print(f"   - 修正误差 (TF Bias): {bias_tf:.4f}")
            print(f"   - ✅ 误差减少比例: {reduction_percent:.2f}%")
            print("-" * 30)
            
    # 2. 绘图
    output_img = "/home/jjxiong/figure/DL/Vertical_Profile_3Years_ACP.png"
    # 确保输出目录存在
    dir_name = os.path.dirname(output_img)
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)

    if all_year_data:
        plot_vertical_profiles(all_year_data, output_img)
    else:
        print("❌ 没有读取到有效数据，无法绘图。")
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
from tqdm import tqdm
import matplotlib.ticker as ticker

# ================= ⚙️ 配置区域 =================
BASE_DIR = "/data2/jjxiong/TF_GC_outputdata/resample"
YEARS = [2017, 2018, 2019]  # 现在我们要跑三年
SUB_DIR = "v28"

# 文件夹映射
EXP_MAP = {
    2017: 'exp21_cv',
    2018: 'exp22_cv',
    2019: 'exp23_cv'
}

# 🎨 阈值设置：从 0.005 开始
THRESHOLDS = np.unique(np.concatenate([
    np.arange(0.005, 0.055, 0.005), 
    np.arange(0.06, 0.21, 0.02)
]))

# 采样率
SAMPLE_RATE = 1.0 

def load_flattened_data(year):
    """
    读取指定年份的所有格点数据，并展平为一维数组。
    """
    exp_folder = EXP_MAP[year]
    search_path = os.path.join(BASE_DIR, exp_folder, SUB_DIR, f"TF-GC-outputdata-EC-{year}*-v28.nc")
    files = sorted(glob.glob(search_path))
    
    print(f"📖 [数据加载] 正在读取 {year} 年 (共 {len(files)} 个文件)...")
    
    all_cal = []
    all_gc = []
    all_tf = []
    
    for f in tqdm(files, desc=f"Loading {year}"):
        try:
            with xr.open_dataset(f) as ds:
                cal_data = ds['EC_cal'].values.flatten()
                gc_data = ds['EC_gc'].values.flatten()
                tf_data = ds['EC_tf'].values.flatten()
                
                valid_mask = ~np.isnan(cal_data) & ~np.isnan(gc_data) & ~np.isnan(tf_data)
                
                if SAMPLE_RATE < 1.0:
                    n_samples = int(np.sum(valid_mask) * SAMPLE_RATE)
                    if n_samples > 0:
                        valid_indices = np.where(valid_mask)[0]
                        chosen_indices = np.random.choice(valid_indices, n_samples, replace=False)
                        all_cal.append(cal_data[chosen_indices])
                        all_gc.append(gc_data[chosen_indices])
                        all_tf.append(tf_data[chosen_indices])
                else:
                    all_cal.append(cal_data[valid_mask])
                    all_gc.append(gc_data[valid_mask])
                    all_tf.append(tf_data[valid_mask])
                    
        except Exception as e:
            continue

    if not all_cal:
        return None, None, None

    print(f"🔄 正在合并 {year} 年数据...")
    arr_cal = np.concatenate(all_cal)
    arr_gc = np.concatenate(all_gc)
    arr_tf = np.concatenate(all_tf)
    
    return arr_cal, arr_gc, arr_tf

def calculate_sensitivity(cal, gc, tf, thresholds):
    """
    计算不同阈值下的 R 值和样本量
    """
    results = {
        'th': [],
        'r_gc': [],
        'r_tf': [],
        'sample_ratio': []
    }
    
    total_samples = len(cal) 
    
    for th in thresholds:
        mask = cal > th
        count = np.sum(mask)
        
        if count < 100: 
            continue
            
        c_sub = cal[mask]
        g_sub = gc[mask]
        t_sub = tf[mask]
        
        r_g = np.corrcoef(c_sub, g_sub)[0, 1]
        r_t = np.corrcoef(c_sub, t_sub)[0, 1]
        
        results['th'].append(th)
        results['r_gc'].append(r_g)
        results['r_tf'].append(r_t)
        results['sample_ratio'].append(count / total_samples * 100)
        
    return results

def plot_3years_sensitivity(all_results, output_path):
    """
    绘制 1x3 的子图 (2017, 2018, 2019)
    """
    # 设置绘图风格
    plt.style.use('default') 
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
    
    # 创建 1行3列 画布
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True) # sharey=True 让左轴刻度共享
    plt.subplots_adjust(wspace=0.15) # 调整子图间距

    # 定义颜色
    color_gc = '#1f77b4' 
    color_tf = '#d62728' 
    color_sample = 'gray'

    # 定义子图标签列表
    sub_labels = ['(a)', '(b)', '(c)']

    # 循环绘制
    for i, year in enumerate(YEARS):
        ax1 = axes[i]
        res = all_results.get(year)
        
        if res is None:
            ax1.text(0.5, 0.5, "No Data", ha='center')
            continue

        th = np.array(res['th'])
        r_gc = np.array(res['r_gc'])
        r_tf = np.array(res['r_tf'])
        ratios = np.array(res['sample_ratio'])

        # --- 绘制 R 值 (左轴) ---
        l1, = ax1.plot(th, r_gc, color=color_gc, marker='o', markersize=5, 
                       linewidth=2, label='Original GEOS-Chem (R)')
        l2, = ax1.plot(th, r_tf, color=color_tf, marker='^', markersize=5, 
                       linewidth=2, label='Corrected GC-TF (R)')
        
        ax1.fill_between(th, r_gc, r_tf, color='gray', alpha=0.1)

        # 设置标题
        ax1.set_title(f"{year}", fontsize=18, pad=12)
        
        # ✅ [新增] 添加 (a), (b), (c) 标签
        # transform=ax1.transAxes 使得 (0,0) 是左下角, (1,1) 是右上角
        # (0.04, 0.96) 大概在左上角内部
        ax1.text(0.04, 0.96, sub_labels[i], transform=ax1.transAxes, 
                 fontsize=18, va='top', ha='left')

        # 设置坐标轴标签
        ax1.set_xlabel('Aerosol Extinction Threshold ($km^{-1}$)', fontsize=14)
        if i == 0:
            ax1.set_ylabel('Correlation Coefficient (R)', fontsize=14) # 改回全称会更正式一点，或者保持 'R'
        
        ax1.set_xlim(0.0, 0.20) 
        ax1.set_ylim(0.0, 0.8) 
        ax1.grid(True, linestyle='--', alpha=0.5)
        ax1.tick_params(axis='both', which='major', labelsize=12)

        # --- 绘制样本比例 (右轴) ---
        ax2 = ax1.twinx() 
        l3, = ax2.plot(th, ratios, color=color_sample, linestyle='--', linewidth=1.5, 
                       alpha=0.7, label='Remaining Data (%)')
        
        ax2.set_ylim(0, 100)
        ax2.tick_params(axis='y', labelcolor=color_sample, labelsize=12)
        
        # 右轴标签：只在最右边的图显示，中间的图隐藏刻度
        if i == 2:
            ax2.set_ylabel('Data Retention Rate (%)', fontsize=14, color=color_sample)
        else:
            # 隐藏中间图的右轴刻度标签，保持整洁
            ax2.set_yticklabels([])

        # --- 图例设置 ---
        # 只在第一张图显示图例
        if i == 0:
            lines = [l1, l2, l3]
            labels = [l.get_label() for l in lines]
            # 放在左下角，或者你喜欢的其他位置
            ax1.legend(lines, labels, loc='upper right', fontsize=12, frameon=True, framealpha=0.9)

    # 保存
    if output_path:
        dir_name = os.path.dirname(output_path)
        if not os.path.exists(dir_name):
            os.makedirs(dir_name)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"🎉 三年合并图已保存至: {output_path}")
    
    plt.show()

# ================= 🚀 主程序 =================
if __name__ == "__main__":
    
    all_results = {}
    
    # 1. 循环计算三年数据
    for year in YEARS:
        cal_vals, gc_vals, tf_vals = load_flattened_data(year)
        
        if cal_vals is not None:
            stats = calculate_sensitivity(cal_vals, gc_vals, tf_vals, THRESHOLDS)
            all_results[year] = stats
            
            # 简单打印
            print(f"📊 {year} 关键点 R_GC -> R_TF:")
            idx = 5 # 随便取个中间的点打印看看
            if idx < len(stats['th']):
                print(f"   Th={stats['th'][idx]:.3f} | {stats['r_gc'][idx]:.3f} -> {stats['r_tf'][idx]:.3f}")
        else:
            print(f"❌ {year} 数据加载失败")
    
    # 2. 统一绘图
    if all_results:
        out_file = "/home/jjxiong/figure/DL/Threshold_Sensitivity_3Years.png"
        plot_3years_sensitivity(all_results, out_file)
    else:
        print("❌ 没有有效数据，无法绘图")
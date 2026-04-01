import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from matplotlib import rcParams

# ================= 🎨 ACP 风格配置 (保持统一) =================
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
rcParams['font.size'] = 12
rcParams['axes.linewidth'] = 1.0
# ================= 配置 =================
YEARS = [2017, 2018, 2019]
PATH_TEMPLATE = '/data2/jjxiong/TF_GC_outputdata/resample/exp{}_cv/v28/'
EXP_MAP = {2017: 21, 2018: 22, 2019: 23}

# 定义季节
SEASONS = {
    'Spring': [3, 4, 5],
    'Summer': [6, 7, 8],
    'Autumn': [9, 10, 11],
    'Winter': [12, 1, 2]
}

# 假设垂直层高度 (需要根据你的 mainlevel47.txt 或 netcdf 中的 al 变量确定)
# 这里暂时读取其中一个文件来获取高度坐标
sample_file = '/data2/jjxiong/TF_GC_outputdata/resample/exp21_cv/v28/TF-GC-outputdata-EC-20170831-v28.nc'
with nc.Dataset(sample_file) as f:
    # 假设 al 是高度中心或边缘，这里直接读取
    ALTITUDE = f['al'][:] 

# ================= 核心处理函数 =================

def get_season_data():
    """
    遍历三年数据，按季节聚合垂直剖面数据 (Extinction Coefficient)
    返回字典: data[season][source] -> list of profiles
    """
    # 存储结构： data['Spring']['EC_cal'] = [profile1, profile2, ...]
    aggregated_data = {s: {'EC_cal': [], 'EC_gc': [], 'EC_tf': []} for s in SEASONS}
    
    for year in YEARS:
        exp_id = EXP_MAP[year]
        base_path = PATH_TEMPLATE.format(exp_id)
        # 获取该目录下所有nc文件
        files = sorted(glob.glob(os.path.join(base_path, f'TF-GC-outputdata-EC-{year}*-v28.nc')))
        
        print(f"Processing {year} ({len(files)} files)...")
        
        for file_path in files:
            # 从文件名解析月份
            # 文件名格式: ...EC-20170831-v28.nc
            try:
                date_str = os.path.basename(file_path).split('-')[4] # '20170831'
                month = int(date_str[4:6])
            except:
                continue
            
            # 确定季节
            current_season = None
            for s_name, months in SEASONS.items():
                if month in months:
                    current_season = s_name
                    break
            
            if current_season is None: continue

            # 读取数据
            try:
                with nc.Dataset(file_path, 'r') as f:
                    # 维度: time(24), lon, lat, altitude
                    # 我们需要：先平均 Time, Lon, Lat -> 得到 (Altitude,)
                    
                    # 1. 读取变量 (km-1)
                    ec_cal = f['EC_cal'][:]
                    ec_gc = f['EC_gc'][:]
                    ec_tf = f['EC_tf'][:]
                    
                    # 2. 计算日平均 (axis=0 is time)
                    # 注意：如果 CALIOP 有大量 NaN，这里需要用 nanmean
                    # 并且要考虑如果某一天完全没有 CALIOP 数据，是否要丢弃对应的 GC 数据以保持公平比较？
                    # 这里的策略是：只取三者都有值的地方进行平均 (Mask consistency)
                    
                    # 简单的区域垂直平均: (24, 33, 31, 23) -> (23,)
                    # 这里的 axis=(0,1,2) 意味着把 Time, Lon, Lat 全部平均掉，只留高度
                    profile_cal = np.nanmean(ec_cal, axis=(0, 1, 2))
                    profile_gc = np.nanmean(ec_gc, axis=(0, 1, 2))
                    profile_tf = np.nanmean(ec_tf, axis=(0, 1, 2))
                    
                    aggregated_data[current_season]['EC_cal'].append(profile_cal)
                    aggregated_data[current_season]['EC_gc'].append(profile_gc)
                    aggregated_data[current_season]['EC_tf'].append(profile_tf)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
                continue

    return aggregated_data

# ================= 绘图函数 =================

def plot_seasonal_profiles(data, alt_axis):
    fig, axes = plt.subplots(1, 4, figsize=(16, 6), sharey=True)
    season_order = ['Spring', 'Summer', 'Autumn', 'Winter']
    
    for i, season in enumerate(season_order):
        ax = axes[i]
        
        # 获取所有日的剖面，计算季节平均和标准差
        # convert list of arrays to 2D array: (N_days, 23)
        prof_cal = np.array(data[season]['EC_cal'])
        prof_gc = np.array(data[season]['EC_gc'])
        prof_tf = np.array(data[season]['EC_tf'])
        
        # 计算 Mean 和 Std
        mean_cal = np.nanmean(prof_cal, axis=0)
        mean_gc = np.nanmean(prof_gc, axis=0)
        mean_tf = np.nanmean(prof_tf, axis=0)
        
        # 简单的绘图
        ax.plot(mean_cal, alt_axis, 'k-', lw=2, label='CALIOP (Obs)')
        ax.plot(mean_gc, alt_axis, 'b-', lw=2, label='GEOS-Chem (Ori)')
        ax.plot(mean_tf, alt_axis, 'r-', lw=2, label='Corrected (TF)')
        
        # (可选) 添加阴影区间
        # std_tf = np.nanstd(prof_tf, axis=0)
        # ax.fill_betweenx(alt_axis, mean_tf - std_tf, mean_tf + std_tf, color='r', alpha=0.1)

        ax.set_title(season, fontsize=14)
        ax.set_ylim(0, 10) # 假设只看 0-10km
        ax.set_xlim(0, 0.1) # 根据消光系数的大小调整
        
        if i == 0:
            ax.set_ylabel('Altitude (km)', fontsize=12)
        if i == 1:
            ax.legend(loc='upper right')
        
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_xlabel('Extinction Coeff. ($km^{-1}$)')

    plt.tight_layout()
    plt.savefig('/home/jjxiong/figure/Seasonal_Vertical_Profile.png', dpi=300)
    plt.show()

def plot_seasonal_profiles(data, alt_axis):
    """
    绘制季节性垂直剖面图
    :param data: 包含 'Spring', 'Summer', 'Autumn', 'Winter' 数据的字典
    :param alt_axis: 高度轴数组
    """
    # 创建画布：1行4列
    fig, axes = plt.subplots(1, 4, figsize=(18, 6), sharey=True) # sharey=True 共享Y轴
    
    # 定义季节顺序
    season_order = ['Spring', 'Summer', 'Autumn', 'Winter']
    
    # 调整子图间距
    plt.subplots_adjust(wspace=0.1, left=0.06, right=0.98, top=0.9, bottom=0.12)
    labels = ['(a)', '(b)', '(c)', '(d)']
    for i, season in enumerate(season_order):
        ax = axes[i]
        
        # ---------------- 1. 数据准备 ----------------
        # 提取该季节的所有剖面 (List of arrays)
        # 注意：如果某个季节没有数据，需要处理空列表的情况
        if not data[season]['EC_cal']:
            print(f"Warning: No data for {season}")
            continue

        prof_cal = np.array(data[season]['EC_cal'])
        prof_gc = np.array(data[season]['EC_gc'])
        prof_tf = np.array(data[season]['EC_tf'])
        
        # 计算季节平均 (Mean)
        # axis=0 表示沿“天数”维度平均，得到 (Altitude,)
        mean_cal = np.nanmean(prof_cal, axis=0)
        mean_gc = np.nanmean(prof_gc, axis=0)
        mean_tf = np.nanmean(prof_tf, axis=0)
        
        # ---------------- 2. 绘图 ----------------
        # CALIOP (黑色实线)
        ax.plot(mean_cal, alt_axis, color='black', linestyle='-', linewidth=2.5, label='CALIOP (Obs)')
        
        # GEOS-Chem (蓝色虚线)
        ax.plot(mean_gc, alt_axis, color='blue', linestyle='-', linewidth=2.5, label='GEOS-Chem (Ori)')
        
        # GC-Transformer (红色实线)
        ax.plot(mean_tf, alt_axis, color='red', linestyle='-', linewidth=2.5, label='Corrected (TF)')
        ax.text(0.05, 0.95, labels[i], transform=ax.transAxes, fontsize=16, va='top')
        # ---------------- 3. 样式设置 ----------------
        
        # 🔥 修改点 1: 纵坐标限制为 0-6 km
        ax.set_ylim(0, 6) 
        
        # 横坐标范围 (根据您的数据情况调整，这里设为 0-0.1，不够可以调大)
        ax.set_xlim(0, 0.1) 
        
        # 子图标题 (季节)
        ax.set_title(season, fontsize=16, pad=10)
        
        # 网格线
        ax.grid(True, linestyle='--', alpha=0.5, color='gray')
        
        # 坐标轴标签
        ax.set_xlabel('Extinction Coefficient ($km^{-1}$)', fontsize=12)
        if i == 0:
            ax.set_ylabel('Height (km AGL)', fontsize=14)
        
        # 🔥 修改点 2: 图例只在第1个图 (Spring) 显示
        if i == 0:
            ax.legend(loc='upper right', frameon=True, fontsize=12, edgecolor='gray', fancybox=False)

    
    
    # 保存图片
    save_path = '/home/jjxiong/figure/Seasonal_Vertical_Profile_0-6km.png'
    # os.makedirs(os.path.dirname(save_path), exist_ok=True) # 确保目录存在
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 图片已保存至: {save_path}")
    plt.show()

# ================= 执行 =================
if __name__ == "__main__":
    # 1. 读取数据
    print("Reading data...")
    season_data = get_season_data()
    
    
    # 假设 season_data 和 ALTITUDE 已经在之前的步骤(get_season_data)中获取到了
    # 如果没有，请先运行 get_season_data()
    if 'season_data' in locals() and 'ALTITUDE' in locals():
        plot_seasonal_profiles(season_data, ALTITUDE)
    else:
        print("请先运行数据读取部分 (get_season_data) 获取 season_data 和 ALTITUDE")

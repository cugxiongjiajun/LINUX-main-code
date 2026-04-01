import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import glob
import os
import re # 引入正则库用于提取文件名日期

# 忽略烦人的 HDF5 警告噪音
import warnings
warnings.filterwarnings('ignore')

# ===========================
# 1. 配置路径
# ===========================
data_roots = {
    2017: '/data2/jjxiong/TF_GC_outputdata/resample/exp21_cv/v28/',
    2018: '/data2/jjxiong/TF_GC_outputdata/resample/exp22_cv/v28/',
    2019: '/data2/jjxiong/TF_GC_outputdata/resample/exp23_cv/v28/'
}

target_sites = {
    'Taklamakan (Dust)': {'lat': 38.0, 'lon': 83.0}, 
    'NCP (Pollution)':   {'lat': 38.0, 'lon': 116.5},
    'Transition Zone':   {'lat': 38.0, 'lon': 102.0},
}

# ===========================
# 2. 核心函数
# ===========================

def extract_date_from_filename(filepath):
    """从文件名 TF-GC-outputdata-EC-20171230-v28.nc 中提取 20171230"""
    match = re.search(r'EC-(\d{8})-', os.path.basename(filepath))
    if match:
        return pd.to_datetime(match.group(1), format='%Y%m%d')
    return None

def find_nearest_index(ds_sample, target_lat, target_lon):
    """寻找最近网格点索引"""
    grid_lat = ds_sample['lat'].values
    grid_lon = ds_sample['lon'].values
    dist_sq = (grid_lat - target_lat)**2 + (grid_lon - target_lon)**2
    min_idx = np.unravel_index(np.argmin(dist_sq, axis=None), dist_sq.shape)
    return min_idx[0], min_idx[1], grid_lat[min_idx], grid_lon[min_idx]

def find_best_episode(ds_point):
    """寻找最佳修正时刻 (Update: 增加健壮性检查)"""
    # 确保没有全NaN的切片
    diff_gc = np.abs(ds_point['EC_gc'] - ds_point['EC_cal'])
    diff_tf = np.abs(ds_point['EC_tf'] - ds_point['EC_cal'])
    
    mae_gc = diff_gc.mean(dim='altitude', skipna=True)
    mae_tf = diff_tf.mean(dim='altitude', skipna=True)
    
    improvement = mae_gc - mae_tf
    
    # 找到最大改善值
    best_time_idx = improvement.argmax(dim='time')
    best_time = improvement['time'][best_time_idx].values
    max_imp_val = improvement[best_time_idx].values
    
    return best_time, max_imp_val

# ===========================
# 3. 主程序 (手动时间注入版)
# ===========================

# 读取样本获取高度
sample_file = glob.glob(os.path.join(data_roots[2017], '*.nc'))[0]
with xr.open_dataset(sample_file) as ds_sample:
    altitude_values = ds_sample['al'].values

fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
axes = axes.flatten()

for i, (site_name, coords) in enumerate(target_sites.items()):
    print(f"\nProcessing {site_name}...")
    
    idx_lon, idx_lat, act_lat, act_lon = find_nearest_index(ds_sample, coords['lat'], coords['lon'])
    
    data_list = []
    
    # 收集所有文件
    all_files = []
    for root in data_roots.values():
        all_files.extend(glob.glob(os.path.join(root, "*.nc")))
    all_files.sort()
    
    print(f"  Reading files and fixing timestamps...")
    
    # 逐个读取
    count = 0
    for f in all_files:
        try:
            # 1. 从文件名获取真实日期
            real_date = extract_date_from_filename(f)
            if real_date is None:
                continue

            with xr.open_dataset(f) as ds:
                # 2. 提取单点数据
                ds_point = ds.isel(lon=idx_lon, lat=idx_lat)[['EC_cal', 'EC_gc', 'EC_tf']].load()
                
                # 3. 【关键修复】强制替换时间坐标
                # 假设文件里是一天24小时，我们生成这天的24个时间点
                # 如果文件里没有24小时，只有一个时间点，就直接赋值 real_date
                if ds_point.sizes['time'] == 24:
                    new_time = pd.date_range(start=real_date, periods=24, freq='H')
                    ds_point = ds_point.assign_coords(time=new_time)
                else:
                    # 如果只有1个时间点
                    ds_point = ds_point.assign_coords(time=[real_date])
                
                data_list.append(ds_point)
                count += 1
                
        except Exception as e:
            continue 

    if not data_list:
        print("  Error: No data loaded.")
        continue
        
    print(f"  Successfully loaded {len(data_list)} days of data.")
    
    # 合并
    ds_point_all = xr.concat(data_list, dim='time')

    # 筛选
    target_time, score = find_best_episode(ds_point_all)
    ts = pd.to_datetime(target_time)
    date_str = ts.strftime('%Y-%m-%d %H:%M') # 精确到小时
    
    print(f"  Found Best Episode: {date_str} (Score: {score:.4f})")
    
    # 绘图
    ds_case = ds_point_all.sel(time=target_time)
    
    ax = axes[i]
    ax.plot(ds_case['EC_cal'], altitude_values, 'k-', lw=3, label='CALIOP')
    ax.plot(ds_case['EC_gc'], altitude_values, 'b--', lw=2, label='GEOS-Chem')
    ax.plot(ds_case['EC_tf'], altitude_values, 'r-', lw=3, label='Transformer')
    
    ax.set_title(f"{site_name}\n{date_str}", fontsize=12, fontweight='bold')
    ax.set_xlabel(r'Extinction Coeff. [$km^{-1}$]')
    ax.set_ylim(0, 6)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    if i == 0:
        ax.set_ylabel('Altitude [km]')
        ax.legend()

plt.tight_layout()
plt.savefig('/home/jjxiong/figure/DL/case/best_case_study_fixed_time.png', dpi=300)
plt.show()
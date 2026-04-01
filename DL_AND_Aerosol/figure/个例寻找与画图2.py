import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import glob
import os
import re
import warnings

# ===========================
# 0. SCI 绘图风格设置
# ===========================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'], 
    'font.size': 14,
    'axes.linewidth': 1.5,
    'lines.linewidth': 3.0,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
})

warnings.filterwarnings('ignore')

# ===========================
# 1. 基础配置
# ===========================
data_roots = {
    2017: '/data2/jjxiong/TF_GC_outputdata/resample/exp21_cv/v28/',
    2018: '/data2/jjxiong/TF_GC_outputdata/resample/exp22_cv/v28/',
    2019: '/data2/jjxiong/TF_GC_outputdata/resample/exp23_cv/v28/'
}

target_sites = {
    #'Taklamakan (Dust)':   {'lat': 38.0, 'lon': 83.0}, 
    #'Beijing-CAMS':     {'lat': 39.9, 'lon': 116.3},
    #'Kanpur':         {'lat': 26.5, 'lon': 80.2}, 
    #'Nong_Khai':         {'lat': 17.9, 'lon': 102.7}, 
    #'XuZhou-CUMT': {'lat': 34.2, 'lon': 117.1},
    'Tai_Ping': {'lat': 10.4, 'lon': 114.4},
    
    
}

# ===========================
# 2. 核心函数 (保持不变)
# ===========================
def extract_date_from_filename(filepath):
    match = re.search(r'EC-(\d{8})-', os.path.basename(filepath))
    return pd.to_datetime(match.group(1), format='%Y%m%d') if match else None

def find_nearest_index(ds_sample, target_lat, target_lon):
    grid_lat = ds_sample['lat'].values
    grid_lon = ds_sample['lon'].values
    dist_sq = (grid_lat - target_lat)**2 + (grid_lon - target_lon)**2
    min_idx = np.unravel_index(np.argmin(dist_sq, axis=None), dist_sq.shape)
    return min_idx[0], min_idx[1]

def load_site_data(site_name, coords):
    print(f"Loading data for {site_name}...")
    sample_file = glob.glob(os.path.join(data_roots[2017], '*.nc'))[0]
    
    with xr.open_dataset(sample_file) as ds_sample:
        idx_lon, idx_lat = find_nearest_index(ds_sample, coords['lat'], coords['lon'])
        altitude = ds_sample['al'].values

    data_list = []
    all_files = []
    for root in data_roots.values():
        all_files.extend(glob.glob(os.path.join(root, "*.nc")))
    all_files.sort()

    for f in all_files:
        try:
            real_date = extract_date_from_filename(f)
            if real_date is None: continue
            
            with xr.open_dataset(f) as ds:
                ds_point = ds.isel(lon=idx_lon, lat=idx_lat)[['EC_cal', 'EC_gc', 'EC_tf']].load()
                ds_point = ds_point.interpolate_na(dim='altitude', method='linear', limit=3)
                if ds_point.sizes['time'] == 24:
                    ds_point = ds_point.assign_coords(time=pd.date_range(real_date, periods=24, freq='H'))
                else:
                    ds_point = ds_point.assign_coords(time=[real_date])
                data_list.append(ds_point)
        except: continue
        
    return xr.concat(data_list, dim='time'), altitude if data_list else (None, None)

# ===========================
# 3. 绘图策略 (最终修正版)
# ===========================
def plot_final_profiles(site_datasets):
    n_sites = len(site_datasets)
    fig, axes = plt.subplots(1, n_sites, figsize=(5 * n_sites, 9), sharey=True)
    if n_sites == 1: axes = [axes]
    else: axes = axes.flatten()

    for i, (site_name, (ds, alt)) in enumerate(site_datasets.items()):
        ax = axes[i]
        
        # --- 自动筛选最佳时刻 (逻辑保持不变) ---
        mae_gc = np.abs(ds['EC_gc'] - ds['EC_cal']).mean(dim='altitude', skipna=True)
        mae_tf = np.abs(ds['EC_tf'] - ds['EC_cal']).mean(dim='altitude', skipna=True)
        improvement = mae_gc - mae_tf
        caliop_val = ds['EC_cal'].mean(dim='altitude', skipna=True)
        
        score = improvement.where(caliop_val > 0.05, -999)
        if score.max() == -999: score = improvement
            
        best_time = score.idxmax().values
        ds_case = ds.sel(time=best_time)
        
        # --- 绘图 ---
        # 线条颜色配置
        ax.plot(ds_case['EC_cal'], alt, color='black', linestyle='-', linewidth=3.5, label='CALIOP (Obs)', alpha=0.9)
        ax.plot(ds_case['EC_gc'], alt, color='dodgerblue', linestyle='--', linewidth=3, label='GEOS-Chem (Base)')
        ax.plot(ds_case['EC_tf'], alt, color='crimson', linestyle='-', linewidth=3.5, label='Transformer (Ours)')
        ax.fill_betweenx(alt, ds_case['EC_cal'], ds_case['EC_gc'], color='dodgerblue', alpha=0.15, label='Baseline Error')

        # --- 装饰 (无 IMP Score，图例移位) ---
        date_str = pd.to_datetime(best_time).strftime('%Y-%m-%d %H:%M')
        
        # 修改点 1: 标题包含日期，删除了 IMP Score
        ax.set_title(f"{site_name}\n{date_str}", fontweight='bold', pad=15, fontsize=16)

        ax.set_xlabel(r'Extinction Coefficient [km$^{-1}$]', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 6) 
        ax.set_xlim(left=0) 
        
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
        ax.grid(True, which='major', linestyle='--', alpha=0.7)
        ax.grid(True, which='minor', linestyle=':', alpha=0.3)
        
        # 修改点 2: 图例移到右上角 (Upper Right)
        if i == 0: 
            ax.set_ylabel('Altitude [km]', fontsize=14, fontweight='bold')
            # loc='upper right' 通常是垂直廓线图最空的地方（因为高空消光系数通常很小）
            ax.legend(loc='upper right', frameon=True, fontsize=12, shadow=True, edgecolor='gray')
    
    d_height = np.diff(alt) # 计算层厚
    # 简单积分一下看看
    aod_gc_val = np.nansum(ds_case['EC_gc'].values[:-1] * d_height)
    aod_tf_val = np.nansum(ds_case['EC_tf'].values[:-1] * d_height)

    print(f"Time: {best_time}")
    print(f"Profile Calculated AOD - GC: {aod_gc_val:.3f}")
    print(f"Profile Calculated AOD - TF: {aod_tf_val:.3f}")

    plt.tight_layout()
    plt.savefig('/home/jjxiong/figure/DL/case/final_case_study_clean.png', dpi=300, bbox_inches='tight')
    print("\nPlot saved as 'final_case_study_clean.png'. Clean version ready.")
    plt.show()

# ===========================
# 4. 执行
# ===========================
site_data_storage = {}
for name, coords in target_sites.items():
    res = load_site_data(name, coords)
    if res[0] is not None:
        site_data_storage[name] = res

plot_final_profiles(site_data_storage)
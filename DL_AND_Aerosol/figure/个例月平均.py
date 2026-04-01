import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

# ================= 配置 =================
# 塔克拉玛干区域
REGION = {"lat_min": 36, "lat_max": 42, "lon_min": 75, "lon_max": 90}
MONTH_STR = "201909"  # 9月
DATA_PATH = "/data2/jjxiong/TF_GC_outputdata/resample/exp23_cv/v28/"
FILE_PATTERN = f"TF-GC-outputdata-EC-{MONTH_STR}*-v28.nc"

def plot_robust_regional_mean():
    files = sorted(glob.glob(os.path.join(DATA_PATH, FILE_PATTERN)))
    print(f"Scanning {len(files)} files for {MONTH_STR}...")

    # 使用列表先存储所有符合条件的廓线
    list_cal = []
    list_gc = []
    list_tf = []
    altitude = None

    for f in files:
        try:
            ds = xr.open_dataset(f)
            lats = ds['lat'].values
            lons = ds['lon'].values
            
            # 1. 区域掩膜 (Spatial Mask)
            mask = (lats >= REGION['lat_min']) & (lats <= REGION['lat_max']) & \
                   (lons >= REGION['lon_min']) & (lons <= REGION['lon_max'])
            
            if not np.any(mask): continue
            
            # 读取高度 (只读一次)
            if altitude is None:
                if 'al' in ds: altitude = ds['al'].values
                else: altitude = ds['altitude'].values

            # 2. 提取数据
            # 这一步稍微耗内存，但对于一个月的数据量完全没问题，且计算最准确
            # 获取所有时间步的数据
            ec_cal = ds['EC_cal'].values
            ec_gc = ds['EC_gc'].values
            ec_tf = ds['EC_tf'].values
            
            # 利用 mask 找出空间索引
            lon_idx, lat_idx = np.where(mask)
            
            for i, j in zip(lon_idx, lat_idx):
                # 取出该点的时间序列 (24, altitude)
                cal_profile_t = ec_cal[:, i, j, :]
                gc_profile_t = ec_gc[:, i, j, :]
                tf_profile_t = ec_tf[:, i, j, :]
                
                # 3. 筛选有效廓线
                # 只要该廓线不是“全空”的，就纳入计算
                # 即使中间有断层，np.nanmean 也能处理
                for t in range(24):
                    # 如果某时刻整条廓线都是NaN，说明没观测，跳过
                    if np.isnan(cal_profile_t[t, :]).all():
                        continue
                        
                    list_cal.append(cal_profile_t[t, :])
                    list_gc.append(gc_profile_t[t, :])
                    list_tf.append(tf_profile_t[t, :])
            
            ds.close()
            
        except Exception as e:
            print(f"Skip {f}: {e}")
            continue

    # ================= 核心修改：使用 nanmean =================
    if not list_cal:
        print("No valid data found.")
        return

    # 转换为 numpy 数组: (N_samples, Altitude)
    arr_cal = np.array(list_cal)
    arr_gc = np.array(list_gc)
    arr_tf = np.array(list_tf)
    
    print(f"Total valid profiles used: {arr_cal.shape[0]}")

    # 按列（高度层）求平均，忽略 NaN
    # axis=0 表示沿着样本维度平均，保留高度维度
    mean_cal = np.nanmean(arr_cal, axis=0)
    mean_gc = np.nanmean(arr_gc, axis=0)
    mean_tf = np.nanmean(arr_tf, axis=0)

    # ================= 计算 RMSE (只计算非 NaN 的部分) =================
    # 找出三个平均廓线都有效的索引
    valid_idx = ~np.isnan(mean_cal) & ~np.isnan(mean_gc) & ~np.isnan(mean_tf)
    
    if np.sum(valid_idx) > 0:
        rmse_gc = np.sqrt(np.mean((mean_gc[valid_idx] - mean_cal[valid_idx])**2))
        rmse_tf = np.sqrt(np.mean((mean_tf[valid_idx] - mean_cal[valid_idx])**2))
        rmse_str = f"RMSE GC: {rmse_gc:.3f}\nRMSE TF: {rmse_tf:.3f}"
    else:
        rmse_str = "RMSE: nan"

    # ================= 画图 =================
    plt.figure(figsize=(6, 8))
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 14

    # 使用 linewidth=3 让线条更清晰
    plt.plot(mean_cal, altitude, 'k-', linewidth=3, label='CALIOP (Obs)')
    plt.plot(mean_gc, altitude, 'b--', linewidth=2.5, label='GEOS-Chem')
    plt.plot(mean_tf, altitude, 'r-', linewidth=3, label='Transformer')

    # 文本框
    plt.text(0.95, 0.05, f"Region Mean ({MONTH_STR})\n{rmse_str}", 
             transform=plt.gca().transAxes, ha='right', va='bottom',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))

    plt.ylim(0, 8)
    plt.title(f"Taklamakan Dust Profile ({MONTH_STR})", fontweight='bold')
    plt.xlabel("Extinction Coefficient [km$^{-1}$]")
    plt.ylabel("Altitude [km]")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    save_path = f'/home/jjxiong/figure/DL/exp23_cv/Taklamakan_Mean_Robust_{MONTH_STR}.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved robust plot to {save_path}")

if __name__ == "__main__":
    plot_robust_regional_mean()
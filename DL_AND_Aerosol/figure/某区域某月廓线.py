# ------------------------------------
# @ project     : Single_Region_Profile_Jan2019_Fix
# @ Description : 修复文件读取日期格式，并更新区域范围
# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import os  # 新增 os 库用于检查文件是否存在

# ------------------------------------
# 1. 基础配置与网格定义
# ------------------------------------
def get_v_grid():
    # 注意：请确保这个路径也是对的，如果报错改为绝对路径
    try:
        with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt","r",encoding="gbk") as f:
            data=f.readlines()
        cen=data[1::2]
        CEN=[]
        for i in cen:
            i=i[35:41]
            CEN.append(float(i))
        return np.array(CEN[::-1])[1:24]
    except FileNotFoundError:
        print("Warning: mainlevel47.txt not found, using dummy height.")
        return np.linspace(0, 6, 23) # 如果找不到文件，用临时高度代替防止报错

def get_latlon_grid():
    lon_arr = np.linspace(70, 150, 33)
    lat_arr = np.linspace(0, 60, 31)
    return lon_arr, lat_arr

# ------------------------------------
# 2. 数据读取 (*** 核心修复部分 ***)
# ------------------------------------
def read_data(path, year, mon, day, version):
    # *** 修复：使用 :02d 确保月份和日期是两位数 (例如 1 -> 01) ***
    date_str = f"{year}{mon:02d}{day:02d}"
    
    # 构建文件名
    file_name = f'TF-GC-outputdata-EC-{date_str}-{version}.nc'
    file_path = os.path.join(path, file_name)
    
    try:
        # 增加一个检查，如果文件不存在直接打印出来，方便调试
        if not os.path.exists(file_path):
            # print(f"File missing: {file_path}") # 如果文件太多刷屏，可以注释掉这行
            return None, None, None

        f = nc.Dataset(file_path, 'r')
        EC_cal = f['EC_cal'][:]
        EC_gc = f['EC_gc'][:]
        EC_tf = f['EC_tf'][:]
        f.close()
        
        return np.nanmean(EC_cal, axis=0), np.nanmean(EC_gc, axis=0), np.nanmean(EC_tf, axis=0)
    
    except Exception as e:
        print(f"Error reading {file_name}: {e}")
        return None, None, None

def get_specific_period_data(path, year, target_months, version):
    list_cal, list_gc, list_tf = [], [], []
    print(f"Processing Year: {year}, Months: {target_months}...")
    
    # 打印一下正在尝试读取的第一个文件路径，确认路径是否正确
    test_date = f"{year}{target_months[0]:02d}01"
    print(f"Debug: Trying to access path like -> {os.path.join(path, f'TF-GC-outputdata-EC-{test_date}-{version}.nc')}")

    for mon in target_months:
        if mon in [1, 3, 5, 7, 8, 10, 12]: daynum = 31
        elif mon in [4, 6, 9, 11]: daynum = 30
        else: daynum = 29 if (year%4==0 and year%100!=0) or (year%400==0) else 28
        
        for day in range(1, daynum + 1):
            d_cal, d_gc, d_tf = read_data(path, year, mon, day, version)
            
            if d_cal is not None:
                list_cal.append(d_cal)
                list_gc.append(d_gc)
                list_tf.append(d_tf)
    
    print(f"Successfully Loaded {len(list_cal)} daily files.")
    
    if len(list_cal) > 0:
        return (np.nanmean(np.array(list_cal), axis=0), 
                np.nanmean(np.array(list_gc), axis=0), 
                np.nanmean(np.array(list_tf), axis=0))
    else:
        return None, None, None

# ------------------------------------
# 3. 区域处理
# ------------------------------------
def get_region_mask(lon_arr, lat_arr, lon_box, lat_box):
    lon_idx = np.where((lon_arr >= lon_box[0]) & (lon_arr <= lon_box[1]))[0]
    lat_idx = np.where((lat_arr >= lat_box[0]) & (lat_arr <= lat_box[1]))[0]
    
    if len(lon_idx) == 0 or len(lat_idx) == 0:
        print(f"Region out of bounds! Check your box: {lon_box}, {lat_box}")
        return None, None
        
    return slice(lon_idx[0], lon_idx[-1]+1), slice(lat_idx[0], lat_idx[-1]+1)

def extract_region_profile(data_3d, lon_slice, lat_slice):
    region_data = data_3d[lon_slice, lat_slice, :]
    return np.nanmean(region_data, axis=(0, 1))

# ------------------------------------
# 4. 绘图函数
# ------------------------------------
def plot_single_anomaly(mean_cal, mean_gc, mean_tf, al, lon_arr, lat_arr, region_box, region_name):
    lon_sl, lat_sl = get_region_mask(lon_arr, lat_arr, region_box[:2], region_box[2:])
    if lon_sl is None: return

    p_cal = extract_region_profile(mean_cal, lon_sl, lat_sl)
    p_gc  = extract_region_profile(mean_gc,  lon_sl, lat_sl)
    p_tf  = extract_region_profile(mean_tf,  lon_sl, lat_sl)
    
    fig, ax = plt.subplots(figsize=(6, 8))
    
    ax.plot(p_cal, al, color='black', label='CALIOP (Obs)', linewidth=2.5, marker='o', markersize=4)
    ax.plot(p_gc, al, color='red', label='GEOS-Chem (Sim)', linestyle='--', linewidth=2)
    ax.plot(p_tf, al, color='blue', label='Transformer (Pred)', linewidth=2.5)
    
    # 阴影填充 (GC 高估部分)
    ax.fill_betweenx(al, p_cal, p_gc, where=(p_gc > p_cal), color='red', alpha=0.15, label='GC Overestimation')
    
    ax.set_title(f"{region_name}\n(Jan 2019)", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Extinction Coefficient [$km^{-1}$]", fontsize=12)
    ax.set_ylabel("Altitude [km]", fontsize=12)
    ax.set_ylim(0, 6)
    ax.set_xlim(left=0)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right', fontsize=11, frameon=False)
    
    plt.tight_layout()
    save_path = '/home/jjxiong/figure/DL/exp23_cv/Jan2019_Anomaly_Profile_Fixed.png'
    # 确保保存路径存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {save_path}")
    plt.show()

# ------------------------------------
# 5. 主程序入口
# ------------------------------------
if __name__ == "__main__":
    # 配置数据路径 (请务必确认这个路径下有文件)
    path = '/data2/jjxiong/TF_GC_outputdata/resample/exp23_cv/v28/'
    version = 'v28'
    
    target_year = 2019
    target_months = [1]
    
    # *** 修改：更新后的经纬度范围 ***
    # [Lon_min, Lon_max, Lat_min, Lat_max]
    region_box = [105.0, 115.0, 22.0, 34.0]
    region_name = "South China Anomaly"
    
    al = get_v_grid()
    lon_arr, lat_arr = get_latlon_grid()
    
    mean_cal, mean_gc, mean_tf = get_specific_period_data(path, target_year, target_months, version)
    
    if mean_cal is not None:
        plot_single_anomaly(mean_cal, mean_gc, mean_tf, al, lon_arr, lat_arr, region_box, region_name)
    else:
        print("Still failed to load data. Please check the 'Debug' path printed above.")
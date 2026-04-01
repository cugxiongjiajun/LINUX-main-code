# ------------------------------------
# @ project     : Regional_Profile_Panel (ACP Style - Modified)
# @ Author      : JJXiong (Modified by Assistant)
# @ EndTime     : 2025/12/07
# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from datetime import datetime
import matplotlib.gridspec as gridspec

# ================= 🎨 ACP 风格全局配置 =================
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
mpl.rcParams['mathtext.fontset'] = 'stixsans' # 数学公式字体与正文一致
mpl.rcParams['axes.linewidth'] = 1.0        # 坐标轴线宽
mpl.rcParams['xtick.major.width'] = 1.0     # 刻度线宽
mpl.rcParams['ytick.major.width'] = 1.0
mpl.rcParams['xtick.direction'] = 'in'      # 刻度朝内
mpl.rcParams['ytick.direction'] = 'in'

# --- 修改点 1: 关闭顶部和右侧的刻度 ---
mpl.rcParams['xtick.top'] = False           # 上方不显示刻度
mpl.rcParams['ytick.right'] = False         # 右侧不显示刻度
# -----------------------------------

mpl.rcParams['font.size'] = 14              # 默认字号

# ------------------------------------
# 1. 基础配置与网格定义 (保持不变)
# ------------------------------------
def get_v_grid():
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt","r",encoding="gbk") as f:
        data=f.readlines()
    cen=data[1::2]
    CEN=[]
    for i in cen:
        i=i[35:41]
        CEN.append(float(i))
    # 取前23层 (对应 0-6km)
    return np.array(CEN[::-1])[1:24]

def get_latlon_grid():
    lon_arr = np.linspace(70, 150, 33)
    lat_arr = np.linspace(0, 60, 31)
    return lon_arr, lat_arr

# ------------------------------------
# 2. 数据读取 (保持不变)
# ------------------------------------
def read_data(path, year, mon, day, version):
    time_str = f"{year}-{mon}-{day}"
    try:
        c = time_str.split('-')
        file_path = path + f'TF-GC-outputdata-EC-{c[0]}{c[1]}{c[2]}-{version}.nc'
        f = nc.Dataset(file_path, 'r')
        EC_cal = f['EC_cal'][:]
        EC_gc = f['EC_gc'][:]
        EC_tf = f['EC_tf'][:]
        f.close()
        return np.nanmean(EC_cal, axis=0), np.nanmean(EC_gc, axis=0), np.nanmean(EC_tf, axis=0)
    except FileNotFoundError:
        return None, None, None
    except Exception as e:
        print(f"Error reading {time_str}: {e}")
        return None, None, None

def get_yearly_mean_data(path, year_list, version):
    list_cal, list_gc, list_tf = [], [], []
    print(f"Start reading data for year: {year_list}...")
    for year in year_list:
        for mon in range(1, 13):
            if mon in [1, 3, 5, 7, 8, 10, 12]: daynum = 31
            elif mon in [4, 6, 9, 11]: daynum = 30
            else: daynum = 29 if (year%4==0 and year%100!=0) or (year%400==0) else 28
            
            for day in range(1, daynum + 1):
                d_cal, d_gc, d_tf = read_data(path, year, mon, day, version)
                if d_cal is not None:
                    list_cal.append(d_cal)
                    list_gc.append(d_gc)
                    list_tf.append(d_tf)
    
    print(f"Data loading complete. Valid days: {len(list_cal)}")
    if len(list_cal) == 0: return None, None, None
    
    mean_cal = np.nanmean(np.array(list_cal), axis=0)
    mean_gc = np.nanmean(np.array(list_gc), axis=0)
    mean_tf = np.nanmean(np.array(list_tf), axis=0)
    return mean_cal, mean_gc, mean_tf

# ------------------------------------
# 3. 区域定义与提取 (保持不变)
# ------------------------------------
def get_region_mask(lon_arr, lat_arr, lon_box, lat_box):
    lon_idx = np.where((lon_arr >= lon_box[0]) & (lon_arr <= lon_box[1]))[0]
    lat_idx = np.where((lat_arr >= lat_box[0]) & (lat_arr <= lat_box[1]))[0]
    if len(lon_idx) == 0 or len(lat_idx) == 0: return None, None
    return slice(lon_idx[0], lon_idx[-1]+1), slice(lat_idx[0], lat_idx[-1]+1)

def extract_region_profile(data_3d, lon_slice, lat_slice):
    region_data = data_3d[lon_slice, lat_slice, :]
    # 空间平均 (Mean)
    profile_mean = np.nanmean(region_data, axis=(0, 1))
    # 空间标准差 (Std) - 用于画阴影
    profile_std = np.nanstd(region_data, axis=(0, 1))
    return profile_mean, profile_std

# ------------------------------------
# 4. 主绘图函数 (🔥 修改过)
# ------------------------------------
def plot_panel(mean_cal, mean_gc, mean_tf, al, lon_arr, lat_arr):
    # 定义区域
    regions = {
        "NCP":     [115.0, 120.0, 36.0, 42.0],
        "Taklamakan":       [80.0,  87.5,  38.0, 42.0],
        "IGP":      [77.5,  85.0,  26.0, 30.0],
        "Indochina":        [97.5,  105.0, 16.0, 22.0],
        "Tibet":            [85.0,  92.5,  32.0, 36.0],
        "W. Pacific":       [130.0, 145.0, 16.0, 24.0]
    }
    
    # 画布设置：更瘦高的比例 (12x14)
    fig, axes = plt.subplots(2, 3, figsize=(12, 14), sharey=True)
    axes = axes.flatten() 
    
    # 颜色与样式配置
    styles = {
        'cal': {'color': 'black',    'ls': '-',  'lw': 2.5, 'label': 'CALIOP (Obs)'},
        'gc':  {'color': '#1f77b4',  'ls': '-', 'lw': 2.0, 'label': 'GEOS-Chem (Ori)'},
        'tf':  {'color': '#d62728',  'ls': '-',  'lw': 2.5, 'label': 'Corrected (TF)'}
    }
    
    # 遍历区域绘图
    for i, (name, box) in enumerate(regions.items()):
        ax = axes[i]
        
        # 提取数据
        lon_sl, lat_sl = get_region_mask(lon_arr, lat_arr, box[:2], box[2:])
        if lon_sl is None: continue 
            
        p_cal_mean, p_cal_std = extract_region_profile(mean_cal, lon_sl, lat_sl)
        p_gc_mean,  p_gc_std  = extract_region_profile(mean_gc,  lon_sl, lat_sl)
        p_tf_mean,  p_tf_std  = extract_region_profile(mean_tf,  lon_sl, lat_sl)
        
        # 绘制误差阴影
        alpha_val = 0.15
        ax.fill_betweenx(al, p_cal_mean - 0.5*p_cal_std, p_cal_mean + 0.5*p_cal_std, color=styles['cal']['color'], alpha=alpha_val, edgecolor='none')
        ax.fill_betweenx(al, p_gc_mean  - 0.5*p_gc_std,  p_gc_mean  + 0.5*p_gc_std,  color=styles['gc']['color'],  alpha=alpha_val, edgecolor='none')
        ax.fill_betweenx(al, p_tf_mean  - 0.5*p_tf_std,  p_tf_mean  + 0.5*p_tf_std,  color=styles['tf']['color'],  alpha=alpha_val, edgecolor='none')

        # 绘制均值线
        ax.plot(p_cal_mean, al, **styles['cal'])
        ax.plot(p_gc_mean,  al, **styles['gc'])
        ax.plot(p_tf_mean,  al, **styles['tf'])
        
        # 装饰
        labels_abc = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']
        
        # --- 修改点 2: 去掉 fontweight='bold' ---
        ax.text(0.05, 0.93, f"{labels_abc[i]} {name}", transform=ax.transAxes, 
                fontsize=14, va='top') 
        # ------------------------------------
        
        ax.grid(True, linestyle=':', linewidth=0.5, color='gray', alpha=0.6)
        
        # 坐标轴限制
        ax.set_ylim(0, 6) # 固定高度到 6km
        
        # 动态设置 X 轴范围
        max_val = max(np.nanmax(p_cal_mean), np.nanmax(p_gc_mean), np.nanmax(p_tf_mean))
        ax.set_xlim(0, max_val * 1.3)
        
        # 坐标轴标签 (去掉 fontweight='bold')
        if i >= 3: 
            # --- 修改点 3: 去掉 fontweight='bold' ---
            ax.set_xlabel(r'Extinction Coefficient (km$^{-1}$)', fontsize=14)
        
        if i % 3 == 0: 
            # --- 修改点 4: 去掉 fontweight='bold' ---
            ax.set_ylabel("Height (km AGL)", fontsize=14)

        # 刻度设置 (确保关闭顶部和右侧刻度，虽然全局已设置，这里再次保险)
        ax.minorticks_on()
        ax.tick_params(axis='both', which='major', length=6, width=1.0, top=False, right=False)
        ax.tick_params(axis='both', which='minor', length=3, width=0.6, top=False, right=False)

        # 图例 (只在第1个图显示)
        if i == 0:
            ax.legend(loc='upper right', fontsize=12, frameon=False) 

    plt.tight_layout()
    # 调整子图间距
    plt.subplots_adjust(wspace=0.14, hspace=0.14)
    
    # 保存路径
    save_path = '/home/jjxiong/figure/DL/exp23_cv/Regional_Profile_Panel_ACP_NoBold_NoTicks.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"🎉 Plot saved to {save_path}")
    plt.show()

# ------------------------------------
# 5. 程序入口
# ------------------------------------
if __name__ == "__main__":
    path = '/data2/jjxiong/TF_GC_outputdata/resample/exp23_cv/v28/'
    version = 'v28'
    year_list = [2019] 
    
    al = get_v_grid()
    lon_arr, lat_arr = get_latlon_grid()
    
    mean_cal, mean_gc, mean_tf = get_yearly_mean_data(path, year_list, version)
    
    if mean_cal is not None:
        plot_panel(mean_cal, mean_gc, mean_tf, al, lon_arr, lat_arr)
    else:
        print("No data loaded.")
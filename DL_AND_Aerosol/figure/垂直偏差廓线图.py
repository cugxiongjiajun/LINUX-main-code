# ------------------------------------
# @ project     : Regional_Bias_Profile_Panel (ACP Style)
# @ Author      : JJXiong (Modified by Assistant)
# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridspec

# ================= 🎨 ACP 风格全局配置 =================
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
mpl.rcParams['mathtext.fontset'] = 'stixsans'
mpl.rcParams['axes.linewidth'] = 1.0
mpl.rcParams['xtick.major.width'] = 1.0
mpl.rcParams['ytick.major.width'] = 1.0
mpl.rcParams['xtick.direction'] = 'in'
mpl.rcParams['ytick.direction'] = 'in'
mpl.rcParams['xtick.top'] = False
mpl.rcParams['ytick.right'] = False
mpl.rcParams['font.size'] = 14

# ------------------------------------
# 1. 基础配置与数据读取 (保持不变)
# ------------------------------------
def get_v_grid():
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt","r",encoding="gbk") as f:
        data=f.readlines()
    cen=data[1::2]
    CEN=[]
    for i in cen:
        i=i[35:41]
        CEN.append(float(i))
    return np.array(CEN[::-1])[1:24]

def get_latlon_grid():
    lon_arr = np.linspace(70, 150, 33)
    lat_arr = np.linspace(0, 60, 31)
    return lon_arr, lat_arr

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

def get_region_mask(lon_arr, lat_arr, lon_box, lat_box):
    lon_idx = np.where((lon_arr >= lon_box[0]) & (lon_arr <= lon_box[1]))[0]
    lat_idx = np.where((lat_arr >= lat_box[0]) & (lat_arr <= lat_box[1]))[0]
    if len(lon_idx) == 0 or len(lat_idx) == 0: return None, None
    return slice(lon_idx[0], lon_idx[-1]+1), slice(lat_idx[0], lat_idx[-1]+1)

def extract_region_profile(data_3d, lon_slice, lat_slice):
    region_data = data_3d[lon_slice, lat_slice, :]
    profile_mean = np.nanmean(region_data, axis=(0, 1))
    return profile_mean, None # Bias图暂时不需要空间标准差

# ------------------------------------
# 4. 主绘图函数 (🔥 核心修改)
# ------------------------------------
def plot_bias_panel(mean_cal, mean_gc, mean_tf, al, lon_arr, lat_arr):
    regions = {
        "NCP":     [115.0, 120.0, 36.0, 42.0],
        "Taklamakan":       [80.0,  87.5,  38.0, 42.0],
        "IGP":      [77.5,  85.0,  26.0, 30.0],
        "Indochina":        [97.5,  105.0, 16.0, 22.0],
        "Tibet":            [85.0,  92.5,  32.0, 36.0],
        "W. Pacific":       [130.0, 145.0, 16.0, 24.0]
    }
    
    # 画布设置
    fig, axes = plt.subplots(2, 3, figsize=(14, 14), sharey=True)
    axes = axes.flatten()
    
    # 🔥 颜色配置 (保持与上一张图一致)
    # GC = 蓝色虚线 (Original Error)
    # TF = 红色实线 (Remaining Error)
    style_gc = {'color': '#1f77b4', 'ls': '-', 'lw': 2.0, 'label': 'Bias (GC - Obs)'}
    style_tf = {'color': '#d62728', 'ls': '-',  'lw': 2.5, 'label': 'Bias (TF - Obs)'}
    
    # 子图编号
    labels_abc = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

    for i, (name, box) in enumerate(regions.items()):
        ax = axes[i]
        
        # 提取数据
        lon_sl, lat_sl = get_region_mask(lon_arr, lat_arr, box[:2], box[2:])
        if lon_sl is None: continue
            
        p_cal, _ = extract_region_profile(mean_cal, lon_sl, lat_sl)
        p_gc,  _ = extract_region_profile(mean_gc,  lon_sl, lat_sl)
        p_tf,  _ = extract_region_profile(mean_tf,  lon_sl, lat_sl)
        
        # 计算偏差
        bias_gc = p_gc - p_cal
        bias_tf = p_tf - p_cal
        
        # 🔥 1. 绘制 0 值参考线 (黑色细线)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8, alpha=0.8)
        
        # 🔥 2. 绘制阴影 (填充 TF 偏差到 0 轴的区域)
        # 用红色半透明填充，强调修正后的偏差非常小
        ax.fill_betweenx(al, 0, bias_tf, color=style_tf['color'], alpha=0.15, edgecolor='none')

        # 🔥 3. 绘制偏差曲线
        ax.plot(bias_gc, al, **style_gc)
        ax.plot(bias_tf, al, **style_tf)
        
        # 装饰
        ax.text(0.05, 0.93, f"{labels_abc[i]} {name}", transform=ax.transAxes, 
                fontsize=14, va='top')
        ax.grid(True, linestyle=':', linewidth=0.5, color='gray', alpha=0.6)
        
        # 🔥 4. 对称坐标轴设置
        # 找出最大的绝对偏差值，然后两边对称
        max_bias = max(np.max(np.abs(bias_gc)), np.max(np.abs(bias_tf)))
        limit = max_bias * 1.15 # 稍微留点余量
        if limit < 0.02: limit = 0.02 # 防止除零或范围过小
        ax.set_xlim(-limit, limit)
        ax.set_ylim(0, 6) # 高度限制
        
        # 刻度设置
        ax.minorticks_on()
        ax.tick_params(axis='both', which='major', length=6, width=1.0)
        ax.tick_params(axis='both', which='minor', length=3, width=0.6)
        
        # 标签
        if i >= 3: 
            # 使用 LaTeX 数学字体
            ax.set_xlabel("EC Bias ($km^{-1}$)", fontsize=14)
        if i % 3 == 0: 
            ax.set_ylabel("Height (km AGL)", fontsize=14)

        # 图例 (只在第1个图显示)
        if i == 0:
            ax.legend(loc='upper right', fontsize=12, frameon=False)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.1, hspace=0.08)
    
    save_path = '/home/jjxiong/figure/DL/exp21_cv/Vertical_Bias_Profile_ACP.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"🎉 Bias Plot saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    path = '/data2/jjxiong/TF_GC_outputdata/resample/exp21_cv/v28/'
    version = 'v28'
    year_list = [2017]
    
    al = get_v_grid()
    lon_arr, lat_arr = get_latlon_grid()
    mean_cal, mean_gc, mean_tf = get_yearly_mean_data(path, year_list, version)

    if mean_cal is not None:
        plot_bias_panel(mean_cal, mean_gc, mean_tf, al, lon_arr, lat_arr)
    else:
        print("请先确保数据读取成功！")
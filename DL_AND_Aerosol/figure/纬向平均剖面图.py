# ------------------------------------
# @ project     : Regional_Profile_Panel (ACP Publication Ready)
# @ Author      : JJXiong (Modified for ACP Style)
# @ EndTime     : 2025/12/07
# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib import rcParams

# ==========================================
#  ACP 期刊绘图风格设置
# ==========================================
# 设置字体为 Times New Roman (ACP 标准)
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',  # 数学公式字体兼容
    "font.size": 12,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.titlesize": 14,
    "axes.linewidth": 1.2
}
rcParams.update(config)

# ------------------------------------
# 1. 基础配置与网格定义 (保持原逻辑)
# ------------------------------------
def get_v_grid():
    # 你的垂直网格定义
    # 注意：请确保路径存在，否则这里会报错。为了演示，我保留了你的读取逻辑
    try:
        with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt","r",encoding="gbk") as f:
            data=f.readlines()
        cen=data[1::2]
        CEN=[]
        for i in cen:
            i=i[35:41]
            CEN.append(float(i))
        return np.array(CEN[::-1])[1:24]
    except:
        # 如果找不到文件，提供一个默认高度层用于测试
        print("Warning: Height file not found, using dummy height.")
        return np.linspace(0.1, 6.0, 23)

def get_latlon_grid():
    lon_arr = np.linspace(70, 150, 33)
    lat_arr = np.linspace(0, 60, 31)
    return lon_arr, lat_arr

# ------------------------------------
# 2. 数据读取 (保持原逻辑)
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
    if len(list_cal) == 0:
        return None, None, None
        
    mean_cal = np.nanmean(np.array(list_cal), axis=0)
    mean_gc = np.nanmean(np.array(list_gc), axis=0)
    mean_tf = np.nanmean(np.array(list_tf), axis=0)
    return mean_cal, mean_gc, mean_tf

# ------------------------------------
# 3. 定制化绘图 (核心修改部分)
# ------------------------------------

def create_custom_cmap():
    """
    创建适合气溶胶的 White-Blue-Green-Yellow-Red 色标
    White (0值背景) -> Blue (低值) -> Green -> Yellow -> Red (高值) -> DarkRed
    """
    colors = ['#ffffff', '#a1d4ff', '#4fa3ff', '#00cc44', '#eeee00', '#ff6600', '#ff0000', '#8b0000']
    # 也可以使用 'WhiteBlueGreenYellowRed' 这种经典气象色标
    cmap = mcolors.LinearSegmentedColormap.from_list('WhBlGrYeRe', colors, N=256)
    return cmap

def plot_zonal_mean_acp(mean_cal, mean_gc, mean_tf, lat_arr, al):
    """
    绘制 ACP 风格的纬向平均剖面图
    """
    # 1. 计算纬向平均 (Lat, Alt)
    zm_cal = np.nanmean(mean_cal, axis=0).T 
    zm_gc = np.nanmean(mean_gc, axis=0).T
    zm_tf = np.nanmean(mean_tf, axis=0).T
    
    # 2. 设定统一的 Levels (色标刻度)
    # 为了让刻度整齐，我们要向上取整找到一个漂亮的 Max 值
    global_max = np.nanmax([zm_cal, zm_gc, zm_tf])
    
    # 手动设定一个合适的上限，或者自动计算。
    # 建议：如果你的最大值大约是 0.234，设为 0.25 或 0.30 会让刻度很整齐。
    # 这里我写一个逻辑：向上取整到最近的 0.05
    max_limit = np.ceil(global_max * 20) / 20  # 例如 0.234 -> 0.25
    if max_limit < 0.1: max_limit = 0.1 # 避免全白
    
    # 生成整齐的刻度，例如 [0, 0.01, 0.02, ... max_limit]
    # 使用 20-30 个层级保证颜色平滑
    levels = np.linspace(0, max_limit, 26) 
    
    # 创建画布
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True, sharey=True, constrained_layout=True)
    
    # 获取自定义色标
    cmap = create_custom_cmap()
    
    # 绘图循环
    data_list = [zm_cal, zm_gc, zm_tf]
    titles = ["(a) CALIOP (Obs)", "(b) GEOS-Chem (Ori)", "(c) Corrected (TF)"]
    
    plotted_contours = []
    
    for i, ax in enumerate(axes):
        # 填充等值线
        cf = ax.contourf(lat_arr, al, data_list[i], 
                         levels=levels, 
                         cmap=cmap, 
                         extend='max') # extend='max' 箭头指向更大值
        plotted_contours.append(cf)
        
        # 添加网格线 (关键：帮助对比中心位移)
        # alpha=0.3 保持隐约可见，不喧宾夺主
        ax.grid(True, linestyle='--', color='gray', alpha=0.4, linewidth=0.8)
        
        # 标题 (加粗，左对齐或居中)
        ax.set_title(titles[i], loc='left', fontsize=14, pad=10)
        
        # Y轴标签
        ax.set_ylabel("Height (km AGL)", fontsize=13)
        
        # 可以在图中标注最大值出现的位置（可选）
        # mx = np.nanmax(data_list[i])
        # ax.text(0.02, 0.9, f"Max: {mx:.3f}", transform=ax.transAxes, fontsize=10)

    # 设置 X 轴
    axes[2].set_xlabel("Latitude (°N)", fontsize=13)
    axes[2].set_xlim(lat_arr[0], lat_arr[-1])
    axes[2].set_ylim(0, 6) # 假设高度是 0-6km
    
    # ------------------------------------------------
    # 单独添加 Colorbar (放置在右侧)
    # ------------------------------------------------
    # 使用 fig.colorbar 自动依附于这一组图
    # aspect=30 控制色棒的长宽比
    cbar = fig.colorbar(cf, ax=axes, orientation='vertical', shrink=0.95, aspect=35, pad=0.03)
    
    # 色棒标签
    cbar.set_label('Extinction Coefficient ($km^{-1}$)', fontsize=14, labelpad=15)
    
    # 优化色棒刻度 (整齐的数字)
    # 使用 MaxNLocator 自动找整齐的 5-6 个刻度
    cbar.locator = mticker.MaxNLocator(nbins=6) 
    cbar.update_ticks()
    
    # 强制格式化为 2位或3位小数
    cbar.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
    cbar.ax.tick_params(labelsize=12)

    # 保存图片
    save_path = '/home/jjxiong/figure/DL/exp23_cv/lat_mean_plot_ACP.png'
    plt.savefig(save_path, dpi=600, bbox_inches='tight') # 投递建议 600 dpi
    print(f"Figure saved to {save_path}")
    plt.show()

# ------------------------------------
# 主程序
# ------------------------------------
if __name__ == "__main__":
    # 配置
    path = '/data2/jjxiong/TF_GC_outputdata/resample/exp23_cv/v28/'
    version = 'v28'
    year_list = [2019] 
    
    # 1. 获取高度轴和经纬度网格
    al = get_v_grid()
    lon_arr, lat_arr = get_latlon_grid()
    
    # 2. 读取数据
    # 为了测试绘图逻辑，如果没有数据文件，下面会报错。
    # 确保路径正确
    mean_cal, mean_gc, mean_tf = get_yearly_mean_data(path, year_list, version)
    
    if mean_cal is not None:
        # 数据掩码处理 (保持一致性)
        mean_cal = np.where(np.isnan(mean_gc), np.nan, mean_cal)
        
        # 绘图
        plot_zonal_mean_acp(mean_cal, mean_gc, mean_tf, lat_arr, al)
    else:
        print("No data loaded. Please check file paths.")
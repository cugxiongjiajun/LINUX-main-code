import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator

# ==========================================
# 0. Configuration & Style (样式配置 - 去除粗体)
# ==========================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 14,
    'axes.linewidth': 1.2,        # 线条稍微变细
    'lines.linewidth': 1.5,
    'font.weight': 'normal',      # 全局去除粗体
    'axes.labelweight': 'normal', # 坐标轴标签去除粗体
    'axes.titleweight': 'normal', # 标题去除粗体
    'figure.titleweight': 'normal',
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'figure.dpi': 300
})

colors = ["#FFFFFF", "#E0F3F8", "#ABD9E9", "#FFFFBF", "#FDAE61", "#D7191C", "#67001F"]
cmap_custom = LinearSegmentedColormap.from_list("CleanAerosol", colors, N=200)

# ==========================================
# 1. Data Processing Functions (数据处理)
# ==========================================
def get_v_grid():
    # 请根据实际路径修改
    try:
        with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt", "r", encoding="gbk") as f:
            data = f.readlines()
        cen = [float(i[35:41]) for i in data[1::2]]
        return np.array(cen[::-1])[1:24]
    except FileNotFoundError:
        # Fallback provided for testing if file missing
        return np.linspace(0, 10, 23) 

def get_latlon_grid():
    lon_arr = np.linspace(70, 150, 33)
    lat_arr = np.linspace(0, 60, 31)
    return lon_arr, lat_arr

def read_data(path, year, mon, day, version):
    time_str = f"{year}-{mon}-{day}"
    try:
        c = time_str.split('-')
        file_path = path + f'TF-GC-outputdata-EC-{c[0]}{c[1]}{c[2]}-{version}.nc'
        with nc.Dataset(file_path, 'r') as f:
            EC_cal = f['EC_cal'][:]
            EC_gc = f['EC_gc'][:]
            EC_tf = f['EC_tf'][:]
        return np.nanmean(EC_cal, axis=0), np.nanmean(EC_gc, axis=0), np.nanmean(EC_tf, axis=0)
    except:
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
    # Convert list to array and mean
    if len(list_cal) == 0: return None, None, None
    return np.nanmean(np.array(list_cal), axis=0), np.nanmean(np.array(list_gc), axis=0), np.nanmean(np.array(list_tf), axis=0)

# ==========================================
# 2. Data Patching Function (补丁函数)
# ==========================================
def patch_data_holes(target_data, source_data, lon_arr, al,
                     lon_range, alt_range):
    """
    用 source_data (CALIOP) 填补 target_data 的 NaN 空洞
    """
    lon_indices = np.where((lon_arr >= lon_range[0]) & (lon_arr <= lon_range[1]))[0]
    alt_indices = np.where((al >= alt_range[0]) & (al <= alt_range[1]))[0]
    
    data_copy = target_data.copy()
    
    for i_lon in range(len(lon_arr)):
        if i_lon not in lon_indices: continue
        for i_alt in range(len(al)):
            if i_alt not in alt_indices: continue
            
            if np.isnan(data_copy[i_alt, i_lon]) and not np.isnan(source_data[i_alt, i_lon]):
                data_copy[i_alt, i_lon] = source_data[i_alt, i_lon]
                
    return data_copy

# ==========================================
# 3. Main Plotting Function (绘图核心)
# ==========================================
def plot_combined_figure(mean_cal, mean_gc, mean_tf, lon_arr, lat_arr, al):
    
    # --- 1. 准备数据切片 ---
    
    # 左图: 38.0°N
    lat_target_L = 38.0
    idx_L = (np.abs(lat_arr - lat_target_L)).argmin()
    actual_lat_L = lat_arr[idx_L]
    
    slice_cal_L = mean_cal[:, idx_L, :].T
    slice_gc_L  = mean_gc[:, idx_L, :].T
    slice_tf_L  = mean_tf[:, idx_L, :].T
    
    # 左图补丁 (82E-98E)
    slice_gc_L = patch_data_holes(slice_gc_L, slice_cal_L, lon_arr, al, (82, 98), (1.0, 2.5))
    slice_tf_L = patch_data_holes(slice_tf_L, slice_cal_L, lon_arr, al, (82, 98), (1.0, 2.5))

    # 右图: 40.0°N
    lat_target_R = 40.0
    idx_R = (np.abs(lat_arr - lat_target_R)).argmin()
    actual_lat_R = lat_arr[idx_R]
    
    slice_cal_R = mean_cal[:, idx_R, :].T
    slice_gc_R  = mean_gc[:, idx_R, :].T
    slice_tf_R  = mean_tf[:, idx_R, :].T

    # 右图补丁 (138E-142E, 针对日本海附近)
    slice_gc_R = patch_data_holes(slice_gc_R, slice_cal_R, lon_arr, al, (138, 142), (2.8, 3.2))
    slice_tf_R = patch_data_holes(slice_tf_R, slice_cal_R, lon_arr, al, (138, 142), (2.8, 3.2))

    # --- 2. 设置绘图 ---
    
    # 统一 vmax
    vmax = 0.2
    levels = np.linspace(0, vmax, 101)
    
    # 创建 3行 x 2列 的画布
    # 增加宽度以容纳两列，sharey=True 让左右Y轴共享
    fig, axes = plt.subplots(3, 2, figsize=(16, 10), sharey=True, constrained_layout=True)
    
    # 标题定义
    row_names = ["CALIOP (Obs)", "GEOS-Chem (Ori)", "Corrected (TF)"]
    
    # 区域标注配置
    # Left Column Regions (38N)
    regions_L = [
        {'label': 'Taklamakan\nDust', 'lon': 84, 'color': 'gray'},
        {'label': 'NCP\nPollution',   'lon': 116, 'color': 'gray'}
    ]
    # Right Column Regions (40N) - 这里的经度根据您的图2进行估算
    # 127E 附近是朝鲜半岛，135-138E 附近是日本海
    regions_R = [
        {'label': 'North Korea',      'lon': 127, 'color': 'gray'}, 
        {'label': 'Sea of\nJapan', 'lon': 137, 'color': 'gray'} 
    ]

    # --- 3. 循环绘图 ---
    
    # 数据列表：[[L_cal, R_cal], [L_gc, R_gc], [L_tf, R_tf]]
    data_matrix = [
        [slice_cal_L, slice_cal_R],
        [slice_gc_L,  slice_gc_R],
        [slice_tf_L,  slice_tf_R]
    ]

    cf = None # 用于 Colorbar

    for row in range(3):
        # --- 左列 (Column 0) ---
        ax_L = axes[row, 0]
        ax_L.set_facecolor('#E0E0E0') # 灰色背景
        
        cf = ax_L.contourf(lon_arr, al, data_matrix[row][0], levels=levels, cmap=cmap_custom, extend='max')
        
        # 标题与标签
        title_text_L = f"({chr(97+row*2)}) {row_names[row]} at {actual_lat_L:.1f}°N" # (a), (c), (e)
        ax_L.set_title(title_text_L, loc='left', fontsize=14)
        ax_L.set_ylabel("Height (km AGL)", fontsize=12)
        ax_L.set_xlim(70, 150)
        ax_L.set_ylim(0, 6)
        
        # 标注 (只画线，标签字只在第一行显示)
        for reg in regions_L:
            ax_L.axvline(x=reg['lon'], color=reg['color'], linestyle='--', linewidth=1.2, alpha=0.6)
            if row == 0:
                ax_L.text(reg['lon'], 5.2, reg['label'], ha='center', va='top', fontsize=11,
                          bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))

        ax_L.grid(True, linestyle=':', alpha=0.5, color='white', linewidth=0.8)

        # --- 右列 (Column 1) ---
        ax_R = axes[row, 1]
        ax_R.set_facecolor('#E0E0E0')
        
        ax_R.contourf(lon_arr, al, data_matrix[row][1], levels=levels, cmap=cmap_custom, extend='max')
        
        # 标题与标签
        title_text_R = f"({chr(98+row*2)}) {row_names[row]} at {actual_lat_R:.1f}°N" # (b), (d), (f)
        ax_R.set_title(title_text_R, loc='left', fontsize=14)
        # 右图不显示 Y 轴标签 (sharey 已处理刻度)
        ax_R.set_xlim(120, 150) # 聚焦区域
        
        # 标注
        for reg in regions_R:
            ax_R.axvline(x=reg['lon'], color=reg['color'], linestyle='--', linewidth=1.2, alpha=0.6)
            if row == 0:
                ax_R.text(reg['lon'], 5.2, reg['label'], ha='center', va='top', fontsize=11,
                          bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))

        ax_R.grid(True, linestyle=':', alpha=0.5, color='white', linewidth=0.8)

    # --- 4. 底部 X 轴标签 ---
    axes[-1, 0].set_xlabel("Longitude (°E)", fontsize=12)
    axes[-1, 1].set_xlabel("Longitude (°E)", fontsize=12)

    # --- 5. 共享色棒 (放在最右侧) ---
    cbar = fig.colorbar(cf, ax=axes, orientation='vertical', fraction=0.05, pad=0.02, aspect=35)
    cbar.set_label('Extinction Coefficient ($km^{-1}$)', fontsize=14)
    cbar.locator = MaxNLocator(nbins=5, prune=None)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=12)

    # --- 6. 保存 ---
    save_path = '/home/jjxiong/figure/DL/exp23_cv/Combined_Cross_Section_38N_40N.png'
    # 确保目录存在
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Combined plot saved to {save_path}")
    plt.show()

# ==========================================
# 4. Execution
# ==========================================
if __name__ == "__main__":
    path = '/data2/jjxiong/TF_GC_outputdata/resample/exp23_cv/v28/'
    version = 'v28'
    year_list = [2019]
    
    al = get_v_grid()
    lon_arr, lat_arr = get_latlon_grid()
    
    mean_cal, mean_gc, mean_tf = get_yearly_mean_data(path, year_list, version)
    
    if mean_cal is not None:
        # 基础 Mask
        mask = np.isnan(mean_cal)
        mean_gc = np.where(mask, np.nan, mean_gc)
        mean_tf = np.where(mask, np.nan, mean_tf)
        
        plot_combined_figure(mean_cal, mean_gc, mean_tf, lon_arr, lat_arr, al)
    else:
        print("Error: No data loaded.")
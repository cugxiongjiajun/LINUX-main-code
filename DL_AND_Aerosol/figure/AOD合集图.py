# ------------------------------------
# @ project     : AOD_ACP_Composite_Final_Custom_Cmap_Shp
# @ Author      : JJXiong
# @ Time        : 2025/12/13
# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader  # [新增] 用于读取shp文件
import matplotlib.gridspec as gridspec
import matplotlib.colors as colors
from scipy import stats
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import os
import re # [新增] 用于解析文本

# ================= 配置区域 =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.0

PATH_DICT = {
    2017: '/data2/jjxiong/TF_GC_outputdata/resample/exp21_cv/v28/',
    2018: '/data2/jjxiong/TF_GC_outputdata/resample/exp22_cv/v28/',
    2019: '/data2/jjxiong/TF_GC_outputdata/resample/exp23_cv/v28/'
}
VERSION = 'v28'

# 路径设置
CMAP_PATH = '/home/jjxiong/WhGrYlRd.txt'
SHP_PATH = '/home/jjxiong/world/world.shp' # 通常 world.shp 包含国界线信息

MAP_VMIN, MAP_VMAX = 0, 0.8
SCATTER_XLIM, SCATTER_YLIM = (0, 0.8), (0, 0.8)
DENSITY_VMIN, DENSITY_VMAX = 1, 100

# ================= 工具函数 =================

def load_custom_cmap(file_path):
    """
    读取自定义RGB文本文件并创建Colormap
    """
    try:
        rgb_list = []
        with open(file_path, 'r') as f:
            for line in f:
                # 使用正则查找行内的数字
                # 这种方式可以忽略 等杂质，只提取RGB数值
                nums = [int(x) for x in re.findall(r'\d+', line)]
                
                # 假设每一行主要包含3个RGB值 (R G B)，有时候可能包含索引
                # 我们取最后3个数字作为 R, G, B
                if len(nums) >= 3:
                    rgb = nums[-3:]
                    # 归一化到 0-1
                    rgb_list.append([x/255.0 for x in rgb])
        
        if not rgb_list:
            print("Warning: Failed to parse colors. Using standard cmap.")
            return 'YlOrRd'
            
        # 创建 LinearSegmentedColormap
        custom_cmap = colors.LinearSegmentedColormap.from_list('WhGrYlRd', rgb_list)
        print(f"Successfully loaded custom colormap from {file_path}")
        return custom_cmap
    except Exception as e:
        print(f"Error loading colormap: {e}. Using standard cmap.")
        return 'YlOrRd'

def get_v_grid():
    try:
        with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt", "r", encoding="gbk") as f:
            data = f.readlines()
        edg = [float(i[35:41]) for i in data[::2]]
        return np.array(edg[::-1])
    except FileNotFoundError:
        return np.ones(48) 

def read_data_daily(path, year, mon, day, version):
    time_str = f"{year}-{mon}-{day}"
    try:
        date = datetime.strptime(time_str, "%Y-%m-%d").date()
        date_str = str(date).split('-')
        filename = f'TF-GC-outputdata-EC-{date_str[0]}{date_str[1]}{date_str[2]}-{version}.nc'
        file_path = os.path.join(path, filename)
        
        if not os.path.exists(file_path):
            return None, None, None, None, None

        with nc.Dataset(file_path, 'r') as f:
            EC_cal = f['EC_cal'][:]
            EC_gc = f['EC_gc'][:]
            EC_tf = f['EC_tf'][:]
            lon = f['lon'][:]
            lat = f['lat'][:]
        return np.nanmean(EC_cal, axis=0), np.nanmean(EC_gc, axis=0), np.nanmean(EC_tf, axis=0), lon, lat
    except:
        return None, None, None, None, None

def process_year_data(year, path, version, al_box):
    print(f"Processing Year: {year}...")
    EC_cal_list, EC_gc_list, EC_tf_list = [], [], []
    lon_out, lat_out = None, None
    valid_days = 0

    for mon in range(1, 13):
        if mon in [1, 3, 5, 7, 8, 10, 12]: daynum = 31
        elif mon in [4, 6, 9, 11]: daynum = 30
        else: daynum = 29 if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0) else 28
            
        for day in range(1, daynum + 1):
            c, g, t, lon, lat = read_data_daily(path, year, mon, day, version)
            if c is not None:
                EC_cal_list.append(c)
                EC_gc_list.append(g)
                EC_tf_list.append(t)
                valid_days += 1
                if lon_out is None: lon_out, lat_out = lon, lat

    if valid_days == 0: return None, None, None, None, None

    EC_cal_year = np.array(EC_cal_list)
    EC_gc_year = np.array(EC_gc_list)
    EC_tf_year = np.array(EC_tf_list)
    thickness = al_box[1:24][np.newaxis, np.newaxis, :]
    
    AOD_gc = np.nansum(np.nanmean(EC_gc_year, axis=0) * thickness, axis=2)
    AOD_cal = np.nansum(np.nanmean(EC_cal_year, axis=0) * thickness, axis=2)
    AOD_tf = np.nansum(np.nanmean(EC_tf_year, axis=0) * thickness, axis=2)

    return AOD_cal, AOD_gc, AOD_tf, lon_out, lat_out

def add_stats_box(ax, x, y):
    mask = ~np.isnan(x) & ~np.isnan(y)
    x_valid, y_valid = x[mask], y[mask]
    if len(x_valid) == 0: return

    slope, intercept, r_value, p_value, std_err = stats.linregress(x_valid, y_valid)
    mae = np.mean(np.abs(x_valid - y_valid))
    rmse = np.sqrt(np.mean((x_valid - y_valid)**2))
    
    x_range = np.linspace(0, 1, 100)
    y_pred = slope * x_range + intercept
    ax.plot(x_range, y_pred, 'k-', linewidth=1.5, label='Fit')
    ax.plot([0, 0.8], [0, 0.8], 'k--', linewidth=1.0, alpha=0.5, label='1:1')

    stats_text = (f'R = {r_value:.2f}\n'
                  f'RMSE = {rmse:.3f}\n'
                  f'MAE = {mae:.3f}\n'
                  f'Slope = {slope:.2f}')
    
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='square,pad=0.2', facecolor='white', alpha=0.8, edgecolor='gray'))

def plot_density_scatter(ax, x, y):
    heatmap, xedges, yedges = np.histogram2d(x, y, bins=100, range=[SCATTER_XLIM, SCATTER_YLIM])
    x_bins = np.digitize(x, xedges) - 1
    y_bins = np.digitize(y, yedges) - 1
    x_bins = np.clip(x_bins, 0, 99)
    y_bins = np.clip(y_bins, 0, 99)
    densities = heatmap[x_bins, y_bins]
    
    mask = densities > 0
    scatter = ax.scatter(x[mask], y[mask], c=densities[mask], 
                     cmap=density_cmap_acp, # 使用改进后的密度色标
                     norm=colors.LogNorm(vmin=DENSITY_VMIN, vmax=DENSITY_VMAX),
                     s=15, marker='o', edgecolors='none', alpha=0.8)
    
    ax.set_xlim(SCATTER_XLIM)
    ax.set_ylim(SCATTER_YLIM)
    ax.set_aspect('equal', adjustable='box')
    return scatter

def get_acp_cmaps():
    """
    为ACP期刊定制的两个Colormap：
    1. aod_cmap: 用于地图，仿MODIS风格 (白-浅蓝-绿-黄-红-深红)
    2. density_cmap: 用于散点图，替代Jet (白-蓝-绿-黄-红) 或 使用 Turbo
    """
    # --- 1. 定义 AOD 地图色标 (White -> Yellow -> Red 风格) ---
    # 这种配色在大气领域非常标准：低值为白/蓝，高值为红
    # 颜色节点：纯白 -> 浅青 -> 亮绿 -> 鹅黄 -> 橙红 -> 深红
    colors_aod = [
        '#FFFFFF', # 0.0 White
        '#A1DBE3', # 0.2 Light Blue
        '#A3F285', # 0.4 Light Green
        '#F7D85C', # 0.6 Yellow
        '#F76E5C', # 0.8 Orange Red
        '#AD0C0C'  # 1.0 Dark Red
    ]
    aod_cmap = colors.LinearSegmentedColormap.from_list('ACP_AOD', colors_aod)
    
    # --- 2. 定义密度散点图色标 (替代 Jet) ---
    # 方案 A: 使用 Turbo (Python 3.8+ matplotlib自带，如果没有可以用下面的定义)
    try:
        density_cmap = plt.get_cmap('turbo')
        # 如果背景是白的，建议把turbo的底色设为白色，避免低密度点看起来像黑色
        # 创建一个新的cmap，将起始颜色设为白色
        turbo_colors = density_cmap(np.linspace(0, 1, 256))
        turbo_colors[0, :] = [1, 1, 1, 1] # 将最小值设为纯白
        density_cmap = colors.LinearSegmentedColormap.from_list('WhiteTurbo', turbo_colors)
    except:
        # 方案 B: 手动定义一个类似 Jet 但更科学的 Wh-Bu-Gr-Yl-Rd
        colors_density = ['#FFFFFF', '#4575B4', '#74ADD1', '#ABD9E9', '#FDAE61', '#F46D43', '#D73027']
        density_cmap = colors.LinearSegmentedColormap.from_list('ACP_Density', colors_density)

    return aod_cmap, density_cmap

# ================= 主程序 =================
if __name__ == "__main__":
    # 1. 准备数据和辅助资源
    al_box_edg = get_v_grid()
    al_box = np.diff(al_box_edg)
    
    aod_cmap_acp, density_cmap_acp = get_acp_cmaps()
    
    # [新增] 准备Shapefile Feature
    # 如果文件存在，创建一个feature对象
    world_feature = None
    if os.path.exists(SHP_PATH):
        try:
            print(f"Loading shapefile from {SHP_PATH}...")
            reader = shpreader.Reader(SHP_PATH)
            # 创建Feature：透明填充(facecolor='none')，黑色边框(edgecolor='black')
            world_feature = cfeature.ShapelyFeature(reader.geometries(), ccrs.PlateCarree(), 
                                                  facecolor='none', edgecolor='black', linewidth=0.5) # 线宽0.5比较精致
        except Exception as e:
            print(f"Error loading shapefile: {e}. Will use default borders.")
    else:
        print(f"Shapefile not found at {SHP_PATH}. Will use default borders.")

    # 2. 设置画布布局
    fig = plt.figure(figsize=(22, 12), dpi=300) 
    gs = gridspec.GridSpec(5, 5, figure=fig, 
                           width_ratios=[1.35, 1.35, 1.35, 1.0, 1.0], 
                           height_ratios=[1, 1, 1, 0.15, 0.05], 
                           wspace=0.2, hspace=0.1) # 稍微增加 wspace 防止粘连
    years = [2017, 2018, 2019]
    col_labels = ['CALIOP', 'GEOS-Chem', 'GC-Transformer', 'CALIOP vs GC', 'CALIOP vs GC-TF']
    panel_labels = [['(a1)', '(a2)', '(a3)', '(a4)', '(a5)'],
                    ['(b1)', '(b2)', '(b3)', '(b4)', '(b5)'],
                    ['(c1)', '(c2)', '(c3)', '(c4)', '(c5)']]

    map_mesh = None
    scatter_mesh = None
    any_plot_success = False

    # 3. 循环绘图
    for i, year in enumerate(years):
        path = PATH_DICT[year]
        AOD_cal, AOD_gc, AOD_tf, lon, lat = process_year_data(year, path, VERSION, al_box)
        
        if AOD_cal is None: continue
        any_plot_success = True

        # --- 绘制地图 (前3列) ---
        data_maps = [AOD_cal, AOD_gc, AOD_tf]
        for j in range(3):
            ax = fig.add_subplot(gs[i, j], projection=ccrs.PlateCarree())
            
            # [修改] 使用 custom_cmap
            map_mesh = ax.pcolormesh(lon, lat, data_maps[j], 
                         shading='auto', cmap=aod_cmap_acp, # 使用ACP风格色标
                         vmin=MAP_VMIN, vmax=MAP_VMAX, transform=ccrs.PlateCarree())
            
            # [修改] 添加国界线
            if world_feature:
                ax.add_feature(world_feature)
            else:
                ax.add_feature(cfeature.BORDERS, linestyle='-', linewidth=0.5)
            
            # 仍然保留海岸线，通常这样看更清楚，如果不想要可以注释掉
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5, color='black')
            
            # 为了美观，可以添加淡色陆地背景（如果Shapefile没有覆盖所有陆地）
            # 但既然用了自定义shp，通常背景留白或用极淡的灰色即可
            # ax.add_feature(cfeature.LAND, facecolor='#F8F8F8', zorder=0) 
            
            gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.3, linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            gl.left_labels = True if j == 0 else False
            gl.bottom_labels = True if i == 2 else False
            gl.xformatter = LONGITUDE_FORMATTER
            gl.yformatter = LATITUDE_FORMATTER
            gl.xlabel_style = {'size': 10}
            gl.ylabel_style = {'size': 10}
            
            if i == 0: ax.set_title(col_labels[j], fontsize=14, fontweight='bold', pad=12)
            if j == 0: ax.text(-0.25, 0.5, str(year), transform=ax.transAxes, 
                       fontsize=16, fontweight='bold', va='center', rotation=90)
            
            # 标签在右下角
            ax.text(0.95, 0.05, panel_labels[i][j], transform=ax.transAxes, 
                   fontsize=12, fontweight='bold', va='bottom', ha='right',
                   bbox=dict(boxstyle='square,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))

        # --- 绘制散点图 (后2列) ---
        scatter_pairs = [(AOD_cal.flatten(), AOD_gc.flatten()), (AOD_cal.flatten(), AOD_tf.flatten())]
        for k in range(2):
            col_idx = 3 + k
            ax = fig.add_subplot(gs[i, col_idx])
            ax.set_box_aspect(1)
            x_data, y_data = scatter_pairs[k]
            
            scatter_mesh = plot_density_scatter(ax, x_data, y_data)
            add_stats_box(ax, x_data, y_data)
            
            if i == 2: ax.set_xlabel('CALIOP AOD', fontsize=11)
            else: ax.set_xticklabels([])
            if k == 0: ax.set_ylabel('Model AOD', fontsize=11)
            
            if i == 0: ax.set_title(col_labels[col_idx], fontsize=14, fontweight='bold', pad=12)
            
            ax.text(0.95, 0.05, panel_labels[i][col_idx], transform=ax.transAxes, 
                   fontsize=12, fontweight='bold', va='bottom', ha='right',
                   bbox=dict(boxstyle='square,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))
            
            ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
            ax.tick_params(axis='both', labelsize=10)

    # 4. 绘制Colorbars并保存
    if any_plot_success:
        cax_map = fig.add_subplot(gs[4, 0:3])
        cbar_map = fig.colorbar(map_mesh, cax=cax_map, orientation='horizontal')
        cbar_map.set_label('Aerosol Optical Depth (AOD)', fontsize=12)
        cbar_map.ax.tick_params(labelsize=10)
        
        cax_scatter = fig.add_subplot(gs[4, 3:5])
        cbar_scatter = fig.colorbar(scatter_mesh, cax=cax_scatter, orientation='horizontal')
        cbar_scatter.set_label('Point Density (Count)', fontsize=12)
        cbar_scatter.set_ticks([1, 10, 100])
        cbar_scatter.set_ticklabels(['$10^0$', '$10^1$', '$10^2$'])
        cbar_scatter.ax.tick_params(labelsize=10)

        plt.subplots_adjust(bottom=0.08, top=0.93, left=0.06, right=0.96)
        
        output_path = '/home/jjxiong/figure/DL/AOD_ACP_Composite_Custom_Cmap_Shp.png'
        print(f"Saving figure to {output_path}...")
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
    else:
        print("Error: No data loaded.")
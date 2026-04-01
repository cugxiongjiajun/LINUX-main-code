import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import matplotlib.gridspec as gridspec
import matplotlib.colors as colors
import matplotlib.ticker as mticker
from scipy import stats
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import os

# ================= 配置区域 =================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.0

# 基础路径定义
BASE_DIR_DATA = '/data2/jjxiong/TF_GC_outputdata/resample/'
SHP_PATH = '/home/jjxiong/world/world.shp'
VERSION = 'v28'
DENSITY_VMIN = 1 
# 注意：DENSITY_VMAX 已经被移除，改为在 SCENARIOS 中定义

# --- 核心配置列表 ---
COMMON_WIDTH_RATIOS = [1.3, 1.3, 1.3, 0.2, 1.0, 1.0]

SCENARIOS = [
    {
        'id': 2017, 'label': '2017', 'type': 'folder', 'group': 'Asia',
        'path': os.path.join(BASE_DIR_DATA, 'exp21_cv/v28/'),
        'vmax_map': 0.8, 'limit_scatter': 0.8, 
        'density_vmax': 100, # 亚洲密度最大值 100
        'extent': [70, 150, 0, 60],
        'panel_labels': ['(a1)', '(a2)', '(a3)', '(a4)', '(a5)']
    },
    {
        'id': 2018, 'label': '2018', 'type': 'folder', 'group': 'Asia',
        'path': os.path.join(BASE_DIR_DATA, 'exp22_cv/v28/'),
        'vmax_map': 0.8, 'limit_scatter': 0.8, 
        'density_vmax': 100, # 亚洲密度最大值 100
        'extent': [70, 150, 0, 60],
        'panel_labels': ['(b1)', '(b2)', '(b3)', '(b4)', '(b5)']
    },
    {
        'id': 2019, 'label': '2019', 'type': 'folder', 'group': 'Asia',
        'path': os.path.join(BASE_DIR_DATA, 'exp23_cv/v28/'),
        'vmax_map': 0.8, 'limit_scatter': 0.8, 
        'density_vmax': 100, # 亚洲密度最大值 100
        'extent': [70, 150, 0, 60],
        'panel_labels': ['(c1)', '(c2)', '(c3)', '(c4)', '(c5)']
    },
    {
        'id': 2018, 'label': '2018 NA', 'type': 'folder', 'group': 'NA',
        'path': '/data2/jjxiong/TF_GC_outputdata/resample/exp100_cv/v28/', 
        'vmax_map': 0.12, 'limit_scatter': 0.12,
        'density_vmax': 10,  # 🔥 修改点：NA 密度最大值设为 20
        'extent': [-130, -70, 17.5, 62.5], 
        'panel_labels': ['(d1)', '(d2)', '(d3)', '(d4)', '(d5)']
    }
]

# ================= 工具函数 =================
def get_v_grid():
    try:
        with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt", "r", encoding="gbk") as f:
            data = f.readlines()
        edg = [float(i[35:41]) for i in data[::2]]
        return np.array(edg[::-1])
    except FileNotFoundError: return np.ones(48)

def get_acp_cmaps():
    colors_aod = ['#FFFFFF', '#A1DBE3', '#A3F285', '#F7D85C', '#F76E5C', '#AD0C0C']
    aod_cmap = colors.LinearSegmentedColormap.from_list('ACP_AOD', colors_aod)
    aod_cmap.set_bad(color='white')
    try:
        density_cmap = plt.get_cmap('turbo')
        turbo_colors = density_cmap(np.linspace(0, 1, 256))
        turbo_colors[0, :] = [1, 1, 1, 1]
        density_cmap = colors.LinearSegmentedColormap.from_list('WhiteTurbo', turbo_colors)
    except:
        colors_density = ['#FFFFFF', '#4575B4', '#74ADD1', '#ABD9E9', '#FDAE61', '#F46D43', '#D73027']
        density_cmap = colors.LinearSegmentedColormap.from_list('ACP_Density', colors_density)
    return aod_cmap, density_cmap

def read_data_daily(path, year, mon, day, version):
    time_str = f"{year}-{mon}-{day}"
    try:
        date = datetime.strptime(time_str, "%Y-%m-%d").date()
        date_str = str(date).split('-')
        filename = f'TF-GC-outputdata-EC-{date_str[0]}{date_str[1]}{date_str[2]}-{version}.nc'
        file_path = os.path.join(path, filename)
        if not os.path.exists(file_path): return None, None, None, None, None
        with nc.Dataset(file_path, 'r') as f:
            EC_cal, EC_gc, EC_tf = f['EC_cal'][:], f['EC_gc'][:], f['EC_tf'][:]
            lon, lat = f['lon'][:], f['lat'][:]
        return np.nanmean(EC_cal, axis=0), np.nanmean(EC_gc, axis=0), np.nanmean(EC_tf, axis=0), lon, lat
    except: return None, None, None, None, None

def process_folder_data(year, path, version, al_box):
    print(f"Scanning Folder: {path} for Year: {year}...")
    EC_cal_list, EC_gc_list, EC_tf_list = [], [], []
    lon_out, lat_out = None, None
    valid_count = 0
    for mon in range(1, 13):
        if mon in [1, 3, 5, 7, 8, 10, 12]: daynum = 31
        elif mon in [4, 6, 9, 11]: daynum = 30
        else: daynum = 29 if (year%4==0 and year%100!=0) or (year%400==0) else 28
        for day in range(1, daynum + 1):
            c, g, t, lon, lat = read_data_daily(path, year, mon, day, version)
            if c is not None:
                EC_cal_list.append(c)
                EC_gc_list.append(g)
                EC_tf_list.append(t)
                valid_count += 1
                if lon_out is None: lon_out, lat_out = lon, lat
    
    print(f"  Found {valid_count} valid files.")
    if not EC_cal_list: return None, None, None, None, None
    thickness = al_box[1:24][np.newaxis, np.newaxis, :]
    raw_cal = np.array(EC_cal_list)
    raw_gc = np.array(EC_gc_list)
    raw_tf = np.array(EC_tf_list)
    AOD_cal = np.nansum(np.nanmean(raw_cal, axis=0) * thickness, axis=2)
    AOD_gc = np.nansum(np.nanmean(raw_gc, axis=0) * thickness, axis=2)
    AOD_tf = np.nansum(np.nanmean(raw_tf, axis=0) * thickness, axis=2)
    AOD_cal = np.where(AOD_cal == 0, np.nan, AOD_cal)
    AOD_gc = np.where(np.isnan(AOD_cal), np.nan, AOD_gc)
    AOD_tf = np.where(np.isnan(AOD_cal), np.nan, AOD_tf)
    return AOD_cal, AOD_gc, AOD_tf, lon_out, lat_out

def add_stats_box(ax, x, y, limit_max):
    mask = ~np.isnan(x) & ~np.isnan(y)
    x_valid, y_valid = x[mask], y[mask]
    if len(x_valid) == 0: return
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_valid, y_valid)
    mae = np.mean(np.abs(x_valid - y_valid))
    rmse = np.sqrt(np.mean((x_valid - y_valid)**2))
    x_range = np.linspace(0, limit_max * 1.2, 100)
    y_pred = slope * x_range + intercept
    ax.plot(x_range, y_pred, 'k-', linewidth=1.5, label='Fit')
    ax.plot([0, limit_max], [0, limit_max], 'k--', linewidth=1.0, alpha=0.5, label='1:1')
    stats_text = (f'R = {r_value:.2f}\nRMSE = {rmse:.3f}\nMAE = {mae:.3f}\nSlope = {slope:.2f}')
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='square,pad=0.2', facecolor='white', alpha=0.9, edgecolor='gray'))

# 🔥 修改点：增加 vmax 参数
def plot_density_scatter(ax, x, y, density_cmap, limit_max, vmax_density):
    heatmap, xedges, yedges = np.histogram2d(x, y, bins=100, range=[(0, limit_max), (0, limit_max)])
    x_bins = np.digitize(x, xedges) - 1; y_bins = np.digitize(y, yedges) - 1
    x_bins = np.clip(x_bins, 0, 99); y_bins = np.clip(y_bins, 0, 99)
    densities = heatmap[x_bins, y_bins]
    mask = densities > 0
    # 使用传入的 vmax_density
    scatter = ax.scatter(x[mask], y[mask], c=densities[mask], cmap=density_cmap,
                     norm=colors.LogNorm(vmin=DENSITY_VMIN, vmax=vmax_density),
                     s=12, marker='o', edgecolors='none', alpha=0.9)
    ax.set_xlim(0, limit_max)
    ax.set_ylim(0, limit_max)
    return scatter

# ================= 主程序 =================
if __name__ == "__main__":
    al_box_edg = get_v_grid()
    al_box = np.diff(al_box_edg)
    aod_cmap_acp, density_cmap_acp = get_acp_cmaps()
    
    if os.path.exists(SHP_PATH):
        try:
            reader = shpreader.Reader(SHP_PATH)
            world_feature = cfeature.ShapelyFeature(reader.geometries(), ccrs.PlateCarree(), 
                                                  facecolor='none', edgecolor='black', linewidth=0.5)
        except: world_feature = None
    else: world_feature = None

    fig = plt.figure(figsize=(20, 16), dpi=300) 

    gs_asia = gridspec.GridSpec(4, 6, figure=fig,
                                top=0.95, bottom=0.32, left=0.05, right=0.95,
                                height_ratios=[1, 1, 1, 0.08], 
                                width_ratios=COMMON_WIDTH_RATIOS, 
                                wspace=0.08, hspace=0.2) 

    gs_na = gridspec.GridSpec(2, 6, figure=fig,
                              top=0.28, bottom=0.05, left=0.05, right=0.95,
                              height_ratios=[1, 0.08], 
                              width_ratios=COMMON_WIDTH_RATIOS, 
                              wspace=0.08, hspace=0.2)

    col_labels = ['CALIOP (Obs)', 'GEOS-Chem (Ori)', 'Corrected (TF)', 'CALIOP vs GC', 'CALIOP vs GC-TF']

    asia_map_mesh, asia_scat_mesh = None, None
    na_map_mesh, na_scat_mesh = None, None

    for idx, scen in enumerate(SCENARIOS):
        print(f"Processing Scenario: {scen['label']}")
        AOD_cal, AOD_gc, AOD_tf, lon, lat = process_folder_data(scen['id'], scen['path'], VERSION, al_box)
        if AOD_cal is None: continue

        if scen['group'] == 'Asia':
            current_gs = gs_asia
            row_in_gs = idx 
        else:
            current_gs = gs_na
            row_in_gs = 0 

        # --- 绘制地图 (前3列) ---
        data_maps = [AOD_cal, AOD_gc, AOD_tf]
        for j in range(3):
            ax = fig.add_subplot(current_gs[row_in_gs, j], projection=ccrs.PlateCarree())
            if scen['extent']: ax.set_extent(scen['extent'], crs=ccrs.PlateCarree())
            ax.set_facecolor('white')

            mesh = ax.pcolormesh(lon, lat, data_maps[j], shading='auto', cmap=aod_cmap_acp,
                                 vmin=0, vmax=scen['vmax_map'], transform=ccrs.PlateCarree())
            
            if scen['group'] == 'Asia' and idx == 0: asia_map_mesh = mesh
            if scen['group'] == 'NA': na_map_mesh = mesh

            if world_feature: ax.add_feature(world_feature)
            else: ax.add_feature(cfeature.BORDERS, linewidth=0.5)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
            
            gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.3, linestyle='--')
            gl.top_labels = False; gl.right_labels = False
            gl.left_labels = True if j == 0 else False
            gl.bottom_labels = True 
            
            if scen['group'] == 'Asia':
                gl.xlocator = mticker.FixedLocator([80, 100, 120, 140])
            else:
                gl.xlocator = mticker.FixedLocator([-120, -100, -80])

            gl.xformatter = LONGITUDE_FORMATTER
            gl.yformatter = LATITUDE_FORMATTER
            gl.xlabel_style = {'size': 10}
            gl.ylabel_style = {'size': 10}
            
            if scen['group'] == 'Asia' and idx == 0: 
                ax.set_title(col_labels[j], fontsize=14, pad=12)
            if j == 0: 
                ax.text(-0.25, 0.5, scen['label'], transform=ax.transAxes, 
                        fontsize=16, va='center', rotation=90)
            
            ax.text(0.95, 0.05, scen['panel_labels'][j], transform=ax.transAxes, 
                    fontsize=12, va='bottom', ha='right',
                    bbox=dict(boxstyle='square,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))

        # --- 绘制散点图 (后2列) ---
        scatter_pairs = [(AOD_cal.flatten(), AOD_gc.flatten()), (AOD_cal.flatten(), AOD_tf.flatten())]
        for k in range(2):
            col_idx_gs = 4 + k 
            col_idx_label = 3 + k
            
            ax = fig.add_subplot(current_gs[row_in_gs, col_idx_gs])
            ax.set_box_aspect(1) 
            ax.tick_params(axis='both', which='both', direction='in', top=True, right=True)

            x_data, y_data = scatter_pairs[k]
            # 🔥 修改点：传入 scen['density_vmax']
            scat = plot_density_scatter(ax, x_data, y_data, density_cmap_acp, scen['limit_scatter'], scen['density_vmax'])
            add_stats_box(ax, x_data, y_data, scen['limit_scatter'])
            
            if scen['group'] == 'Asia' and idx == 0: asia_scat_mesh = scat
            if scen['group'] == 'NA': na_scat_mesh = scat

            if scen['group'] == 'Asia' and idx == 0: 
                ax.set_title(col_labels[col_idx_label], fontsize=14, pad=12)
            
            if k == 0: 
                ax.set_ylabel('Model AOD', fontsize=11)
            else:
                ax.set_ylabel('')
                ax.set_yticklabels([])

            lmax = scen['limit_scatter']
            ticks = np.linspace(0, lmax, 5)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            if k == 1: ax.set_yticklabels([])

            show_xlabel = False
            if scen['group'] == 'Asia':
                if idx == 2: 
                    show_xlabel = True
            else:
                show_xlabel = True
            
            if show_xlabel:
                ax.set_xlabel('CALIOP AOD', fontsize=11)
            else:
                ax.set_xlabel('')
                ax.set_xticklabels([])

            ax.text(0.95, 0.05, scen['panel_labels'][col_idx_label], transform=ax.transAxes, 
                    fontsize=12, va='bottom', ha='right',
                    bbox=dict(boxstyle='square,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))

    # --- 绘制 Colorbars ---
    if asia_map_mesh:
        cax_map = fig.add_subplot(gs_asia[3, 0:3])
        cb_map = fig.colorbar(asia_map_mesh, cax=cax_map, orientation='horizontal')
        cb_map.set_label('AOD (Asia)', fontsize=11)
        
        cax_scat = fig.add_subplot(gs_asia[3, 4:6])
        cb_scat = fig.colorbar(asia_scat_mesh, cax=cax_scat, orientation='horizontal')
        cb_scat.set_label('Count Density', fontsize=11)
        cb_scat.set_ticks([1, 10, 100]); cb_scat.set_ticklabels(['$10^0$', '$10^1$', '$10^2$'])

    if na_map_mesh:
        cax_map = fig.add_subplot(gs_na[1, 0:3])
        cb_map = fig.colorbar(na_map_mesh, cax=cax_map, orientation='horizontal')
        cb_map.set_label('AOD (NA 2018) ', fontsize=11)
        
        # 🔥 修改点：NA 区域色棒处理 (Max=20)
        cax_scat = fig.add_subplot(gs_na[1, 4:6])
        cb_scat = fig.colorbar(na_scat_mesh, cax=cax_scat, orientation='horizontal')
        cb_scat.set_label('Count Density', fontsize=11)
        # 将刻度设置为 1, 10
        cb_scat.set_ticks([1, 10])
        cb_scat.set_ticklabels(['$10^0$', '$10^1$'])
        cb_scat.minorticks_off()

    output_path = '/home/jjxiong/figure/DL/AOD_ACP_Composite_Final_Refined_v7.png'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"Saving figure to {output_path}...")
    plt.savefig(output_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.show()
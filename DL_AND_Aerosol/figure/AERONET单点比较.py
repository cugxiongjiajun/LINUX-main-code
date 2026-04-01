import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import glob
import os
import warnings
import netCDF4 as nc

# ===========================
# 0. 全局设置
# ===========================
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
    'font.size': 14,
    'axes.linewidth': 1.5,
    'lines.linewidth': 2.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'figure.dpi': 300
})

# ---------------- 配置区 ----------------
NEW_NC_ROOT = '/data2/jjxiong/TF_GC_outputdata/exp23_cv/final_nc_2019/'
AERONET_ROOT = '/data2/jjxiong/AERONET'
GRID_FILE_PATH = "/home/jjxiong/code/GEOS-Chem/mainlevel47.txt"
SAVE_PATH = '/home/jjxiong/figure/DL/case/AOD_specific_cases_fixed.png'

TARGET_SITES = {
    'Beijing-CAMS (Urban)': {'lat': 39.93, 'lon': 116.32, 'aeronet_name': 'Beijing-CAMS', 'target_time': '2019-09-30 19:00'},
    'Kanpur (Mixed)':       {'lat': 26.51, 'lon': 80.23,  'aeronet_name': 'Kanpur',       'target_time': '2019-04-30 08:00'},
    'Nong_Khai (Fire)':     {'lat': 17.80, 'lon': 102.74, 'aeronet_name': 'Nong_Khai',    'target_time': '2019-02-22 07:00'},
}

# ===========================
# 1. 垂直层厚计算
# ===========================
def get_v_grid():
    # 确保路径正确
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt","r",encoding="gbk") as f:
        data=f.readlines()
    edg=data[::2]
    cen=data[1::2]
    EDG=[]
    CEN=[]
    for i in edg:
        i=i[35:41]
        EDG.append(float(i))
    for i in cen:
        i=i[35:41]
        CEN.append(float(i))
    # 确保返回的是从小到大的高度序列 (Surface -> TOA)
    return np.array(EDG[::-1]), np.array(CEN[::-1])




al_box_edg,_ = get_v_grid()
al_box = np.diff(al_box_edg)[1:24]
    

def calculate_aod(ds_var):
    """计算 AOD: sum(Var * box_height)"""
    if ds_var is None: return None
    # 使用 numpy 直接相乘，避免 xarray 维度名称不匹配的问题
    # 只要最后一维长度是 23 即可
    if ds_var.shape[-1] == len(al_box):
        return (ds_var * al_box).sum(dim=ds_var.dims[-1], skipna=True)
    else:
        print(f"Shape mismatch in AOD calc: {ds_var.shape} vs {al_box.shape}")
        return None

# ===========================
# 2. 数据读取工具 (核心修正部分)
# ===========================
def get_grid_indices(sample_file, site_lat, site_lon):
    """获取最近格点的索引 (修正版)"""
    try:
        with nc.Dataset(sample_file) as src:
            # 读取经纬度网格
            # 根据您的 ncdump，变量名是 'lon' 和 'lat'
            grid_lon = src.variables['lon'][:] 
            grid_lat = src.variables['lat'][:] 
        
        # 计算距离平方
        dist_sq = (grid_lat - site_lat)**2 + (grid_lon - site_lon)**2
        
        # 找到最小距离的索引
        # unravel_index 返回的是 (dim0_idx, dim1_idx)
        # 在您的文件中 dimensions: lon=33, lat=31
        # 所以 dist_sq 的形状是 (33, 31) -> (lon, lat)
        # min_idx[0] 对应 lon 的索引，min_idx[1] 对应 lat 的索引
        min_idx = np.unravel_index(np.argmin(dist_sq, axis=None), dist_sq.shape)
        
        idx_lon = min_idx[0]
        idx_lat = min_idx[1]
        
        return idx_lon, idx_lat
    except Exception as e:
        print(f"Error finding grid indices: {e}")
        return None, None

def load_period_data(center_time, site_lat, site_lon, window_days=3):
    center_date = pd.to_datetime(center_time)
    start_date = center_date - pd.Timedelta(days=window_days)
    end_date = center_date + pd.Timedelta(days=window_days)
    date_range = pd.date_range(start_date, end_date, freq='D')

    # 1. 获取一次索引
    sample_files = glob.glob(os.path.join(NEW_NC_ROOT, '*.nc'))
    if not sample_files: return None
    
    # 修正：调用新的 get_grid_indices
    idx_lon, idx_lat = get_grid_indices(sample_files[0], site_lat, site_lon)
    if idx_lon is None: return None

    # 2. 加载数据
    data_list = []
    print(f"   Loading data (Lon idx: {idx_lon}, Lat idx: {idx_lat})...")
    
    for d in date_range:
        d_str = d.strftime('%Y%m%d')
        fpath = os.path.join(NEW_NC_ROOT, f"GC-CAL-TF_{d_str}.nc")
        
        if not os.path.exists(fpath): continue
            
        try:
            with xr.open_dataset(fpath, drop_variables=['lon', 'lat']) as ds:
                # 显式指定维度名称进行索引
                ds_point = ds.isel(lon=idx_lon, lat=idx_lat)[['EC_gc', 'EC_tf']].load()
                
                # 重建时间轴
                file_times = pd.date_range(d, periods=24, freq='H')
                ds_point = ds_point.assign_coords(time=file_times)
                data_list.append(ds_point)
        except Exception as e:
            continue
            
    if not data_list: return None
    return xr.concat(data_list, dim='time').sortby('time')

def read_aeronet_site(site_folder_name):
    """读取 AERONET"""
    if site_folder_name is None: return None
    # 尝试递归搜索
    files = glob.glob(os.path.join(AERONET_ROOT, site_folder_name, "**", "*_processed.csv"), recursive=True)
    if not files: # 尝试简单搜索
        files = glob.glob(os.path.join(AERONET_ROOT, site_folder_name, "*_processed.csv"))
    
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            # 严格按照您原始代码的格式解析
            if 'Date(dd:mm:yyyy)' in df.columns:
                df['datetime'] = pd.to_datetime(
                    df['Date(dd:mm:yyyy)'] + ' ' + df['Time(hh:mm:ss)'], 
                    format='%d:%m:%Y %H:%M:%S', errors='coerce'
                )
                df = df.dropna(subset=['datetime'])
                dfs.append(df)
        except: continue
        
    if not dfs: return None
    return pd.concat(dfs).sort_values('datetime').set_index('datetime')

# ===========================
# 3. 绘图主程序
# ===========================
def plot_specific_cases(target_sites):
    n_sites = len(target_sites)
    fig, axes = plt.subplots(1, n_sites, figsize=(6.5 * n_sites, 5.5))
    if n_sites == 1: axes = [axes]
    else: axes = axes.flatten()

    for i, (name, info) in enumerate(target_sites.items()):
        ax = axes[i]
        target_t = pd.to_datetime(info['target_time'])
        print(f"\nProcessing {name}...")

        # 1. 模型数据
        ds = load_period_data(target_t, info['lat'], info['lon'])
        if ds is not None:
            aod_gc = calculate_aod(ds['EC_gc'])
            aod_tf = calculate_aod(ds['EC_tf'])
            
            # 绘图
            ax.plot(ds.time, aod_gc, c='dodgerblue', ls='--', lw=2.5, alpha=0.9, label='GEOS-Chem')
            ax.plot(ds.time, aod_tf, c='crimson', ls='-', lw=3.0, alpha=0.9, label='Transformer')
            
            # 设置显示范围 (以目标时间为中心)
            ax.set_xlim(ds.time.values[0], ds.time.values[-1])
        else:
            ax.text(0.5, 0.5, "No Model Data", ha='center', transform=ax.transAxes)

        # 2. AERONET 数据
        df_aero = read_aeronet_site(info['aeronet_name'])
        if df_aero is not None and ds is not None:
            # 截取时间段
            start_t, end_t = ds.time.values[0], ds.time.values[-1]
            mask = (df_aero.index >= start_t) & (df_aero.index <= end_t)
            df_sub = df_aero[mask]
            
            # 优先选择 532nm > 500nm
            col = 'AOD_532nm' if 'AOD_532nm' in df_sub.columns else 'AOD_500nm'
            
            if col in df_sub.columns and not df_sub.empty:
                ax.scatter(df_sub.index, df_sub[col], c='black', s=45, marker='o', 
                           edgecolors='white', lw=0.8, label='AERONET', zorder=10)

        # 3. 装饰
        ax.axvline(x=target_t, c='gray', ls=':', lw=2, label='Target Time')
        ax.set_title(f"{name}", fontweight='bold', fontsize=16, pad=10)
        
        # 日期格式化
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
        
        ax.set_ylim(bottom=0)
        ax.grid(True, which='major', ls='--', alpha=0.6)
        
        if i == 0:
            ax.set_ylabel('AOD', fontweight='bold', fontsize=14)
            # 去重图例
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=11, framealpha=0.9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    plt.savefig(SAVE_PATH, bbox_inches='tight')
    print(f"\n✅ Fixed plot saved to: {SAVE_PATH}")
    plt.show()

if __name__ == "__main__":
    plot_specific_cases(TARGET_SITES)
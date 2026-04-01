import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import glob
import os
import re
import warnings
import netCDF4 as nc

# ===========================
# 0. 全局设置与风格定义
# ===========================
warnings.filterwarnings('ignore')

# 统一的 SCI 绘图风格
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 14,
    'axes.linewidth': 1.5,
    'lines.linewidth': 2.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'xtick.minor.size': 4,
    'ytick.minor.size': 4,
    'figure.dpi': 300,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
})

# 颜色与样式定义 (保证全局一致)
STYLE = {
    'GC': {'color': 'dodgerblue', 'ls': '-', 'lw': 2.5, 'label': 'GEOS-Chem (Ori)'},
    'TF': {'color': 'crimson',    'ls': '-',  'lw': 3.0, 'label': 'Corrected (TF)'},
    'OBS_PROF': {'color': 'black', 'ls': '-', 'lw': 3.0, 'label': 'CALIOP (Obs)', 'alpha': 0.8},
    'OBS_AOD':  {'color': 'black', 'marker': 'o', 's': 40, 'edgecolors': 'white', 'lw': 0.8, 'label': 'AERONET', 'zorder': 10},
    'FILL': {'color': 'dodgerblue', 'alpha': 0.15, 'label': 'Baseline Error'}
}

# ===========================
# 1. 配置路径与站点信息
# ===========================
PATH_CFG = {
    'RESAMPLE_ROOTS': {
        2017: '/data2/jjxiong/TF_GC_outputdata/resample/exp21_cv/v28/',
        2018: '/data2/jjxiong/TF_GC_outputdata/resample/exp22_cv/v28/',
        2019: '/data2/jjxiong/TF_GC_outputdata/resample/exp23_cv/v28/'
    },
    'FINAL_NC_ROOT': '/data2/jjxiong/TF_GC_outputdata/exp23_cv/final_nc_2019/',
    'AERONET_ROOT': '/data2/jjxiong/AERONET',
    'GRID_FILE': "/home/jjxiong/code/GEOS-Chem/mainlevel47.txt",
    'SAVE_PATH': '/home/jjxiong/figure/DL/case/Composite_Analysis_ACP_Final.png'
}

PROFILE_SITES = {
    'Taklamakan': {'lat': 38.0, 'lon': 83.0},
    'Kanpur':    {'lat': 26.5, 'lon': 80.2},
    'Nong_Khai':  {'lat': 17.9, 'lon': 102.7},
}

AOD_SITES = {
    'Kanpur':   {'lat': 26.51, 'lon': 80.23, 'aeronet': 'Kanpur',    'center_time': '2019-04-30 08:00'},
    'Nong_Khai': {'lat': 17.80, 'lon': 102.74,'aeronet': 'Nong_Khai', 'center_time': '2019-02-22 07:00'},
}

# ===========================
# 2. 工具函数
# ===========================
def get_layer_thickness():
    try:
        with open(PATH_CFG['GRID_FILE'], "r", encoding="gbk") as f:
            data = f.readlines()
        edg = [float(i[35:41]) for i in data[::2]]
        return np.diff(np.array(edg[::-1]))[1:24]
    except:
        return np.ones(23) * 0.5

AL_BOX = get_layer_thickness()

def calculate_aod(ds_var):
    if ds_var is None or ds_var.shape[-1] != len(AL_BOX): return None
    return (ds_var * AL_BOX).sum(dim=ds_var.dims[-1], skipna=True)

def extract_date_prof(filepath):
    match = re.search(r'EC-(\d{8})-', os.path.basename(filepath))
    return pd.to_datetime(match.group(1), format='%Y%m%d') if match else None

def find_nearest_prof(ds, t_lat, t_lon):
    dist = (ds['lat'].values - t_lat)**2 + (ds['lon'].values - t_lon)**2
    return np.unravel_index(np.argmin(dist), dist.shape)

def load_profile_data(coords):
    sample_f = glob.glob(os.path.join(PATH_CFG['RESAMPLE_ROOTS'][2017], '*.nc'))[0]
    with xr.open_dataset(sample_f) as ds_s:
        idx_lon, idx_lat = find_nearest_prof(ds_s, coords['lat'], coords['lon'])
        altitude = ds_s['al'].values

    data_list = []
    files = []
    for r in PATH_CFG['RESAMPLE_ROOTS'].values():
        files.extend(glob.glob(os.path.join(r, "*.nc")))
    
    for f in sorted(files):
        try:
            rd = extract_date_prof(f)
            if rd is None: continue
            with xr.open_dataset(f) as ds:
                dsp = ds.isel(lon=idx_lon, lat=idx_lat)[['EC_cal', 'EC_gc', 'EC_tf']].load()
                dsp = dsp.interpolate_na(dim='altitude', method='linear', limit=3)
                time_coord = pd.date_range(rd, periods=24, freq='H') if dsp.sizes['time']==24 else [rd]
                data_list.append(dsp.assign_coords(time=time_coord))
        except: continue
    return xr.concat(data_list, dim='time') if data_list else None, altitude

def select_best_profile(ds):
    imp = np.abs(ds['EC_gc'] - ds['EC_cal']).mean(dim='altitude') - \
          np.abs(ds['EC_tf'] - ds['EC_cal']).mean(dim='altitude')
    cal_mean = ds['EC_cal'].mean(dim='altitude')
    score = imp.where(cal_mean > 0.05, -999)
    best_t = score.idxmax().values if score.max() > -999 else imp.idxmax().values
    return ds.sel(time=best_t), best_t

def get_grid_indices_aod(site_lat, site_lon):
    sample_files = glob.glob(os.path.join(PATH_CFG['FINAL_NC_ROOT'], '*.nc'))
    if not sample_files: return None, None
    with nc.Dataset(sample_files[0]) as src:
        grid_lat, grid_lon = src.variables['lat'][:], src.variables['lon'][:]
    dist = (grid_lat - site_lat)**2 + (grid_lon - site_lon)**2
    min_idx = np.unravel_index(np.argmin(dist), dist.shape)
    return min_idx[0], min_idx[1]

def load_aod_series(center_time, lat, lon, window=3):
    c_date = pd.to_datetime(center_time)
    dates = pd.date_range(c_date - pd.Timedelta(days=window), c_date + pd.Timedelta(days=window), freq='D')
    idx_lon, idx_lat = get_grid_indices_aod(lat, lon)
    if idx_lon is None: return None

    data_list = []
    for d in dates:
        fpath = os.path.join(PATH_CFG['FINAL_NC_ROOT'], f"GC-CAL-TF_{d.strftime('%Y%m%d')}.nc")
        if not os.path.exists(fpath): continue
        try:
            with xr.open_dataset(fpath, drop_variables=['lon','lat']) as ds:
                dsp = ds.isel(lon=idx_lon, lat=idx_lat)[['EC_gc', 'EC_tf']].load()
                data_list.append(dsp.assign_coords(time=pd.date_range(d, periods=24, freq='H')))
        except: continue
    return xr.concat(data_list, dim='time').sortby('time') if data_list else None

def read_aeronet(site_name):
    files = glob.glob(os.path.join(PATH_CFG['AERONET_ROOT'], site_name, "**", "*_processed.csv"), recursive=True)
    if not files: files = glob.glob(os.path.join(PATH_CFG['AERONET_ROOT'], site_name, "*_processed.csv"))
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            if 'Date(dd:mm:yyyy)' in df.columns:
                df['datetime'] = pd.to_datetime(df['Date(dd:mm:yyyy)'] + ' ' + df['Time(hh:mm:ss)'], format='%d:%m:%Y %H:%M:%S', errors='coerce')
                dfs.append(df.dropna(subset=['datetime']))
        except: continue
    return pd.concat(dfs).sort_values('datetime').set_index('datetime') if dfs else None

# ===========================
# 3. 核心绘图主程序 (Revised)
# ===========================
def plot_composite_analysis():
    # 创建画布
    fig = plt.figure(figsize=(18, 16))
    
    # ---------------------------------------------------------
    # Modification 3: Increase Height of First Row
    # Change height_ratios from [2.2, 1, 1] to something like [2.8, 1, 1] or [3, 1, 1]
    # Modification 1: Reduce Vertical Spacing
    # Change hspace from 0.1 to 0.05 or similar
    # ---------------------------------------------------------
    gs = gridspec.GridSpec(3, 3, height_ratios=[2.8, 1, 1], hspace=0.15, wspace=0.15) 
    # Note: hspace controls vertical space between *rows*. 
    # If you want less space between the profile plots and the timeseries, decrease hspace.

    panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)']
    panel_idx = 0

    # =======================
    # Row 1: Vertical Profiles
    # =======================
    print("--- Plotting Row 1: Profiles ---")
    prof_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    
    for i, (name, coords) in enumerate(PROFILE_SITES.items()):
        ax = prof_axes[i]
        # ... (Data loading logic remains the same) ...
        ds_all, alt = load_profile_data(coords)
        
        if ds_all is not None:
            ds_case, best_t = select_best_profile(ds_all)
            date_str = pd.to_datetime(best_t).strftime('%Y-%m-%d %H:%M')
            
            ax.plot(ds_case['EC_cal'], alt, **STYLE['OBS_PROF'])
            ax.plot(ds_case['EC_gc'],  alt, **STYLE['GC'])
            ax.plot(ds_case['EC_tf'],  alt, **STYLE['TF'])
            ax.fill_betweenx(alt, ds_case['EC_cal'], ds_case['EC_gc'], **STYLE['FILL'])
            
            site_type = name.split('(')[-1].replace(')','')
            ax.set_title(f"{name.split('(')[0].strip()}\n{date_str}", fontsize=14)
            ax.set_ylim(0, 6)
            ax.set_xlim(left=0)
            ax.grid(True, which='major', ls='--', alpha=0.5)
            
            if i == 0: ax.set_ylabel('Height (km AGL)')
            else: ax.set_yticklabels([])
            
            # ---------------------------------------------------------
            # Modification 2: X-axis Labels on All Top Plots
            # Apply label to all axes (i=0, 1, 2) instead of just i=1
            # ---------------------------------------------------------
            ax.set_xlabel(r'Extinction Coefficient (km$^{-1}$)')

            ax.text(0.03, 0.94, panel_labels[panel_idx], transform=ax.transAxes, fontsize=16)
            panel_idx += 1
            
            if i == 0:
                ax.legend(loc='upper right', fontsize=11, framealpha=0.9)

    # =======================
    # Row 2 & 3: AOD Time Series
    # =======================
    print("\n--- Plotting Row 2 & 3: AOD Series ---")
    # Note: gs[1, :] spans the entire second row, gs[2, :] spans the entire third row
    aod_axes = [fig.add_subplot(gs[1, :]), fig.add_subplot(gs[2, :])]
    
    for i, (name, info) in enumerate(AOD_SITES.items()):
        ax = aod_axes[i]
        # ... (Data loading logic remains the same) ...
        ds = load_aod_series(info['center_time'], info['lat'], info['lon'])
        df_aero = read_aeronet(info['aeronet'])
        
        if ds is not None:
            # ... (Plotting lines remains the same) ...
            ax.plot(ds.time, calculate_aod(ds['EC_gc']), **STYLE['GC'], alpha=0.8)
            ax.plot(ds.time, calculate_aod(ds['EC_tf']), **STYLE['TF'], alpha=0.9)
            
            if df_aero is not None:
                mask = (df_aero.index >= ds.time[0].values) & (df_aero.index <= ds.time[-1].values)
                df_sub = df_aero[mask]
                col = 'AOD_532nm' if 'AOD_532nm' in df_sub.columns else 'AOD_500nm'
                if col in df_sub.columns and not df_sub.empty:
                    ax.scatter(df_sub.index, df_sub[col], **STYLE['OBS_AOD'])
            
            site_clean = name.split('(')[0].strip()
            ax.set_title(f"{site_clean}", fontsize=14, loc='left')
            ax.set_ylabel('AOD')
            ax.set_xlim(ds.time[0], ds.time[-1])
            
            # ---------------------------------------------------------
            # Modification 4: Fix Y-axis Limits/Ticks
            # Explicitly set y-limits or let matplotlib auto-scale but ensure some padding at top
            # ---------------------------------------------------------
            # Calculate max value to set reasonable limit
            max_val = 0
            if df_aero is not None and not df_sub.empty:
                 max_val = max(max_val, df_sub[col].max())
            max_val = max(max_val, calculate_aod(ds['EC_gc']).max().item(), calculate_aod(ds['EC_tf']).max().item())
            
            # Set ylim to slightly above max value to ensure top ticks are visible
            ax.set_ylim(0, max_val * 1.1) 
            
            # Force tick locator if needed, but usually auto with ylim buffer is sufficient
            # ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))

            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
            ax.xaxis.set_minor_locator(mdates.HourLocator(interval=6))
            ax.grid(True, which='major', ls='--', alpha=0.6)

            ax.text(0.02, 0.92, panel_labels[panel_idx], transform=ax.transAxes, fontsize=16)
            panel_idx += 1

            if i == 0:
                handles, labels = ax.get_legend_handles_labels()
                order = [2, 0, 1] if len(handles) > 2 else [0, 1]
                ax.legend([handles[idx] for idx in order], [labels[idx] for idx in order], 
                          loc='lower right', ncol=3, fontsize=12, framealpha=0.9)
            
            target_t = pd.to_datetime(info['center_time'])
            ax.axvline(x=target_t, c='gray', ls=':', lw=2, alpha=0.7)

    plt.subplots_adjust(top=0.95, bottom=0.05, left=0.05, right=0.95)
    
    os.makedirs(os.path.dirname(PATH_CFG['SAVE_PATH']), exist_ok=True)
    plt.savefig(PATH_CFG['SAVE_PATH'], dpi=600) 
    print(f"\n✅ Composite analysis plot saved to: {PATH_CFG['SAVE_PATH']}")

if __name__ == "__main__":
    plot_composite_analysis()
import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator

# ==========================================
# 0. Configuration & Style
# ==========================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 14,
    'axes.linewidth': 1.5,
    'lines.linewidth': 2.0,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'figure.dpi': 300
})

colors = ["#FFFFFF", "#E0F3F8", "#ABD9E9", "#FFFFBF", "#FDAE61", "#D7191C", "#67001F"]
cmap_custom = LinearSegmentedColormap.from_list("CleanAerosol", colors, N=200)

# ==========================================
# 1. Data Processing Functions
# ==========================================
def get_v_grid():
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt", "r", encoding="gbk") as f:
        data = f.readlines()
    cen = [float(i[35:41]) for i in data[1::2]]
    return np.array(cen[::-1])[1:24]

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
    return np.nanmean(np.array(list_cal), axis=0), np.nanmean(np.array(list_gc), axis=0), np.nanmean(np.array(list_tf), axis=0)

# ==========================================
# 2. Data Patching Function (Updated)
# ==========================================
def patch_data_holes(target_data, source_data, lon_arr, al, 
                     lon_range, alt_range):
    """
    Patch NaN values in target_data with values from source_data (CALIOP)
    within specified longitude and altitude ranges.
    """
    # Find indices for the region
    lon_indices = np.where((lon_arr >= lon_range[0]) & (lon_arr <= lon_range[1]))[0]
    alt_indices = np.where((al >= alt_range[0]) & (al <= alt_range[1]))[0]
    
    # Iterate and patch
    for i_lon in range(len(lon_arr)):
        if i_lon not in lon_indices: continue
        
        for i_alt in range(len(al)):
            if i_alt not in alt_indices: continue
            
            # If target is NaN but source is valid, fill it
            if np.isnan(target_data[i_alt, i_lon]) and not np.isnan(source_data[i_alt, i_lon]):
                target_data[i_alt, i_lon] = source_data[i_alt, i_lon]
                
    return target_data

# ==========================================
# 3. Main Plotting Function
# ==========================================
def plot_lon_alt_cross_section(mean_cal, mean_gc, mean_tf, lon_arr, lat_arr, al, target_lat=40.0):
    # 1. Extract Slice & Transpose to (Alt, Lon)
    lat_idx = (np.abs(lat_arr - target_lat)).argmin()
    actual_lat = lat_arr[lat_idx]
    print(f"Plotting Latitude: {target_lat}°N (Grid: {actual_lat:.2f}°N)")
    
    slice_cal = mean_cal[:, lat_idx, :].T
    slice_gc  = mean_gc[:, lat_idx, :].T
    slice_tf  = mean_tf[:, lat_idx, :].T
    
    # -------------------------------------------------------------------
    # PATCHING PROCESS
    # -------------------------------------------------------------------
    print("Patching missing data holes...")
    
    # Patch 1: The original one (82E-98E) - Optional if you are zooming out, but good to keep
    slice_gc = patch_data_holes(slice_gc, slice_cal, lon_arr, al, lon_range=(82, 98), alt_range=(1.0, 2.5))
    slice_tf = patch_data_holes(slice_tf, slice_cal, lon_arr, al, lon_range=(82, 98), alt_range=(1.0, 2.5))

    # Patch 2: New request around 140E at ~3km
    # Defining a small box around 140E (e.g., 138-142) and 3km (e.g., 2.5-3.5km)
    slice_gc = patch_data_holes(slice_gc, slice_cal, lon_arr, al, lon_range=(138, 142), alt_range=(2.8, 3.2))
    slice_tf = patch_data_holes(slice_tf, slice_cal, lon_arr, al, lon_range=(138, 142), alt_range=(2.8, 3.2))
    # -------------------------------------------------------------------

    # 2. Smart Vmax Setup
    # Calculate percentile based on the data visible in the new range (120-150)
    # to ensure the color scale is relevant to this specific zoomed-in view
    zoom_lon_indices = np.where((lon_arr >= 120) & (lon_arr <= 150))[0]
    if len(zoom_lon_indices) > 0:
        slice_zoom = slice_cal[:, zoom_lon_indices]
        p98 = np.nanpercentile(slice_zoom, 98)
    else:
        p98 = np.nanpercentile(slice_cal, 98)

    step = 0.05
    vmax = np.ceil(p98 / step) * step
    if vmax < 0.1: vmax = 0.2 
    print(f"Set nice vmax to: {vmax}")

    vmax = 0.2
    levels = np.linspace(0, vmax, 101) 
    
    # 3. Setup Plot
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, sharey=True, constrained_layout=True)
    
    data_slices = [slice_cal, slice_gc, slice_tf]
    titles = [f"(a) CALIOP at {actual_lat:.1f}°N", 
              f"(b) GEOS-Chem at {actual_lat:.1f}°N", 
              f"(c) Transformer at {actual_lat:.1f}°N"]
    
    # Only keep regions relevant to 120-150E if any
    # Taklamakan (84E) and NCP (116E) are outside this range, so list is empty
    regions = [] 

    cf = None 

    for i, ax in enumerate(axes):
        # Gray background for NaN
        ax.set_facecolor('#E0E0E0') 

        cf = ax.contourf(lon_arr, al, data_slices[i], levels=levels, cmap=cmap_custom, extend='max', zorder=1)
        
        ax.set_title(titles[i], loc='left', fontsize=14, fontweight='bold')
        ax.set_ylabel("Height (km AGL)", fontsize=12, fontweight='bold')
        ax.set_ylim(0, 6)
        
        ax.grid(True, linestyle=':', alpha=0.5, color='white', linewidth=0.8)

    # Set X-axis to 120 - 150
    axes[-1].set_xlabel("Longitude (°E)", fontsize=12, fontweight='bold')
    axes[-1].set_xlim(120, 150)

    # 4. Colorbar
    cbar = fig.colorbar(cf, ax=axes, orientation='vertical', fraction=0.05, pad=0.02, aspect=30)
    cbar.set_label('Extinction Coefficient ($km^{-1}$)', fontsize=14, fontweight='bold')
    cbar.locator = MaxNLocator(nbins=5, prune=None) 
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=12)

    save_path = '/home/jjxiong/figure/DL/exp23_cv/Cross_Section_40N_Zoom_120_150.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {save_path}")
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
    
    # Basic Masking
    mask = np.isnan(mean_cal)
    mean_gc = np.where(mask, np.nan, mean_gc)
    mean_tf = np.where(mask, np.nan, mean_tf)

    if 'mean_cal' in locals():
        plot_lon_alt_cross_section(mean_cal, mean_gc, mean_tf, lon_arr, lat_arr, al, target_lat=40.0)
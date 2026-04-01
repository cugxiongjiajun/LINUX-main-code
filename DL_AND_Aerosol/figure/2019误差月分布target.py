import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from matplotlib import rcParams
import os
import matplotlib.ticker as mticker
from collections import defaultdict

# ================= 🎨 ACP Style Configuration =================
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
rcParams['font.size'] = 12
rcParams['axes.linewidth'] = 1.0

# ================= Configuration =================
NC_FILE = "/data2/jjxiong/TF_GC_outputdata/correction/correction_2019.nc"
OUT_DIR = "/home/jjxiong/figure/DL/monthly_spatial_bias" 
SHP_PATH = "/home/jjxiong/world/world.shp"

HEIGHT_THRESHOLD = 6.0
MIN_SAMPLES = 1  # Minimum samples per grid box

def get_monthly_grid_data(nc_file_path):
    """
    Reads NC file and grids data by month (1-12).
    Returns a dictionary: {month_int: grid_2d_array}
    """
    print(f"📖 Reading file: {os.path.basename(nc_file_path)} ...")
    if not os.path.exists(nc_file_path):
        return None
    
    ds = xr.open_dataset(nc_file_path)
    
    # Load variables into memory
    lat_sample = ds['lat'].values
    lon_sample = ds['lon'].values
    month_sample = ds['month'].values
    heights = ds['height'].values
    
    # We want Target (GEOS-Chem Error)
    # If you want Prediction, change to ds['prediction'].values
    target_all = ds['target'].values 
    
    # 1. Identify valid vertical layers (0-6 km)
    layer_indices = np.where(heights < HEIGHT_THRESHOLD)[0]
    
    # 2. Define grid (Unique Lat/Lons)
    # Rounding to ensure floating point consistency
    unique_lats = np.unique(np.round(lat_sample, 2))
    unique_lons = np.unique(np.round(lon_sample, 2))
    
    # Create coordinate mapping for fast indexing
    lat_map = {lat: i for i, lat in enumerate(unique_lats)}
    lon_map = {lon: i for i, lon in enumerate(unique_lons)}
    
    n_lat, n_lon = len(unique_lats), len(unique_lons)
    monthly_grids = {}

    # 3. Iterate over months
    for m in range(1, 13):
        print(f"  Processing Month {m}/12...")
        
        # Mask for current month
        month_mask = (month_sample == m)
        if np.sum(month_mask) == 0:
            monthly_grids[m] = np.full((n_lat, n_lon), np.nan)
            continue
        
        # Extract data for this month
        lats_m = np.round(lat_sample[month_mask], 2)
        lons_m = np.round(lon_sample[month_mask], 2)
        # Calculate vertical mean for each sample first
        targets_m = np.nanmean(target_all[month_mask][:, layer_indices], axis=1)
        
        # Accumulate into grid
        grid_accum = defaultdict(list)
        
        # Loop through samples (this can be optimized but works for moderate data)
        for lat, lon, val in zip(lats_m, lons_m, targets_m):
            if not np.isnan(val):
                r = lat_map.get(lat)
                c = lon_map.get(lon)
                if r is not None and c is not None:
                    grid_accum[(r, c)].append(val)
        
        # Compute grid means
        grid_final = np.full((n_lat, n_lon), np.nan)
        for (r, c), vals in grid_accum.items():
            if len(vals) >= MIN_SAMPLES:
                grid_final[r, c] = np.mean(vals)
                
        monthly_grids[m] = grid_final
        
    ds.close()
    return {'lats': unique_lats, 'lons': unique_lons, 'data': monthly_grids}

def plot_12_months(grid_info, output_dir):
    if not grid_info: return
    
    lats = grid_info['lats']
    lons = grid_info['lons']
    data_dict = grid_info['data']
    X, Y = np.meshgrid(lons, lats)
    
    # --- Determine Color Scale (Robust Percentile across all months) ---
    all_values = []
    for m in range(1, 13):
        vals = data_dict[m].flatten()
        all_values.append(vals[~np.isnan(vals)])
    
    if all_values:
        concat_vals = np.concatenate(all_values)
        limit = np.percentile(np.abs(concat_vals), 98) 
        # Round up to nice number (e.g. 0.06)
        vmax = np.ceil(limit * 100) / 100.0
        # If value is too small, set a minimum floor
        if vmax < 0.02: vmax = 0.05
        vmin = -vmax
    else:
        vmin, vmax = -0.1, 0.1
        
    print(f"🎨 Colorbar range: [{vmin}, {vmax}]")

    # --- Setup Plot: 3 Rows x 4 Cols ---
    fig, axes = plt.subplots(3, 4, figsize=(20, 12), 
                             subplot_kw={'projection': ccrs.PlateCarree()})
    axes = axes.flatten()
    
    # Adjust spacing
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.12, wspace=0.1, hspace=0.2)
    
    # Shapefile
    shp_geoms = []
    try:
        reader = shpreader.Reader(SHP_PATH)
        shp_geoms = list(reader.geometries())
    except: pass
    
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    mesh = None
    
    for i in range(12):
        month_idx = i + 1
        ax = axes[i]
        
        # 1. Map Features
        ax.set_extent([70, 150, 0, 60], crs=ccrs.PlateCarree())
        
        # Darker borders as requested previously
        ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=1.0, edgecolor='black', zorder=10)
        
        if shp_geoms:
            shape_feature = cfeature.ShapelyFeature(shp_geoms, ccrs.PlateCarree())
            ax.add_feature(shape_feature, facecolor='none', edgecolor='black', linewidth=0.8, zorder=9)
        else:
            ax.add_feature(cfeature.BORDERS, linewidth=0.8, edgecolor='black')

        # 2. Plot Data
        grid_data = data_dict[month_idx]
        mesh = ax.pcolormesh(X, Y, grid_data, cmap='RdBu_r', 
                             vmin=vmin, vmax=vmax, shading='nearest',
                             transform=ccrs.PlateCarree())
        
        # 3. Title with (a)-(l) labels
        label_char = chr(97 + i) # a, b, c...
        ax.set_title(f"({label_char}) {month_labels[i]}", loc='left', fontsize=14)
        
        # 4. Gridlines
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False
        # Left labels only for first column (0, 4, 8)
        gl.left_labels = (i % 4 == 0)
        # Bottom labels only for last row (8, 9, 10, 11)
        gl.bottom_labels = (i >= 8)
        
        gl.xlocator = mticker.FixedLocator([80, 100, 120, 140])
        gl.ylocator = mticker.FixedLocator([10, 30, 50])
        gl.xlabel_style = {'size': 11, 'color': 'black'}
        gl.ylabel_style = {'size': 11, 'color': 'black'}

    # --- Shared Colorbar ---
    # Position: Bottom center
    cbar_ax = fig.add_axes([0.2, 0.06, 0.6, 0.025])
    cb = plt.colorbar(mesh, cax=cbar_ax, orientation='horizontal', extend='both')
    cb.set_label('AEC Bias (GEOS-Chem - CALIOP) [$km^{-1}$]', fontsize=16)
    cb.ax.tick_params(labelsize=14)
    
    # Save
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, '2019_Monthly_Spatial_Bias.png')
        plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
        print(f"🎉 Monthly spatial bias plot saved to: {save_path}")
    
    plt.close()

if __name__ == "__main__":
    grid_res = get_monthly_grid_data(NC_FILE)
    if grid_res:
        plot_12_months(grid_res, OUT_DIR)
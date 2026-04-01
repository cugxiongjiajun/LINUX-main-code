# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/11/24
# @ env         :python3116
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.gridspec as gridspec

# ------------------------------------

def get_v_grid():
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
    return np.array(EDG[::-1]),np.array(CEN[::-1])

def read_data(path,year,mon,day,version):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    #f = nc.Dataset(path + f'TF-GC-inputdata-EC-{c[0]}{c[1]}{c[2]}.nc', 'r')
    f = nc.Dataset(path + f'TF-GC-outputdata-EC-{c[0]}{c[1]}{c[2]}-{version}.nc', 'r')
    EC_cal = f['EC_cal'][:] #(24, 33, 31, 23)
    EC_gc = f['EC_gc'][:]
    EC_tf = f['EC_tf'][:]
    lon = f['lon'][:]
    lat = f['lat'][:]
    return np.nanmean(EC_cal,axis=0),np.nanmean(EC_gc,axis=0),np.nanmean(EC_tf,axis=0),lon,lat

if __name__=="__main__":
    #path = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC/'
    path = '/data2/jjxiong/TF_GC_outputdata/resample/exp100_cv/v28/'
    al_box_edg,_ = get_v_grid()
    al_box = np.diff(al_box_edg)
    EC_cal_year = []
    EC_gc_year = []
    EC_tf_year = []
    version = 'v28'
    for year in [2018]:
        for mon in range(1,13):
            if mon in [1, 3, 5, 7, 8, 10, 12]:
                daynum = 31
            elif mon in [4, 6, 9, 11]:
                daynum = 30
            else:
                if (year % 4 == 0 & year % 100 != 0) | (year % 400 == 0):
                    daynum = 29
                else:
                    daynum = 28
            for day in range(1,daynum+1):
                try:
                    EC_cal_day,EC_gc_day,EC_tf_day,lon,lat = read_data(path,year,mon,day,version)
                    EC_cal_year.append(EC_cal_day)
                    EC_gc_year.append(EC_gc_day)
                    EC_tf_year.append(EC_tf_day)
                except:
                    print(f"{year}-{mon}-{day}" + ' is not found !')
                    continue
    
    EC_cal_year = np.array(EC_cal_year)
    EC_gc_year = np.array(EC_gc_year)
    EC_tf_year = np.array(EC_tf_year)
    #print(EC_cal_year.shape, EC_gc_year.shape)
    
    AOD_gc = np.nansum(np.nanmean(EC_gc_year,axis=0)*al_box[1:24][np.newaxis, np.newaxis, :],axis = 2)
    AOD_cal = np.nansum(np.nanmean(EC_cal_year,axis=0)*al_box[1:24][np.newaxis, np.newaxis, :],axis = 2)
    AOD_tf = np.nansum(np.nanmean(EC_tf_year,axis=0)*al_box[1:24][np.newaxis, np.newaxis, :],axis = 2)
    
    # 统一色棒范围
    #vmin = min(np.nanmin(AOD_gc), np.nanmin(AOD_cal), np.nanmin(AOD_tf))
    #vmax = max(np.nanmax(AOD_gc), np.nanmax(AOD_cal), np.nanmax(AOD_tf))
    vmin = 0
    vmax = 0.15
    
    # 使用gridspec来精确控制布局
    fig = plt.figure(figsize=(24, 7))
    gs = gridspec.GridSpec(2, 3, height_ratios=[20, 1], hspace=0.05, wspace=0.05)
    # 创建三个子图
    axes = []
    for i in range(3):
        ax = fig.add_subplot(gs[0, i], projection=ccrs.PlateCarree())
        axes.append(ax)
    
    # 左图：CALIOP
    mesh0 = axes[0].pcolormesh(lon, lat, AOD_cal, shading='auto', cmap='rainbow', vmin=vmin, vmax=vmax)
    axes[0].add_feature(cfeature.COASTLINE)
    axes[0].add_feature(cfeature.BORDERS, linestyle=':')
    axes[0].add_feature(cfeature.LAND, facecolor='lightgray', zorder=0)
    axes[0].gridlines(draw_labels=['left', 'bottom'], linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
    axes[0].set_title("CALIOP")
    # 中图：GC
    mesh1 = axes[1].pcolormesh(lon, lat, AOD_gc, shading='auto', cmap='rainbow', vmin=vmin, vmax=vmax)
    axes[1].add_feature(cfeature.COASTLINE)
    axes[1].add_feature(cfeature.BORDERS, linestyle=':')
    axes[1].add_feature(cfeature.LAND, facecolor='lightgray', zorder=0)
    axes[1].gridlines(draw_labels=['bottom'], linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
    axes[1].set_title("GEOS-Chem")
    # 右图：TF
    mesh2 = axes[2].pcolormesh(lon, lat, AOD_tf, shading='auto', cmap='rainbow', vmin=vmin, vmax=vmax)
    axes[2].add_feature(cfeature.COASTLINE)
    axes[2].add_feature(cfeature.BORDERS, linestyle=':')
    axes[2].add_feature(cfeature.LAND, facecolor='lightgray', zorder=0)
    axes[2].gridlines(draw_labels=['bottom'], linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
    axes[2].set_title("Transformer")
    
    
    # 创建与子图等宽的colorbar
    cbar_ax = fig.add_subplot(gs[1, :])  # 占据第二行的所有列
    cbar = fig.colorbar(mesh1, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('AOD')
    plt.tight_layout(rect=[0, 0.1, 1, 1])  # 保留底部空间给 colorbar
    plt.show()
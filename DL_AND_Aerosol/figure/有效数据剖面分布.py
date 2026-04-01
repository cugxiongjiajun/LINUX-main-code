# ------------------------------------

# @ project     :figure_val_data_frequency
# @ Author      :JJXiong
# @ StateTime   :2025/12/08
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import glob
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl
from datetime import datetime, timedelta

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
    return np.nanmean(EC_cal,axis=3),np.nanmean(EC_gc,axis=3),np.nanmean(EC_tf,axis=3),lon,lat

if __name__=="__main__":
    path = '/data2/jjxiong/TF_GC_outputdata/resample/exp22_cv/v28/'
    al_box_edg,_ = get_v_grid()
    al_box = np.diff(al_box_edg)
    EC_cal_year = []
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
                    EC_cal_day,_,_,lon,lat = read_data(path,year,mon,day,version)
                    EC_cal_year.append(EC_cal_day)
                    
                except:
                    print(f"{year}-{mon}-{day}" + ' is not found !')
                    continue
    
    EC_cal_year = np.array(EC_cal_year).transpose(0,1,3,2)
    #print(EC_cal_year.shape)
    result = np.sum(np.any(~np.isnan(EC_cal_year), axis=1), axis=0)
    
    ##############画图############
    colors = ['lightgrey'] + plt.cm.rainbow(np.linspace(0, 1, 256)).tolist()
    cmap = LinearSegmentedColormap.from_list('custom_rainbow', colors, N=257)

    cmap.set_under('lightgrey')

    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())

    mesh = ax.pcolormesh(lon, lat, result.T, cmap=cmap, vmin=0.001, vmax=np.max(result), shading='auto')

    # 设置经纬度刻度 - 调稀疏一些
    # 经度：从每2.5度改为每5度
    # 纬度：从每2度改为每5度
    ax.set_xticks(np.arange(70, 150, 2.5))
    ax.set_yticks(np.arange(0, 60, 2))

    # 只在左边和下面显示刻度标签
    ax.set_xticklabels([f'{x}°E' for x in np.arange(70, 150, 2.5)], fontsize=10)
    ax.set_yticklabels([f'{y}°N' for y in np.arange(0, 60, 2)], fontsize=10)

    # 添加海岸线和国界 - 取消注释这两行来显示陆海分界
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)  # 添加海岸线
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)    # 添加国界

    # 添加海洋和陆地特征
    ax.add_feature(cfeature.OCEAN, color='lightblue', alpha=0.3)
    ax.add_feature(cfeature.LAND, color='lightgray', alpha=0.3)

    # 添加色棒 - 使用rainbow色棒
    cbar = plt.colorbar(mesh, ax=ax, orientation='horizontal', pad=0.1, shrink=0.8)
    cbar.set_label('Number of Valid Times', fontsize=12)

    # 设置标题和标签
    ax.set_title('Effectivate data distribution', fontsize=14, pad=20)

    # 设置网格
    #ax.gridlines(draw_labels=False, linestyle='--', alpha=0.7)

    # 调整布局
    plt.tight_layout()

    # 显示图形
    plt.show()
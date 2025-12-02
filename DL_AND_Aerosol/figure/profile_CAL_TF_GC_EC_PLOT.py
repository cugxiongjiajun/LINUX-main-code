# ------------------------------------

# @ project     :profile_plot
# @ Author      :JJXiong
# @ EndTime     :2025/11/30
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
    return np.array(EDG[::-1]),np.array(CEN[::-1])[1:24]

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
    path = '/data2/jjxiong/TF_GC_outputdata/resample/exp2/v19/'
    al_box_edg,al = get_v_grid()
    al_box = np.diff(al_box_edg)
    EC_cal_year = []
    EC_gc_year = []
    EC_tf_year = []
    version = 'v19'

    for year in [2017]:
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
    
    EC_cal_year = np.nanmean(np.array(EC_cal_year),axis=0)[5,20,:]
    EC_gc_year = np.nanmean(np.array(EC_gc_year),axis=0)[5,20,:]
    EC_tf_year = np.nanmean(np.array(EC_tf_year),axis=0)[5,20,:]

    plt.figure(figsize=(6,8))
    plt.plot(EC_cal_year, al, 
             color="red", 
             label="CALIOP")
    plt.plot(EC_gc_year, al, 
             color="blue", 
             label="GEOS-Chem")
    plt.plot(EC_tf_year, al, 
             color="green", 
             label="Transformer")

    plt.xlabel("EC [km$^-$$^1$]")
    plt.ylabel("Altitude [km]")
    plt.legend()
    plt.tight_layout()
    plt.show()
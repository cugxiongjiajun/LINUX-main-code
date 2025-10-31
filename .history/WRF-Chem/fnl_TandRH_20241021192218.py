# ------------------------------------

# @ project     :WRF-Chem-EC
# @ Author      :JJXiong
# @ EndTime     :2024/4/3
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
import pandas as pd
import glob
from WRF_Chem import read_WF_data,get_AGL_default,choose_LL_data,resample_WRFChem_1,data_processing,AGL_EC

# ------------------------------------

def read_fnl_data(input_path,year,mon,day):
    d = datetime.strptime(f"{year}{mon:02d}{day:02d}", "%Y%m%d").date()
    filelist = glob.glob(input_path+f"met_em.d02.{d}*.nc")
    T = None
    H = nc.Dataset(input_path + "met_em.d02.2017-07-12_12:00:00.nc").variables['GHT'][:][0]
    H = np.nanmean(H,axis=1)
    H = np.nanmean(H,axis=1)
    for filename in filelist:
        data = nc.Dataset(filename)
        if T is None:
            T = np.array(data.variables["TT"][:])
        else:
            T = np.vstack((T, np.array(data.variables['TT'][:])))
    T = np.nanmean(T,axis=0)

    return T,H/1000

if __name__=="__main__":
    input_path = "/data3/jjxiong/WRF-Chem/WPS/WPS-32/"
    input_path1="/data3/jjxiong/WRF-Chem/WRF-3.9/run-35/"
    year = 2017
    mon = 7


    T  = []
    for day in range(2,31):
        T_day,H = read_fnl_data(input_path,year,mon,2)
        EC_day,AGL,lat,lon=read_WF_data(input_path1,year,mon,day)
        T_day = choose_LL_data(T_day,lat,lon)
        T.append(T_day)
    
    T = np.stack(T)
    T = np.nanmean(T,axis=0)
    print(H.shape,T.shape)
    DATA_T = AGL_EC(H,T)
    x_T,y_T = data_processing(DATA_T)

    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')

    plt.figure(figsize=(4,6))
    plt.plot(x_T,y_T)
    plt.axis([-20,30,0,6])
    plt.xlabel("T(℃))")
    plt.ylabel("Elevation[km]")
    plt.title(f'{c[0]}-{c[1]}-FNL-T')
    filename=f'{c[0]}-{c[1]}-FNL-T.png'
    #plt.savefig(output_path + filename)
    plt.show()
    
    


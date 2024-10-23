# ------------------------------------

# @ project     :T and RH
# @ Author      :JJXiong
# @ EndTime     :2024/10/21
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
import pandas as pd
from WRF_Chem import get_AGL_default,choose_LL_data,resample_WRFChem_1,data_processing,AGL_EC
from scipy.integrate import simps

# ------------------------------------

def read_WF_data(inpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inpath + filename, "r")
    lat = to_np(getvar(data, "lat"))
    lon = to_np(getvar(data, "lon"))
    T = to_np(getvar(data,"tk")) - 273.15
    RH = to_np(getvar(data,"rh"))
    height_agl = to_np(getvar(data, "height_agl"))

    return lat,lon,T,RH,height_agl/1000


if __name__=="__main__":
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-35/"
    year=2017
    mon=7

    T = []
    RH = []
    agl = get_AGL_default()
    for day in range(2,31):
        lat,lon,T_day,RH_day,AGL = read_WF_data(input_path,year,mon,day)
        T_day=choose_LL_data(T_day,lat,lon)
        T.append(T_day)
        RH_day=choose_LL_data(RH_day,lat,lon)
        RH.append(RH_day)
    T = np.stack(T)
    RH = np.stack(RH)
    T = np.nanmean(T,axis=0)
    RH = np.nanmean(RH,axis=0)
    DATA_T = AGL_EC(AGL,T)
    DATA_RH = AGL_EC(AGL,RH)
    RESULT_T = resample_WRFChem_1(DATA_T,agl)
    RESULT_RH = resample_WRFChem_1(DATA_RH,agl)
    x_T,y_T = data_processing(RESULT_T)
    x_RH,y_RH = data_processing(RESULT_RH)

    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')

    #调试以下改变T and RH
    print(np.sum(x_RH[:34])/34)
    print(y_RH)
    print(y_RH[:34])

    plt.figure(figsize=(4,6))
    plt.plot(x_RH,y_RH)
    #plt.axis([-20,30,0,6])
    plt.axis([30,80,0,6])
    plt.xlabel("RH(℃))")
    plt.ylabel("Elevation[km]")
    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-RH')
    filename=f'{c[0]}-{c[1]}-WRF-Chem-RH.png'
    #plt.savefig(output_path + filename)
    #plt.show()

    #df = pd.DataFrame({'RH': x_RH, 'H': y_RH})
    #df.to_csv(f'/home/jjxiong/RH-MEIC2020.csv', index=False)

    y_RH_unique = np.unique(y_RH[:34])
    x_for_y_RH = np.interp(y_RH_unique, y_RH[:34], x_RH[:34])
    area_RH = simps(x_for_y_RH, y_RH_unique)
    print(area_RH)



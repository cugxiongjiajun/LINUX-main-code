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
from WRF-Chem import get_AGL_default

# ------------------------------------

def get_AGL_default():
    AGL_default=[0.014,0.042,0.070,0.099,0.129,0.161,0.196,0.235,\
                 0.277,0.325,0.377,0.436,0.501,0.573,0.654,0.744,\
                 0.843,0.954,1.077,1.213,1.364,1.531,1.716,1.921,\
                 2.147,2.396,2.670,2.972,3.303,3.665,4.062,4.495,\
                 4.966,5.479,6.035,6.632,7.268,7.934,8.619,9.306,\
                 9.974,10.606,11.187,11.716]
    AGL_default=np.array(AGL_default)

    return AGL_default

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

    return lat,lon,T,RH

def choose_LL_data(var,lat,lon,range=(114,119,36,41)):
    lat[(lat < range[2]) & (lat > range[3])] = np.nan
    lon[(lon < range[0]) & (lon > range[1])] = np.nan
    nan_mask = np.isnan(lat) | np.isnan(lon)
    nan_mask_3d = np.repeat(nan_mask[np.newaxis,:,:],var.shape[0],axis=0)
    #print(nan_mask_3d.shape,EC.shape)
    var[nan_mask_3d] = np.nan

    return var


if __name__=="__main__":
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    year=2017
    mon=7
    lat,lon,T,RH = read_WF_data(input_path,year,mon,2)
    print(T.shape,RH.shape)
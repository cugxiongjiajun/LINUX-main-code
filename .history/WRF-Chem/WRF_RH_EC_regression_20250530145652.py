# ------------------------------------

# @ project     :WRF-Chem-RH-EC
# @ Author      :JJXiong
# @ EndTime     :2025/5/29
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
import pandas as pd
from scipy.integrate import simps
from pathlib import Path
from scipy import stats

# ------------------------------------

def read_WF_data(inpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inpath + filename, "r")
    EC550 = to_np(getvar(data,"EXTCOF55",timeidx=ALL_TIMES, method="cat"))
    height_agl = to_np(getvar(data, "height_agl"))
    lat = to_np(getvar(data, "lat"))
    lon = to_np(getvar(data, "lon")) 
    HGT = to_np(getvar(data,"HGT"))
    z = to_np(getvar(data,'z'))
    RH = to_np(getvar(data,"rh",timeidx=ALL_TIMES, method="cat"))#[13:24,:,:,:]

    return EC550,height_agl/1000,lat,lon,RH

def choose_LL_data(EC,lat,lon,range=(114,119,36,41)):
    lat[(lat < range[2]) & (lat > range[3])] = np.nan
    lon[(lon < range[0]) & (lon > range[1])] = np.nan
    nan_mask = np.isnan(lat) | np.isnan(lon)
    nan_mask_3d = np.repeat(nan_mask[np.newaxis,:,:],EC.shape[1],axis=0)
    nan_mask_4d = np.repeat(nan_mask_3d[np.newaxis,:,:,:],EC.shape[0],axis=0)
    #print(nan_mask_4d.shape)
    #print(nan_mask_3d.shape,EC.shape)
    EC[nan_mask_4d] = np.nan

    return EC

def RH_EC_1h()

if __name__=="__main__":
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    #output_path="/data2/jjxiong/figure/WRF-Chem/resample_level/run32_AGL/"
    year=2017
    mon=7

    EC,h,lat,lon,RH = read_WF_data(input_path,year,mon,3)
    EC = choose_LL_data(EC,lat,lon)[:,12:22,:,:]
    RH = choose_LL_data(RH,lat,lon)[:,12:22,:,:]
    h = h[12:22,:,:]

    print(h.shape,EC.shape,RH.shape)
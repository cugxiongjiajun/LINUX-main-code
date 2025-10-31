import netCDF4 as nc
import glob
import numpy as np 
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pyhdf.SD import SD
from wrf import getvar,to_np,ALL_TIMES

def choose_LL_data(EC,lat,lon,range=(114,119,36,41)):
    lat[(lat < range[2]) & (lat > range[3])] = np.nan
    lon[(lon < range[0]) & (lon > range[1])] = np.nan
    nan_mask = np.isnan(lat) | np.isnan(lon)
    nan_mask_3d = np.repeat(nan_mask[np.newaxis,:,:],EC.shape[0],axis=0)
    #print(nan_mask_3d.shape,EC.shape)
    EC[nan_mask_3d] = np.nan

    return EC

data=nc.Dataset("/data3/jjxiong/WRF-Chem/data/fnl_2012_nc/fnl_20120706_00_00.nc")

pwat = data.variables["pwat"][:][0,:,:,:]
lat = data.variables["lat"][:]
lon = data.variables["lon"][:]
pwat_new = choose_LL_data(pwat,lat,lon)
print(pwat_new.shape)

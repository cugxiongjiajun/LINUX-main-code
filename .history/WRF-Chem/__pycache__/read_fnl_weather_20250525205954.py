import netCDF4 as nc
import glob
import numpy as np 
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pyhdf.SD import SD
from wrf import getvar,to_np,ALL_TIMES


data=nc.Dataset("/data3/jjxiong/WRF-Chem/data/fnl_2012_nc/fnl_20120706_00_00.nc")

pwat = data.variables["pwat"][:][0,0,:,:]
lat = data.variables["lat"][:]
lon = data.variables["lon"][:]

lat_mask = (lat >= 36) & (lat <= 41)
lon_mask = (lon >= 114) & (lon <= 119)

lat_indices = np.where(lat_mask)[0]
lon_indices = np.where(lon_mask)[0]

pwat_subset = pwat[np.ix_(lat_indices, lon_indices)]

lat_subset = lat[lat_indices]
lon_subset = lon[lon_indices]

print(np.nanmean(pwat_subset))

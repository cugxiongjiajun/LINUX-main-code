import netCDF4 as nc
import glob
import numpy as np 
import matplotlib.pyplot as plt


data=nc.Dataset("/data3/jjxiong/ERA5/BLH/e5.oper.an.sfc.128_159_blh.ll025sc.2020070100_2020073123.nc")
BLH = data.variables["BLH"][:][:,:,:]
BLH = np.nanmean(BLH,axis=0)
lat = data.variables["latitude"][:]
lon = data.variables["longitude"][:]
time = data.variables["time"][:]
lat_mask = (lat >= 36) & (lat <= 41)
lon_mask = (lon >= 114) & (lon <= 119)
lat_indices = np.where(lat_mask)[0]
lon_indices = np.where(lon_mask)[0]
BLH_subset = BLH[np.ix_(lat_indices, lon_indices)]
lat_subset = lat[lat_indices]
lon_subset = lon[lon_indices]
print(time.shape)
print(np.nanmean(BLH))
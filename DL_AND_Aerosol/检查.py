import netCDF4 as nc
import numpy as np
import glob

input_path = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC_elevation_NA/'
pred_train = nc.Dataset(input_path + 'TF-GC-inputdata-EC-20181228-ec_gc_nan.nc', 'r')
data = pred_train['EC_cal'][:]
print(data.shape)
print(np.nanmax(data))
print(np.nanmin(data))

import netCDF4 as nc
import numpy as np
import glob

input_path = '/data2/jjxiong/TF_GC_outputdata/exp2/'
pred_train = nc.Dataset(input_path + 'predictions_train_exp2_v19.nc', 'r')
data = pred_train['prediction'][:]
print(data.shape)
print(np.max(data))
print(np.min(data))

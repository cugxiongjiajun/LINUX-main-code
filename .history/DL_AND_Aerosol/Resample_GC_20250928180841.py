# ------------------------------------

# @ project     :Resample_GEOS-Chem
# @ Author      :JJXiong
# @ EndTime     :2025/9/28
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import glob
from scipy.spatial import cKDTree
import itertools
import Resample_MERRA2

# ------------------------------------

def read_GC_data(input_path,year,mon,day):
    f = nc.Dataset(input_path + f'resample_v_model_{year}_{mon}_{day}.nc', 'r')
    ec = f['EC_model'][:]

    return ec

if __name__=="__main__":
    input_path = '/data2/jjxiong/GC/resample-v/'
    CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
    year = 2019
    mon = 1
    day = 1
    t = 'D'
    ec = read_GC_data(input_path,year,mon,day)

    ec = expanded = np.full(target_shape, np.nan)

    CALIOP_Hour, data_hour_mask, unique_hour_num = Resample_MERRA2.get_CALIOP_Hour(CALIOP_PATH,year,mon,day,t)
    time_minutes =  np.arange(0, 24 * 60, 60)

    ec_resample = Resample_MERRA2.time_resampling(ec,time_minutes,CALIOP_Hour, data_hour_mask, unique_hour_num)
    
    print(ec.shape)
    print(ec_resample.shape)


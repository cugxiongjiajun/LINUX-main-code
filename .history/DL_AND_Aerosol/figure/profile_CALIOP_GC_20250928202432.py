# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/9/28
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# ------------------------------------

def read_GC_data(input_path,year,mon,day,t):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(input_path + f'resample-GC-{c[0]}{c[1]}{c[2]}-{t}.nc', 'r')
    ec = f['EC_model'][:]

    return ec

def read_CALIOP_data(CALIOP_PATH,year,mon,day,t):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}-{t}.nc', 'r')
    ec_cal = f['EC'][:]
    lon = f['lon'][:]
    lat = f['lat'][:]

    return lon,lat,ec_cal

if __name__=="__main__":
    
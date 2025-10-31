# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/10/11
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import Resample_GC
import Resample_MERRA2_v2

# ------------------------------------



if __name__=="__main__":
    input_path = '/data2/jjxiong/GC/jjxiong-resample-v/'
    CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
    year = 2019
    mon = 1
    day = 1

    ec_gc = Resample_GC.read_GC_data(input_path,year,mon,day)
    lon, lat, ec_cal, al = Resample_MERRA2_v2.read_CALIOP_data(CALIOP_PATH,year,mon,day)

    print(ec_gc.shape)
    print(lon.shape, lat.shape, ec_cal.shape, al.shape)


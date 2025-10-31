# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/9/24
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

# ------------------------------------

def read_MERRA2(PATH,year,mon,day):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    filelist = nc.Dataset('/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/2019/01/MERRA2.20190131.I3.2x25.nc4')



if __name__=="__main__":
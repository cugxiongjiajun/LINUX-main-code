# ------------------------------------

# @ project     :Resample_GEOS-Chem
# @ Author      :JJXiong
# @ EndTime     :2025/9/29
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import Resample_GC

# ------------------------------------

input_path = '/data2/jjxiong/GC/xiaodong-2019/'
CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
year = 2019
t = 'N'

#lon,lat,ec_cal = Resample_GC.read_CALIOP_data(CALIOP_PATH,year,1,1,t)

start_date = datetime(year, 1, 1)
end_date = datetime(year, 12, 31)
delta = timedelta(days=1)
all_daily_cal = []
date = start_date






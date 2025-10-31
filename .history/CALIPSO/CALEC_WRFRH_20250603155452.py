# ------------------------------------

# @ project  :CALEC_WRFRH
# @ Author   :JJXiong
# @ Time     :2025/6/3
# @ Email    :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import glob
import numpy as np 
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pyhdf.SD import SD
from scipy.integrate import simpson
import CAL_L2_AP as CAL

# ------------------------------------
year = 2017
mon = 7
lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP = CAL.read_calipso_l2_day(year,mon,3)
print(EC.shape)

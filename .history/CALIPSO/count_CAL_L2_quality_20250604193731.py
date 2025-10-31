# ------------------------------------

# @ project  :calipso_L2_AP_4.51_season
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
tol_profiles_D =0
valid_profiles_D = 0
for day in range(1,32):
    lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=CAL.read_calipso_l2_day(year,mon,day,'D')
    for x in range(len(lon)):
        if not (114 <= lon[x] <= 119) or not (36 <= lat[x] <= 41):
            continue
        tol_profiles_D += 1
        if IGBP[x] == 17:
            continue
        for y in range(190,EC.shape[1]):
            if CF[x,y]>28:
                continue
            if ECU[x,y]==99.9:
                continue
        valid_profiles_D += 1
    print(f'{year}-{mon}-{day}')

print(tol_profiles_D)
print(valid_profiles_D)

tol_profiles_D =0
valid_profiles_D = 0
tol_profiles_N =0
valid_profiles_N = 0
for year in range(2007,2023):
    if mon in [1,3,5,7,8,10,12]:
        daynum=31
    elif mon in [4,6,9,11]:
        daynum=30
    else:
        if (year%4==0 & year%100!=0) | (year % 400==0):
            daynum=29
        else:
            daynum=28
    for day in range(1,daynum+1):
        lon_D,lat_D,time,EC_D,ECU_D,EQF,AVD,CAD,CF_D,surface_altitude,T,IGBP_D=CAL.read_calipso_l2_day(year,mon,day,'D')
        lon_N,lat_N,time,EC_N,ECU_N,EQF,AVD,CAD,CF_N,surface_altitude,T,IGBP_N=CAL.read_calipso_l2_day(year,mon,day,'N')
        for x in range(len(lon_D)):
           if not (114 <= lon_D[x] <= 119) or not (36 <= lat_D[x] <= 41):
               continue
           tol_profiles_D += 1
           if IGBP_D[x] == 17:
               continue
           for y in range(190,EC_D.shape[1]):
               if CF_D[x,y]>28:
                   continue
               if ECU_D[x,y]==99.9:
                   continue
           valid_profiles_D += 1
        
        for x in range(len(lon_N)):
            if not (114 <= lon_N[x] <= 119) or not (36 <= lat_N[x] <= 41):
                continue
            tol_profiles_N += 1
            if IGBP_N[x] == 17:
                continue
            for y in range(190,EC_N.shape[1]):
                if CF_N[x,y]>28:
                    continue
                if ECU_N[x,y]==99.9:
                    continue
            valid_profiles_N += 1
    
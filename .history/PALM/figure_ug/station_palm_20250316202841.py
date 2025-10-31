# ------------------------------------

# @ project     :PALM-station-matching
# @ Author      :JJXiong
# @ EndTime     :2025/3/16
# @ Email       :2361657963@qq.com

# ------------------------------------

import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.cm import ScalarMappable

# ------------------------------------

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version/JOBS/chem_wuhan1_4/OUTPUT/chem_wuhan1_4_3d.000.nc')
x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version/JOBS/chem_wuhan1_5/INPUT/chem_wuhan1_5_static')
T_HGT = f_s.variables["zt"][:]
# 修改HGT_ground的计算方式
HGT_ground = (T_HGT // 10) * 10 + 5
mask = (T_HGT % 10 >= 5)
HGT_ground[mask] += 10

HGT_id = np.searchsorted(zu_3d, HGT_ground)

i, j = np.meshgrid(np.arange(500), np.arange(500))

T_TMP = f.variables["ta"][:][:]
kc_NO2_ppm = f.variables["kc_NO2"][:]
kc_O3_ppm = f.variables["kc_O3"][:]
kc_NO_ppm = f.variables["kc_NO"][:]
kc_PM10 = f.variables["kc_PM10"][:] * 1e9

kc_O3 = kc_O3_ppm[:,HGT_id, i, j]
kc_NO2 = kc_NO2_ppm[:,HGT_id, i, j]
kc_NO = kc_NO_ppm[:,HGT_id, i, j]
T = T_TMP[:,HGT_id, i, j]

O3 = (48/22.4)*(273.15/(273.15+T))*kc_O3*1000
NO2 = (46/22.4)*(273.15/(273.15+T))*kc_NO2*1000
NO = (30/22.4)*(273.15/(273.15+T))*kc_NO*1000
PM10 = kc_PM10[:,HGT_id, i, j]

print(O3.shape)

#staion1=洪山地大
station1_x = 278
station1_y = 378

#staion2=洪山区关山街
station2_x = 289
station2_y = 383

#staion3=民族大道
station3_x = 206
station3_y = 51

station_palm_O3 = O3[:,station1_y,station1_x]
station_palm_NO2 = NO2[:,station1_y,station1_x]
station_palm_NO = NO[:,station1_y,station1_x]
station_palm_PM10 = PM10[:,station1_y,station1_x]
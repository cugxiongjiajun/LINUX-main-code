# ------------------------------------

# @ project     :PALM-station-scatter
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

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test/OUTPUT/chem_wuhan2_test_3d.000.nc')
x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test/INPUT/chem_wuhan2_test_static')
T_HGT = f_s.variables["zt"][:]
# 修改HGT_ground的计算方式

HGT_id = np.searchsorted(zu_3d, T_HGT)

j, i = np.meshgrid(np.arange(500), np.arange(500))
T_TMP = f.variables["ta"][:][:]
kc_NO2_ppm = f.variables["kc_NO2"][:]
kc_NO2 = kc_NO2_ppm[:,HGT_id, i, j]
T = T_TMP[:,HGT_id, i, j]
NO2 = (46/22.4)*(273.15/(273.15+T))*kc_NO2*1000
palm_NO2 = []
m_list = [466,67,295,324,405,436,386,360,193,281,499,466,112,333,247,240,146,152,348,269,92,14,58,143]
n_list = [264,320,46,210,412,392,330,246,348,290,395,264,171,33,53,83,433,210,111,111,288,59,15,60]
for m,n in zip(m_list,n_list):
    for t in [2,1]:
        palm_no2_tmp = []
        palm_no2_tmp = NO2[t,m,n]
        palm_NO2.append(palm_no2_tmp)
print(palm_NO2)

station_NO2 = [55,58,65,63,61,57,63,64,74,80,61,65,65,69,68,74,65,65,74,72,61,65,55,58,63,61,64,61,65,63,56,56,78,78,75,72,62,57,67,60,65,63,32,34,47,50,60,63]








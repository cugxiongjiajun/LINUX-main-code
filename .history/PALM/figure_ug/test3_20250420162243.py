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

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test2/OUTPUT/chem_wuhan2_test2_3d.000.nc')
x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test2/INPUT/chem_wuhan2_test2_static')
T_HGT = f_s.variables["zt"][:]
# 修改HGT_ground的计算方式

HGT_id = np.searchsorted(zu_3d, T_HGT)

j, i = np.meshgrid(np.arange(500), np.arange(500))
T_TMP = f.variables["ta"][:][:]
kc_NO2_ppm = f.variables["kc_NO2"][:]
kc_O3_ppm = f.variables["kc_O3"][:]
kc_NO_ppm = f.variables["kc_NO"][:]


kc_O3 = kc_O3_ppm[:,HGT_id, i, j]
kc_NO2 = kc_NO2_ppm[:,HGT_id, i, j]
kc_NO = kc_NO_ppm[:,HGT_id, i, j]
T = T_TMP[:,HGT_id, i, j]

O3 = (48/22.4)*(273.15/(273.15+T))*kc_O3*1000
NO2 = (46/22.4)*(273.15/(273.15+T))*kc_NO2*1000
NO = (30/22.4)*(273.15/(273.15+T))*kc_NO*1000






palm_O3 = O3[:,466,250]
palm_NO2 = NO2[:,466,250]
palm_NO = NO[:,466,250]





time = [0, 1, 2, 3, 4, 5, 6, 7, 8]
labels = [f"{(9 + t) % 24:02d}:00" for t in time]

plt.plot(time, palm_O3, label='PALM', marker='o')
#plt.plot(time, station1_O3, label='HongShanDiDa', marker='o')

plt.title(r'O$_3$')#$_2$
#plt.xlabel('Time')
plt.ylabel(r'$\mu$g/m$^3$')

plt.xticks(time, labels, rotation=45)
plt.legend()
plt.tight_layout()

plt.show()
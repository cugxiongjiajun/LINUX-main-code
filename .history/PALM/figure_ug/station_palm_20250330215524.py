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

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new3/JOBS/chem_wuhan1_4_ear/OUTPUT/chem_wuhan1_4_ear_3d.000.nc')
x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new3/JOBS/chem_wuhan1_4_ear/INPUT/chem_wuhan1_4_ear_static')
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



#staion1=洪山地大
station1_x = 278
station1_y = 378

#staion2=洪山区关山街
station2_x = 289
station2_y = 383

#staion3=民族大道
station3_x = 220#206
station3_y = 51#51

palm_O3 = O3[:,station3_y,station3_x]
palm_NO2 = NO2[:,station3_y,station3_x]
palm_NO = NO[:,station3_y,station3_x]
palm_PM10 = PM10[:,station3_y,station3_x]

print(palm_O3)

station1_O3 = [15,13,13,16,41,34,34,25,28,36,30,22,18,11,17,15,8,7,3,2,2,2,2,2,7]
station1_NO2 = [46,49,51,50,42,53,55,68,67,57,60,65,70,72,62,62,69,70,74,79,80,80,75,74,71]
station1_NO = [9,11,19,18,9,11,10,13,8,3,3,3,4,4,3,3,4,4,8,17,27,69,63,55,50]
station1_PM10 = [48,49,49,50,50,50,65,70,85,80,87,92,101,119,133,144,147,137,134,125,126,125,132,135,138]

station2_O3 = [15,13,13,16,41,34,34,25,28,36,30,22,18,11,17,15,8,7,3,2,2,2,2,2,7]
station2_NO2 = [46,49,51,50,42,53,55,68,67,57,60,65,70,72,62,62,69,70,74,79,80,80,75,74,71]
station2_NO = [9,11,19,18,9,11,10,13,8,3,3,3,4,4,3,3,4,4,8,17,27,69,63,55,50]
station2_PM10 = [48,49,49,50,50,50,65,70,85,80,87,92,101,119,133,144,147,137,134,125,126,125,132,135,138]

station3_O3 = [7,23,28,27,33,36,38,33,20,34,48,42,40,37,27,18,16,8,6,6,6,6,6,6,8]
station3_NO2 = [72,62,61,64,61,65,70,77,93,76,65,70,70,70,83,94,93,101,103,102,99,94,90,87,82]
station3_NO = [31,11,11,14,12,15,12,11,11,3,2,2,2,2,2,4,3,28,47,60,87,86,83,71,87]
station3_PM10 = [64,64,66,68,66,70,81,96,99,97,100,107,119,141,157,158,154,155,162,168,170,177,184,189,199]

time = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
labels = [f"{(9 + t) % 24:02d}:00" for t in time]

plt.plot(time, palm_O3, label='PALM', marker='o')
plt.plot(time, station1s_O3, label='HongShanDiDa', marker='o')

plt.title(r'O$_3$')#$_2$
#plt.xlabel('Time')
plt.ylabel(r'$\mu$g/m$^3$')

plt.xticks(time, labels, rotation=45)
plt.legend()
plt.tight_layout()

plt.show()
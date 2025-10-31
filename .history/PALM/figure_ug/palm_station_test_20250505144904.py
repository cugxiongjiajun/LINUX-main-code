import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.cm import ScalarMappable
import pandas as pd
import matplotlib.dates as mdates

#def get_3x3_average_3d(data, i, j):
#    # 计算合法空间范围
#    row_start = max(0, i-1)
#    row_end = min(data.shape[1], i+2)  # 注意 data.shape[1] 是空间行数
#    col_start = max(0, j-1)
#    col_end = min(data.shape[2], j+2)  # data.shape[2] 是空间列数
#    
#    # 提取区域并计算均值
#    regions = data[:, row_start:row_end, col_start:col_end]
#    return np.mean(regions, axis=(1, 2))

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test4/OUTPUT/chem_wuhan2_test4_3d.000.nc')
x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]
kc_NO2_ppm = f.variables["kc_NO2"][:][:,:,:,:]

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_2/INPUT/chem_wuhan2_2_static')
T_HGT = f_s.variables["zt"][:]
HGT_id = np.searchsorted(zu_3d, T_HGT)
j, i = np.meshgrid(np.arange(500), np.arange(500))
kc_NO2 = kc_NO2_ppm[:,HGT_id, i, j]
NO2 = kc_NO2[:,333,33]
print(NO2.shape)
#NO2 = get_3x3_average_3d(kc_NO2,360,246)
time = array = np.arange(1, 74, 1)

plt.figure(figsize=(10, 6))
plt.plot(time, NO2, label='PALM', marker='*')
plt.title(r'NO$_2$ Concentration')
plt.ylabel(r'Concentration ($\mu$g/m$^3$)')
plt.legend()
#ax = plt.gca()
#ax.xaxis.set_major_locator(mdates.DayLocator())        # 主刻度在每天00:00
#ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))  # 显示月-日
#ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=range(0,24,6)))  # 次
#plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
#ax.grid(which='major', linestyle='--', alpha=0.7)
#ax.grid(which='minor', linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()

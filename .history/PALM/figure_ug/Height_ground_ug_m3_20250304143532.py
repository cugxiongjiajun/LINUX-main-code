# ------------------------------------

# @ project     :PALM-chem-species
# @ Author      :JJXiong
# @ EndTime     :2025/3/4
# @ Email       :2361657963@qq.com

# ------------------------------------
import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.cm import ScalarMappable

# ------------------------------------

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version/JOBS/chem_wuhan1_5/OUTPUT/chem_wuhan1_5_3d.000.nc')

x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]


f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version/JOBS/chem_wuhan1_5/INPUT/chem_wuhan1_5_static')
T_HGT = f_s.variables["zt"][:]
HGT_ground = ((T_HGT // 10) + (T_HGT % 10 > 5)) * 10 + 5
HGT_id = np.searchsorted(zu_3d,HGT_ground)

for hour in range(0,25):
    kc_PM25 = f.variables["kc_PM25"][:][hour,5,:,:] * 1000000000
    i,j = np.meshgrid(np.arange(500), np.arange(500))
    PM25 = kc_PM25[HGT_id,i,j]
    print(PM25.shape)
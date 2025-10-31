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
print(zu_3d)

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version/JOBS/chem_wuhan1_5/INPUT/chem_wuhan1_5_static')

T_HGT = f_s.variables["zt"][:]
print(T_HGT)
HGT_ground = ((T_HGT // 10) + (T_HGT % 10 > 5)) * 10 + 5

print(HGT_ground)

HGT_id = np.searchsorted(zu_3d,HGT_ground)
print(HGT_id)
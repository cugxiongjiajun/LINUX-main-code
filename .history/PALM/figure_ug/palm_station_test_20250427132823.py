import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.cm import ScalarMappable
import pandas as pd
import matplotlib.dates as mdates

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_2/OUTPUT/chem_wuhan2_2_3d.000.nc')
x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]
kc_NO2_ppm = f.variables["kc_NO2"][:][:,:,:,:]

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_2/INPUT/chem_wuhan2_2_static')

import netCDF4 as nc
import numpy as np

f = nc.Dataset('E:\XJJ\GEOS-CHEM-JXD\PBLON_control_resample/resample-EC-20190102.nc')


x = f.variables["EC"][:]
x = np.array(x)

print(x.shape)
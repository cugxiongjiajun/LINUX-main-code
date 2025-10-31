import netCDF4 as nc
import numpy as np

f = nc.Dataset('/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/2019/01/resample-EC-20190102.nc')


x = f.variables["EC"][:]
x = np.array(x)

print(x.shape)
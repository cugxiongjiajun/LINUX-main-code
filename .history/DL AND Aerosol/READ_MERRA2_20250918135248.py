import netCDF4 as nc
import numpy as np

f = nc.Dataset('/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/2019/01/MERRA2.20190131.I3.2x25.nc4')


x = f.variables["EC"][:]
x = np.array(x)

print(x.shape)
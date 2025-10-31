import netCDF4 as nc
import numpy as np

f = nc.Dataset('E:\XJJ\GEOS-CHEM-JXD\PBLON_control_resample/resample-EC-20190102.nc')


x = f.variables["EC"][:]
x = np.array(x)

print(x.shape)


# 假设 array 是您的数组
non_nan_count = np.sum(~np.isnan(x))

print(f"数组中非 NaN 值的个数: {non_nan_count}")
print(f"数组总元素数: {x.size}")
print(f"NaN 值的个数: {np.sum(np.isnan(x))}")
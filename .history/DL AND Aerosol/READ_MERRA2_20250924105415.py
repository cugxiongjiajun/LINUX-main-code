import netCDF4 as nc
import numpy as np

#f = nc.Dataset('/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/2019/01/MERRA2.20190101.A3dyn.2x25.nc4')


#x = f.variables["T"][:]
#x = np.array(x)

#print(x.shape)

with nc.Dataset("/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/2019/01/MERRA2.20190101.A3mstC.2x25.nc4", 'r') as dataset:
    # 查看所有变量名
    print("变量列表:", list(dataset.variables.keys()))
    
    # 查看变量基本信息
    print("\n变量基本信息:")
    for var_name in dataset.variables:
        var = dataset.variables[var_name]
        print(f"{var_name}: {var.shape} {var.dtype}")
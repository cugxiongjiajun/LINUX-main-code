# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/9/24
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import glob

# ------------------------------------

def read_MERRA2_morelayer(PATH,year,mon,day,kind):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    
    f = nc.Dataset(PATH +f"{{c[0]}}/" + "{c[1]}/" + f'MERRA2.{c[0]}{c[1]}{c[2]}.{kind}.2x25.nc4', 'r')

    return f



if __name__=="__main__":
    path = "/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/"
    morelayer_kind = ["A3cld","A3dyn","A3mstC","A3mstE","I3"]

    x = read_MERRA2_morelayer(path,2019,1,1,morelayer_kind[0]) 

    with x as dataset:
        # 查看所有变量名
        print("变量列表:", list(dataset.variables.keys()))
        
        # 查看变量基本信息
        print("\n变量基本信息:")
        for var_name in dataset.variables:
            var = dataset.variables[var_name]
            print(f"{var_name}: {var.shape} {var.dtype}")
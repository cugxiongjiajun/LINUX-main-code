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

def get_MERRA2_var(PATH,year,mon,day,kind):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    
    f = nc.Dataset(PATH +f"{c[0]}/" + f"{c[1]}/" + f'MERRA2.{c[0]}{c[1]}{c[2]}.{kind}.2x25.nc4', 'r')

    if kind == "A3cld":
        var_name




if __name__=="__main__":
    path = "/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/"
    singlelayer_kind = "A1"
    morelayer_kind = ["A3cld","A3dyn","A3mstC","A3mstE","I3"]

    


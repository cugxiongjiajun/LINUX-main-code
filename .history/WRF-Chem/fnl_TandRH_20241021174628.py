# ------------------------------------

# @ project     :WRF-Chem-EC
# @ Author      :JJXiong
# @ EndTime     :2024/4/3
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
import pandas as pd
from WRF_Chem import get_AGL_default,choose_LL_data,resample_WRFChem_1,data_processing,AGL_EC

# ------------------------------------

def read_fnl_data(input_path,year,mon,day):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    filename = f"met_em.d02.{c[0]}-{c[1]}-{c[2]}*.nc"
    data = nc.Dataset(input_path + filename)
    T = np.array(data.variables["TT"][:])

    return T

if __name__=="__main__":
    input_path = "/data3/jjxiong/WRF-Chem/WPS/WPS-32/"
    year = 2017
    mon = 7

    T = read_fnl_data(input_path,year,mon,2)
    print(T.shape)


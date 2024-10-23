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
import glob
from WRF_Chem import get_AGL_default,choose_LL_data,resample_WRFChem_1,data_processing,AGL_EC

# ------------------------------------

def read_fnl_data(input_path,year,mon,day):
    d = datetime.strptime(f"{year}{mon:02d}{day:02d}", "%Y%m%d").date()
    filelist = glob.glob(input_path+f"met_em.d02.{d}*.nc")
    T = None
    H = None
    for filename in filelist:
        data = nc.Dataset(filename)
        if T is None:
            T = np.array(data.variables["TT"][:])
        else:
            T = np.vstack((T, np.array(data.variables['TT'][:])))
        if H is None:
            H = np.array(data.variables["GHT"][:][0])
        else:
            H = np.vstack((H, np.array(data.variables['GHT'][:][0])))
    return T,H

if __name__=="__main__":
    input_path = "/data3/jjxiong/WRF-Chem/WPS/WPS-32/"
    year = 2017
    mon = 7

    T ,H = read_fnl_data(input_path,year,mon,2)
    print(T.shape,H.shape)


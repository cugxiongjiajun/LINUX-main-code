import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES

def read_LU_INDEX(inputpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inputpath + filename, "r")
    LU_INDEX = to_np(getvar(data,"LU_INDEX",timeidx=ALL_TIMES, method="cat"))

    LU_INDEX = np.array(np.nanmean(LU_INDEX,axis=0))
    

    return LU_INDEX

if __name__=="__main__":
    input_path = '/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/'
    year = 2017
    mon = 7
    LU_INDEX = read_LU_INDEX(input_path,year,mon,3)
    print(LU_INDEX.shape)
    print(np.unique(LU_INDEX).astype(int))
import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import Resample_MERRA2

def read_GC_data(input_path,year,mon,day):
    f = nc.Dataset(input_path + f'resample_v_model_{year}_{mon}_{day}.nc', 'r')
    ec = f['EC_model'][:]

    return ec

if __name__=="__main__":
    input_path = '/data2/jjxiong/GC/jjxiong-resample-v/'
    
    lat,lon,ec_gc = read_GC_data(input_path,year,mon,day)





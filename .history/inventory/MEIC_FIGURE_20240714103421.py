# ------------------------------------

# @ project     :MEIC_FIGURE
# @ Author      :JJXiong
# @ StateTime   :2024/7/14
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import os
import shutil
import Nio
from datetime import datetime

# ------------------------------------

def read_MEIC_data(inputpath,year,mon):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    filename = f'MEIC-{year}-{mon}-05.nc'
    data = nc.Dataset(inputpath + filename)
    lon = data['lon'][:]
    lat = data['lat'][:]
    time = data['time'][:]
    bc = data['BC'][:]
    co = data['CO'][:]
    co2 = data['CO2'][:]
    nh3 = data['NH3'][:]
    nox = data['nox'][:]
    oc = data['OC'][:]
    pm25 = data['PM2.5'][:]
    pm10 = data['PM10'][:]
    pmcoarse = data['PMcoarse'][:]
    so2 = data['SO2'][:]

    return lon,lat,bc,co,co2,nh3,nox,oc,pm25,pm10,pmcoarse,so2

def 


if __name__=="__main__":
    inputpath_MEIC = '/data2/jjxiong/MEIC_revise/'
    year = 2017
    mon = 7
    lon,lat,bc = read_MEIC_data(inputpath_MEIC,year,mon)
    print(lon.shape,lat.shape,bc.shape)
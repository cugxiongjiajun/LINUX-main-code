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
    nox = data['NOx'][:]
    oc = data['OC'][:]
    pm25 = data['PM2.5'][:]
    pm10 = data['PM10'][:]
    pmcoarse = data['PMcoarse'][:]
    so2 = data['SO2'][:]

    return lon,lat,bc,co,co2,nh3,nox,oc,pm25,pm10,pmcoarse,so2

def choose_LL_data(lon,lat,species):
    range_LL = (114,119,36,41)
    lon_indices = np.where((lon >= range_LL[0]) & (lon <= range_LL[1]))[0]
    lat_indices = np.where((lat >= range_LL[2]) & (lat <= range_LL[3]))[0]
    species_ll = species[lat_indices[:,np.newaxis], lon_indices]

    return species_ll


if __name__=="__main__":
    inputpath_MEIC = '/data2/jjxiong/MEIC_revise/'
    year = 2017
    mon = 7
    lon,lat,bc,co,co2,nh3,nox,oc,pm25,pm10,pmcoarse,so2 = read_MEIC_data(inputpath_MEIC,year,mon)
    print(lon.shape,lat.shape,bc.shape)

    bc = choose_LL_data(lon,lat,bc)
    print(bc.shape)

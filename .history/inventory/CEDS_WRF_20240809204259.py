# ------------------------------------

# @ project     :CEDS_revise
# @ Author      :JJXiong
# @ StateTime   :2024/5/14
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import os
import shutil
import Nio
from datetime import datetime

# ------------------------------------

def read_CEDS_ll(filepath,speciesname,year):
    filename = f'{speciesname}-em-anthro_CMIP_CEDS_{year}'
    lon = nc.Dataset(filepath+filename).variables['lon'][:]
    lat = nc.Dataset(filepath+filename).variables['lat'][:]
    
    return lon,lat 

def read_CEDS_data(filepath,speciesname,year,mon):
    filename = f'{speciesname}-em-anthro_CMIP_CEDS_{year}.nc'
    mon1 = mon-1
    agr = nc.Dataset(filepath+filename).variables[f'{speciesname}_agr'][:][mon1,:,:]
    ene = nc.Dataset(filepath+filename).variables[f'{speciesname}_ene'][:][mon1,:,:]
    ind = nc.Dataset(filepath+filename).variables[f'{speciesname}_ind'][:][mon1,:,:]
    rco = nc.Dataset(filepath+filename).variables[f'{speciesname}_rco'][:][mon1,:,:]
    shp = nc.Dataset(filepath+filename).variables[f'{speciesname}_shp'][:][mon1,:,:]
    slv = nc.Dataset(filepath+filename).variables[f'{speciesname}_slv'][:][mon1,:,:]
    tra = nc.Dataset(filepath+filename).variables[f'{speciesname}_tra'][:][mon1,:,:]
    wst = nc.Dataset(filepath+filename).variables[f'{speciesname}_wst'][:][mon1,:,:]

    total = agr + ene + ind + rco +shp +slv + tra + wst

    if mon in [1,3,5,7,8,10,12]:
        total_new = (total * ((3600 * 24 * 31) * (55000*55000))) / (1000)
    elif mon in [4,6,9,11]:
        total_new = (total * ((3600 * 24 * 30) * (55000*55000))) / (1000)
    elif mon == 2:
        if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0):
            day_2 = 29
        else:
            day_2 = 28
        total_new = (total * ((3600 * 24 * day_2) * (55000*55000))) / (1000)

    return total_new
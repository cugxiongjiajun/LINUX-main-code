# ------------------------------------

# @ project     :MEIC_FIGURE
# @ Author      :JJXiong
# @ StateTime   :2024/7/14
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, BoundaryNorm
import cnmaps
from cartopy.feature import LAND, OCEAN, BORDERS,COASTLINE
import cartopy.crs as ccrs
from cartopy.mpl.gridliner import LongitudeFormatter, LatitudeFormatter

# ------------------------------------

def read_MEIC_data(inputpath,year,mon):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    filename = f'MEIC-{c[0]}-{c[1]}.nc'
    data = nc.Dataset(inputpath + filename)
    lon = data['lon'][:]
    lat = data['lat'][:]
    time = data['time'][:]
    bc = data['BC'][:][0]
    co = data['CO'][:][0]
    co2 = data['CO2'][:][0]
    nh3 = data['NH3'][:][0]
    nox = data['NOx'][:][0]
    oc = data['OC'][:][0]
    pm25 = data['PM25'][:][0]
    pm10 = data['PM10'][:][0]
    voc = data['VOC'][:][0]
    so2 = data['SO2'][:][0]

    return lon,lat,bc,co,co2,nh3,nox,oc,pm25,pm10,voc,so2

def read_CEDS_data(inputpath,year,mon):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    filename = f'CEDS-{year}-{mon}.nc'
    data = nc.Dataset(inputpath + filename)
    lon = data['lon'][:]
    lat = data['lat'][:]
    time = data['time'][:]
    bc = data['BC'][:]
    co = data['CO'][:]
    co2 = data['CO2'][:]
    nh3 = data['NH3'][:]
    no = data['NO'][:]
    oc = data['OC'][:]
    so2 = data['SO2'][:]

    return lon,lat,bc,co,co2,nh3,no,oc,so2

def choose_LL_data(lon,lat,species):
    range_LL = (114,119,36,41)
    lon_indices = np.where((lon >= range_LL[0]) & (lon < range_LL[1]))[0]
    lat_indices = np.where((lat >= range_LL[2]) & (lat < range_LL[3]))[0]
    species_ll = species[lat_indices[:,np.newaxis], lon_indices]

    return species_ll


if __name__=="__main__":
    year = 2013
    mon = 1
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    inputpath_MEIC = f'/data/jjxiong/MEIC/{c[0]}{c[1]}/'
    lonM,latM,bcM,coM,co2M,nh3M,noxM,ocM,pm25M,pm10M,vocM,so2M = read_MEIC_data(inputpath_MEIC,year,mon)

    bc_MEIC = choose_LL_data(lonM,latM,bcM)
    co_MEIC = choose_LL_data(lonM,latM,coM)
    co2_MEIC = choose_LL_data(lonM,latM,co2M)
    nh3_MEIC = choose_LL_data(lonM,latM,nh3M)
    oc_MEIC = choose_LL_data(lonM,latM,ocM)
    so2_MEIC = choose_LL_data(lonM,latM,so2M)
    nox_MEIC = choose_LL_data(lonM,latM,noxM)
    pm25_MEIC = choose_LL_data(lonM,latM,pm25M)
    pm10_MEIC = choose_LL_data(lonM,latM,pm10M)
    voc_MEIC = choose_LL_data(lonM,latM,vocM)
    print(bc_MEIC.shape)
    print(np.max(bc_MEIC),np.min(bc_MEIC))

 

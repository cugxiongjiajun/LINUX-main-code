import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, BoundaryNorm

def read_MEIC_data(inputpath,year,mon):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    filename = f'MEIC-{c[0]}-{c[1]}.nc'
    data = nc.Dataset(inputpath + filename)
    lon = data['lon'][:][0]
    lat = data['lat'][:][0]
    time = data['time'][:]
    bc = data['BC'][:]
    co = data['CO'][:]
    co2 = data['CO2'][:]
    nh3 = data['NH3'][:]
    nox = data['NOx'][:]
    oc = data['OC'][:]
    pm25 = data['PM2.5'][:]
    pm10 = data['PM10'][:]
    voc = data['VOC'][:]
    so2 = data['SO2'][:]

    return lon,lat,bc,co,co2,nh3,nox,oc,pm25,pm10,voc,so2


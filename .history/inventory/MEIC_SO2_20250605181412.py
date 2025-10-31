import netCDF4 as nc
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, BoundaryNorm

def read_MEIC_data(inputpath,year,mon,department):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    filename = f'MEIC-{c[0]}-{c[1]}{department}'.nc'
    data = nc.Dataset(inputpath + filename)
    lon = data['lon'][:]
    lat = data['lat'][:]
    time = data['time'][:]
    so2 = data['SO2'][:][0]

    return lon,lat,so2

def choose_LL_data(lon,lat,species):
    #range_LL = (114,119,36,41)
    range_LL = (114,119,36,41)
    lon_indices = np.where((lon >= range_LL[0]) & (lon < range_LL[1]))[0]
    lat_indices = np.where((lat >= range_LL[2]) & (lat < range_LL[3]))[0]
    species_ll = species[lat_indices[:,np.newaxis], lon_indices]

    return species_ll

if __name__=="__main__":
    so2 = []
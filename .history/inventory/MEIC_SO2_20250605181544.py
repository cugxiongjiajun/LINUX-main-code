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
    for year in [2013,2014,2015,2016,2017,2018,2019,2020]:
        for mon in [1,2,3,4,5,6,7,8,9,10,11,12]:
            for department in ['pwr','act','']
            d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
            b = str(d)
            c = b.split('-')
            inputpath_MEIC = f'/data/jjxiong/MEIC/{c[0]}{c[1]}/'
            lonM,latM,so2M = read_MEIC_data(inputpath_MEIC,year,mon)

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
            #tol = np.sum(bc_MEIC)+np.sum(nh3_MEIC)+np.sum(oc_MEIC)+np.sum(so2_MEIC)+np.sum(nox_MEIC)+np.sum(pm25_MEIC)+np.sum(pm10_MEIC)+np.sum(voc_MEIC)
            #MEIC_all.append(tol)
            bc.append(np.sum(bc_MEIC))
            nh3.append(np.sum(nh3_MEIC))
            oc.append(np.sum(oc_MEIC))
            so2.append(np.sum(so2_MEIC))
            nox.append(np.sum(nox_MEIC))
            pm25.append(np.sum(pm25_MEIC))
            pm10.append(np.sum(pm10_MEIC))
            voc.append(np.sum(voc_MEIC))
            co.append(np.sum(co_MEIC))
            co2.append(np.sum(co2_MEIC))
            time.append(f'{c[0]}{c[1]}')
            print(f'{c[0]}{c[1]}')
    df = pd.DataFrame({'time': time, 'bc': bc, 'nh3': nh3, 'oc': oc, 'so2': so2, 'nox': nox, 'pm25': pm25, 'pm10': pm10, 'voc': voc, 'co': co, 'co2': co2})
    df.T.to_csv(f'/home/jjxiong/MEIC_speciess_MONTHLY_2013_2020.csv', index=False, header=False)
        

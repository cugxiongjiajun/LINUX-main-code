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
    filename = f'MEIC-{c[0]}-{c[1]}{department}.nc'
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
    
    time = []
    
    for department in ['pwr','act','rdt','idt','tpt']:
        for year in [2012,2017,2020]:
            so2 = []
            for mon in [1,2,3,4,5,6,7,8,9,10,11,12]:
                d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
                b = str(d)
                c = b.split('-')
                inputpath_MEIC = f'/data/jjxiong/MEIC/{department}_{c[0]}{c[1]}/'
                lonM,latM,so2M = read_MEIC_data(inputpath_MEIC,year,mon,department)
                so2_MEIC = choose_LL_data(lonM,latM,so2M) 
                so2.append(np.sum(so2_MEIC))
                time.append(f'{c[0]}{c[1]}')
                #print(f'{c[0]}{c[1]}')
            print(len(so2))
            print({department},{year}, np.nanmean(np.array(so2)))
                
   
    #df = pd.DataFrame({'time': time, '': bc, 'nh3': nh3, 'oc': oc, 'so2': so2, 'nox': nox, 'pm25': pm25, 'pm10': pm10, 'voc': voc, 'co': co, 'co2': co2})
    #df.T.to_csv(f'/home/jjxiong/MEIC_speciess_MONTHLY_2013_2020.csv', index=False, header=False)
        

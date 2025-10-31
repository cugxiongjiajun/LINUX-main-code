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

def compute_grid():
    pass

def save_CEDS_revise(filepath,outpath,year,mon):
    #清空输出路径
    if os.path.exists(outpath):
        files = os.listdir(outpath)
        if files:
            for file in files:
                file_path = os.path.join(outpath, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            print("Files removed successfully from the directory:", outpath)
        else:
            print("No files found in the directory:", outpath)
    else:
        print("Directory does not exist.")
    
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')

    f = nc.Dataset(outpath + f'CEDS-{year}-{mon}' + '.nc' , 'w' , format = 'NETCDF4')

    f.title = f'CEDS-{year}-{mon}'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.Filename = f'CEDS-{year}-{mon}.nc'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    f.createDimension('lon',size=720)
    f.createDimension('lat',size=360)
    f.createDimension('time',size=None)

    lon = f.createVariable('lon','f4',dimensions='lon')
    lat = f.createVariable('lat','f4',dimensions='lat')
    time = f.createVariable('time','f4',dimensions='time')

    lon[:] = np.arange(-180, 180, 0.5, dtype=np.float32)
    lat[:] = np.arange(-90 , 90 , 0.5, dtype=np.float32)
    time[:] = 0

    lon.units = 'degrees_east'
    lat.units = 'degrees_north'
    time.units = f'days since {c[0]}-{c[1]}-01 00:00:00'

    lon.long_name = "Longitude"
    lat.long_name = "Latitude"
    time.long_name = "time"

    lon.axis = "X"
    lat.axis = "Y"
    time.axis = "T"

    for speciesname in ['ALD2','ALK4_butanes','ALK4_hexanes','ALK4_pentanes','BC', 
                        'BENZ','BUTENE','C2H2','C2H4','C2H6','C3H8','CH2O','CHC',
                        'CO2','CO','EOH','ESTERS','ETHERS','HCOOH','MEK','N2O',
                        'NH3','NO','OC','OTHER_AROM','OTHER_VOC','PRPE','SO2','TMB',
                        'TOLU','XYLE']:
        species = read_CEDS_data(filepath,speciesname,year,mon)
        species = species.astype(float)

        x=f.createVariable(f'{speciesname}' , 'f4' , dimensions=('lat','lon'))
        x.units = 'Ton/month'
        x.long_name = f"Total monthly {speciesname} emissions of CEDS all department"
        x[:] = species
    
    f.close()

    print('----------!!!!REVISE SUCCESS!!!----------')

if __name__=="__main__":
    filepath = '/data/gcdata/ExtData/HEMCO/CEDS/v2021-06/2012/'
    outpath = '/data2/jjxiong/CEDS_revise/'
    year=2012
    mon=7

    save_CEDS_revise(filepath,outpath,year,mon)
    


# ------------------------------------

# @ project     :CEDS_revise
# @ Author      :JJXiong
# @ StateTime   :2024/8/9
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime

# ------------------------------------ 

def read_CEDS_data(filepath,speciesname,year,mon):
    filename = f'{speciesname}-em-anthro_CMIP_CEDS_{year}.nc'
    mon1 = mon-1
    agr = nc.Dataset(filepath+filename).variables[f'{speciesname}_agr'][:]
    ene = nc.Dataset(filepath+filename).variables[f'{speciesname}_ene'][:]
    ind = nc.Dataset(filepath+filename).variables[f'{speciesname}_ind'][:]
    rco = nc.Dataset(filepath+filename).variables[f'{speciesname}_rco'][:]
    slv = nc.Dataset(filepath+filename).variables[f'{speciesname}_slv'][:]
    tra = nc.Dataset(filepath+filename).variables[f'{speciesname}_tra'][:]
    wst = nc.Dataset(filepath+filename).variables[f'{speciesname}_wst'][:]

    total = agr + ene + ind + rco +slv + tra + wst

    return total

def save_CEDS_revise(filepath,outpath,year,name):
    d = datetime.strptime("%s"%(year), "%Y").date()
    b = str(d)
    c = b.split('-')

    f = nc.Dataset(outpath + f'CEDS_{name}_{year}' + '.nc' , 'w' , format = 'NETCDF4')

    f.title = f'CEDS-{year}'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.Filename = f'CEDS_{name}_{year}.nc'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    f.createDimension('lon',size=720)
    f.createDimension('lat',size=360)
    f.createDimension('time',size=12)

    lon = f.createVariable('lon','f4',dimensions='lon')
    lat = f.createVariable('lat','f4',dimensions='lat')
    time = f.createVariable('time','f4',dimensions='time')

    lon[:] = np.arange(-180, 180, 0.5, dtype=np.float32)
    lat[:] = np.arange(-90 , 90 , 0.5, dtype=np.float32)
    time[:] = [22645, 22676, 22705, 22736, 22766, 22797, 22827, 22858, 22889, 22919, 22950, 22980]

    lon.units = 'degrees_east'
    lat.units = 'degrees_north'
    time.units = f'days since 1950-1-1 00:00:00'

    lon.long_name = "Longitude"
    lat.long_name = "Latitude"
    time.long_name = "time"

    lon.axis = "X"
    lat.axis = "Y"
    time.axis = "T"

    species = read_CEDS_data(filepath,name,year)
    species = species.astype(float)

    x=f.createVariable('specie' , 'f4' , dimensions=('time','lat','lon'))
    x.units = 'kg m-2 s-1'
    x.long_name = f"Total monthly {name} emissions of CEDS"
    x[:] = species

    f.close()

    print('----------!!!!REVISE SUCCESS!!!----------')

if __name__=="__main__":
    filepath = '/data/gcdata/ExtData/HEMCO/CEDS/v2021-06/2012/'
    outpath = '/data2/jjxiong/CEDS_revise/'
    year=2012

    ''''BC','OC','NO','CO','SO2','NH3','CO2', 'EOH', 'C2H6', 'C3H8',
    'ALK4_butanes', 'ALK4_pentanes', 'ALK4_hexanes', 'C2H4', 'PRPE', 'C2H2'
    , 'BENZ', 'TOLU', 'XYLE', 'CH2O','ALD2', 'MEK', 'HCOOH'''

    for name in ['BC','OC','NO','CO','SO2','NH3','CO2', 'EOH', 'C2H6', 'C3H8',
    'ALK4_butanes', 'ALK4_pentanes', 'ALK4_hexanes', 'C2H4', 'PRPE', 'C2H2'
    , 'BENZ', 'TOLU', 'XYLE', 'CH2O','ALD2', 'MEK', 'HCOOH']:
        print(name)
        save_CEDS_revise(filepath,outpath,year,name)
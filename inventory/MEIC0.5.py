# ------------------------------------

# @ project     :MEIC_0.5_revise
# @ Author      :JJXiong
# @ StateTime   :2024/5/15
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import os
import shutil
import Nio
from datetime import datetime

# ------------------------------------

def read_MEIC_data(input_filepath,speciesname,year,mon):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')

    filename = f'MEIC-{c[0]}-{c[1]}.nc'
    species = nc.Dataset(input_filepath + f'{c[0]}{c[1]}/' + 
                         filename).variables[f'{speciesname}'][:][0,:,:]
    species_x1 = species[:,0::2]
    species_x2 = species[:,1::2]
    species_x  = species_x1+species_x2

    species_xy1 = species_x[0::2,:]
    species_xy2 = species_x[1::2,:]
    species_xy  = species_xy1+species_xy2

    return species_xy

def save_MEIC_05(input_filepath,outpath,year,mon):
    '''if os.path.exists(outpath):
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
        print("Directory does not exist.")'''

    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')

    f = nc.Dataset(outpath + f'MEIC-{year}-{mon}-05' + '.nc' , 'w' , format = 'NETCDF4')

    f.title = f'MEIC-{year}-{mon}-0.5°*0.5°'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.Filename = f'MEIC-{year}-{mon}.nc'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    f.createDimension('lon',size=160)
    f.createDimension('lat',size=100)
    f.createDimension('time',size=None)

    lon = f.createVariable('lon','f4',dimensions='lon')
    lat = f.createVariable('lat','f4',dimensions='lat')
    time = f.createVariable('time','f4',dimensions='time')

    lon[:] = np.arange(70.125, 150, 0.5, dtype=np.float32)
    lat[:] = np.arange(10.125, 60 , 0.5, dtype=np.float32)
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

    for speciesname in ['BC', 'CO', 'CO2', 'NH3', 'NOx', 'OC', 'PM2.5','PM10', 'PMcoarse', 
                        'ALD','CSL', 'ETH', 'GLY', 'HC3', 'HC5', 'HC8', 'HCHO',
                        'ISO', 'KET', 'MACR', 'MGLY', 'MVK', 'NR','NVOL',
                        'OL2', 'OLI', 'OLT', 'ORA1', 'ORA2', 'TOL', 'XYL', 'SO2']:
        species = read_MEIC_data(input_filepath,speciesname,year,mon)
        species = species.astype(float)

        x = f.createVariable(f'{speciesname}' , 'f4' , dimensions=('lat','lon'))
        x.units = 'Ton/month'
        x.long_name = f"Total monthly {speciesname} emissions of MEIC five department in 0.5°*0.5°"
        x[:] = species
    
    f.close()

    print('----------!!!!REVISE SUCCESS!!!----------')


if __name__=="__main__":
    input_filepath = '/data/jjxiong/MEIC/'
    outpath = '/data2/jjxiong/MEIC_revise/'
    year = 2017
    mon = 7

    save_MEIC_05(input_filepath,outpath,year,mon)
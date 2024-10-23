# ------------------------------------

# @ project     :EDGAR_sum
# @ Author      :JJXiong
# @ StateTime   :2024/5/2
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from scipy import interpolate
import Nio
from datetime import datetime
import os
import shutil

# ------------------------------------

#read data and interpolation

def read_and_interpolation(input_path,filename):
    International_Shipping = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_1_International_Shipping'][:]
    Domestic_Aviation = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_2_1_Domestic_Aviation'][:]
    International_Aviation = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_2_2_International_Aviation'][:]
    Energy = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_3_Energy'][:]
    Industry = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_4_1_Industry'][:]
    Road_Transport = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_5_1_Road_Transport'][:]
    Brake_and_Tyre_wear = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_5_2_Brake_and_Tyre_wear'][:]
    Domestic_shipping = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_5_3_Domestic_shipping'][:]
    Other_ground_transport = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_5_4_Other_ground_transport'][:]
    Residential = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_6_Residential'][:]
    Waste = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_7_Waste'][:]
    Agricultural_waste_burning = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_8_1_Agricultural_waste_burning'][:]
    Agriculture_livestock = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_8_2_Agriculture_livestock'][:]
    Agriculture_crops = nc.Dataset(input_path \
                        + filename).variables['HTAPv3_8_3_Agriculture_crops'][:]
    
    International_Shipping = np.array(International_Shipping[6,:,:])
    Domestic_Aviation = np.array(Domestic_Aviation[6,:,:])
    International_Aviation = np.array(International_Aviation[6,:,:])
    Energy = np.array(Energy[6,:,:])
    Industry = np.array(Industry[6,:,:])
    Road_Transport = np.array(Road_Transport[6,:,:])
    Brake_and_Tyre_wear = np.array(Brake_and_Tyre_wear[6,:,:])
    Domestic_shipping = np.array(Domestic_shipping[6,:,:])
    Other_ground_transport = np.array(Other_ground_transport[6,:,:])
    Residential = np.array(Residential[6,:,:])
    Waste = np.array(Waste[6,:,:])
    Agricultural_waste_burning = np.array(Agricultural_waste_burning[6,:,:])
    Agriculture_livestock = np.array(Agriculture_livestock[6,:,:])
    Agriculture_crops = np.array(Agriculture_crops[6,:,:])

    species = International_Shipping + Domestic_Aviation + International_Aviation + Energy \
        + Industry + Road_Transport + Brake_and_Tyre_wear +Domestic_shipping + Other_ground_transport \
        + Residential + Waste + Agricultural_waste_burning + Agriculture_livestock + Agriculture_crops

    
    #print(specise.shape)

    #分辨率变换
    new_resolution = 0.25
    new_rows = int(species.shape[0] * 0.1 / new_resolution)
    new_cols = int(species.shape[1] * 0.1 / new_resolution)
    rows_indices = np.linspace(0, species.shape[0] - 1, new_rows)
    cols_indices = np.linspace(0, species.shape[1] - 1, new_cols)
    #create interpolation function
    interpolation_function = interpolate.interp2d(np.arange(species.shape[1]), np.arange(species.shape[0]), species, kind='linear')
    #interpolation
    new_species = interpolation_function(cols_indices, rows_indices)
    new_species = new_species.reshape((new_rows, new_cols))

    #print(new_species.shape)

    #lon and lat
    lon = np.array(nc.Dataset(input_path + filename).variables['lon'][:])
    lat = np.array(nc.Dataset(input_path + filename).variables['lat'][:])
    lon_interpolation_function = interpolate.interp1d(np.arange(lon.size), lon ,kind = 'linear')
    lat_interpolation_function = interpolate.interp1d(np.arange(lat.size), lat ,kind = 'linear')
    new_lon = lon_interpolation_function(cols_indices)
    new_lat = lat_interpolation_function(rows_indices)
    
    #print(new_lon.shape,new_lat.shape)
    
    return new_species,new_lat,new_lon

def save_EDGAR(species,lat,lon,out_path,name):
    #清空输出路径
    if os.path.exists(out_path):
        files = os.listdir(out_path)
        if files:
            for file in files:
                file_path = os.path.join(out_path, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            print("Files removed successfully from the directory:", out_path)
        else:
            print("No files found in the directory:", out_path)
    else:
        print("Directory does not exist.")

    f = Nio.open_file(out_path+'/'+f'2012_EDGAR_{name}'+'.nc','c')

    f.title = f'2012 EDGAR {name} emission data'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.Filename = f'2012_EDGAR_{name}.nc'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lon = np.arange(-180, 180, 0.25, dtype=np.float32)
    lat = np.arange(-90, 90, 0.25, dtype=np.float32)
    #print(lon.shape,lat.shape)

    f.create_dimension('lon',1440)
    f.create_dimension('lat',720)
    f.create_dimension('time',None)

    f.create_variable('lon','f',('lon',))
    f.create_variable('lat','f',('lat',))
    f.create_variable('time','f',('time',))

    f.variables['lon'].units = 'degrees_east'
    f.variables['lat'].units = 'degrees_north'
    f.variables['time'].units = 'days since 2012-07-01 00:00:00'

    f.variables['lon'].long_name = "Longitude"
    f.variables['lat'].long_name = "Latitude"
    f.variables['time'].long_name = "time"

    f.variables['lon'].axis = "X"
    f.variables['lat'].axis = "Y"
    f.variables['time'].axis = "T"

    f.variables['lon'][:] = lon
    f.variables['lat'][:] = lat
    f.variables['time'][:] = 0

    #print(species.shape,type(species))
    species = np.float32(species)

    f.create_variable(f'{name}','f',('lat','lon',))
    f.variables[f'{name}'].units = 'ton/month'
    f.variables[f'{name}'].long_name = f"Total monthly {name} emissions"
    f.variables[f'{name}'][:] = species

    f.close()

if __name__=="__main__":
    input_path = '/data3/jjxiong/EDGAR/HTAP3/'
    out_path = '/data3/jjxiong/EDGAR/EDGAR_RE/'
    
    #BC
    BC_filename = 'edgar_HTAPv3_2012_BC.nc'
    BC,lat,lon = read_and_interpolation(input_path,BC_filename)
    print('Successfully reading and interpolating BC')
    save_EDGAR(BC,lat,lon,out_path,'BC')
    print('Successfully saving BC')

    #OC
    OC_filename = 'edgar_HTAPv3_2012_OC.nc'
    OC,lat,lon = read_and_interpolation(input_path,OC_filename)
    print('Successfully reading and interpolating OC')
    save_EDGAR(OC,lat,lon,out_path,'OC')
    print('Successfully saving OC')

    #PM2.5
    PM25_filename = 'edgar_HTAPv3_2012_PM2.5.nc'
    PM25,lat,lon = read_and_interpolation(input_path,PM25_filename)
    print('Successfully reading and interpolating PM2.5')
    save_EDGAR(PM25,lat,lon,out_path,'PM2.5')
    print('Successfully saving PM2.5')

    #PM10
    PM10_filename = 'edgar_HTAPv3_2012_PM10.nc'
    PM10,lat,lon = read_and_interpolation(input_path,PM10_filename)
    print('Successfully reading and interpolating PM10')
    save_EDGAR(PM10,lat,lon,out_path,'PM10')
    print('Successfully saving PM10')

    
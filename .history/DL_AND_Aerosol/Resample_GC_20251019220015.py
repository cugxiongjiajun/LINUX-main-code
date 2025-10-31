
# ------------------------------------

# @ project     :Resample_GEOS-Chem
# @ Author      :JJXiong
# @ EndTime     :2025/9/28
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import Resample_MERRA2

# ------------------------------------

def read_GC_data(input_path,year,mon,day):
    f = nc.Dataset(input_path + f'resample_v_model_{year}_{mon}_{day}.nc', 'r')
    ec = f['EC_model'][:]

    return ec

def read_CALIOP_data(CALIOP_PATH,year,mon,day,t):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}-{t}.nc', 'r')
    ec_cal = f['EC'][:]
    lon = f['lon'][:]
    lat = f['lat'][:]

    return lon,lat,ec_cal

def resample_CALIOP_altitude(ec_cal,MERRA2_al,CALIOP_al):
    result = np.full_like(ec_cal[:,:,:24],np.nan)
    CALIOP_al_new,idx = Resample_MERRA2.filter_sat_altitude_by_model(MERRA2_al,CALIOP_al)
    for lon in range(ec_cal.shape[0]):
        for lat in range(ec_cal.shape[1]):
            for al in range(MERRA2_al[:24].shape[0]):
                result[lon,lat,al] = ec_cal[lon,lat,idx[al]]
    
    return result

def save_GC_resample(input_path, year, mon, day ,t , out_filename):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')

    ec = read_GC_data(input_path,year,mon,day)
    ec_tmp = np.zeros((24, 47, 31, 33))
    ec_tmp[:, :47, :, :] = ec
    CALIOP_Hour, data_hour_mask, unique_hour_num = Resample_MERRA2.get_CALIOP_Hour(CALIOP_PATH,year,mon,day,t)
    time_minutes =  np.arange(0, 24 * 60, 60)
    ec_new = Resample_MERRA2.time_resampling(ec_tmp,time_minutes,CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:]
    lon_new,lat_new,ec_cal = read_CALIOP_data(CALIOP_PATH,year,mon,day,t)
    al_new = Resample_MERRA2.get_v_grid()[:24]

    newfile = nc.Dataset(out_filename + f'resample-GC-{c[0]}{c[1]}{c[2]}-{t}' + '.nc', 'w', format='NETCDF4')
    newfile.title = f'CALIOP-EC-{c[0]}{c[1]}{c[2]}'
    newfile.Contact = '2361657963@qq.com'
    newfile.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    newfile.createDimension('lon', lon_new.shape[0])
    newfile.createDimension('lat', lon_new.shape[1])
    newfile.createDimension('altitude', ec_new.shape[0])

    lon_var = newfile.createVariable('lon', 'f4', ('lon','lat'))
    lat_var = newfile.createVariable('lat', 'f4', ('lon','lat'))
    EC_var = newfile.createVariable('EC', 'f4', ('altitude','lat','lon'))
    al_var = newfile.createVariable('al', 'f4', ("altitude",))

    lon_var.units = '°'
    lat_var.units = '°'
    EC_var.units = 'km-1'
    al_var.units = 'km'

    
    lon_var.long_name = "Longitude"
    lat_var.long_name = "Latitude"
    EC_var.long_name = 'Extinction Coefficient'
    al_var.long_name = "Altitude"

    lon_var[:] = lon_new.astype(np.float32)
    lat_var[:] = lat_new.astype(np.float32)
    EC_var[:] = ec_new.astype(np.float32)
    al_var[:] = al_new.astype(np.float32)

    newfile.close()

def save_CAL_resample(CALIOP_PATH, year, mon, day ,t , out_CAL):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')

    CALIOP_al = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}-{t}' + '.nc')['al'][:]
    MERRA2_al = Resample_MERRA2.get_v_grid()
    lon_new,lat_new,ec_cal = read_CALIOP_data(CALIOP_PATH,year,mon,day,t)
    ec_new = resample_CALIOP_altitude(ec_cal,MERRA2_al,CALIOP_al)
    al_new = Resample_MERRA2.get_v_grid()[:24]

    newfile = nc.Dataset(out_CAL + f'resample-caliop-{c[0]}{c[1]}{c[2]}-{t}' + '.nc', 'w', format='NETCDF4')
    newfile.title = f'CALIOP-EC-{c[0]}{c[1]}{c[2]}'
    newfile.Contact = '2361657963@qq.com'
    newfile.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    newfile.createDimension('lon', lon_new.shape[0])
    newfile.createDimension('lat', lon_new.shape[1])
    newfile.createDimension('altitude', ec_new.shape[2])

    lon_var = newfile.createVariable('lon', 'f4', ('lon','lat'))
    lat_var = newfile.createVariable('lat', 'f4', ('lon','lat'))
    EC_var = newfile.createVariable('EC', 'f4', ('lon','lat','altitude'))
    al_var = newfile.createVariable('al', 'f4', ("altitude",))

    lon_var.units = '°'
    lat_var.units = '°'
    EC_var.units = 'km-1'
    al_var.units = 'km'

    lon_var.long_name = "Longitude"
    lat_var.long_name = "Latitude"
    EC_var.long_name = 'Extinction Coefficient'
    al_var.long_name = "Altitude"

    lon_var[:] = lon_new.astype(np.float32)
    lat_var[:] = lat_new.astype(np.float32)
    EC_var[:] = ec_new.astype(np.float32)
    al_var[:] = al_new.astype(np.float32)

    newfile.close()


if __name__=="__main__":
    input_path = '/data2/jjxiong/GC/jjxiong-resample-v/'
    CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
    out_filename = '/data2/jjxiong/GC/jjxiong-GC/'
    out_CAL = '/data2/jjxiong/CAL_resample/'
    year = 2019
    mon = 1
    day = 1
    t = 'D'

    #d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    #b = str(d)
    #c = b.split('-')
    #CALIOP_al = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}-{t}' + '.nc')['al'][:]
    #MERRA2_al = Resample_MERRA2.get_v_grid()
    #lon,lat,ec_cal = read_CALIOP_data(CALIOP_PATH,year,mon,day,t)
    #ec_new = resample_CALIOP_altitude(ec_cal,MERRA2_al,CALIOP_al)



    

    #for t in ['D','N']:#'D'
    #    for year in [2017,2018,2019]:
    #        for mon in range(1,13):
    #            if mon in [1, 3, 5, 7, 8, 10, 12]:
    #                daynum = 31
    #            elif mon in [4, 6, 9, 11]:
    #                daynum = 30
    #            else:
    #                if (year % 4 == 0 & year % 100 != 0) | (year % 400 == 0):
    #                    daynum = 29
    #                else:
    #                    daynum = 28
    #            for day in range(1,daynum+1):
    #                try:
    #                    
    #                    save_GC_resample(input_path, year, mon, day ,t , out_filename)
    #                    save_CAL_resample(CALIOP_PATH, year, mon, day ,t , out_CAL)
    #                    print(f"{year}-{mon}-{day}-{t}" + ' be saved')
    #                except:
    #                    continue
    #               
    #print('----------!!!resample completed!!!----------')

    
# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/10/11
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import Resample_MERRA2_v2

# ------------------------------------

def read_CALIOP_data(CALIOP_PATH,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}.nc', 'r')
    ec_cal = f['EC'][:][:,:,:,1:24]#(时间、经度、维度、高度)
    lat = f["lat"][:]
    lon = f["lon"][:]
    al = f['al'][1:24]

    return lon,lat,ec_cal,al

def read_GC_data(input_path,year,mon,day):
    f = nc.Dataset(input_path + f'resample_v_model_{year}_{mon}_{day}.nc', 'r')
    ec = f['EC_model'][:]
    lat = nc.Dataset('/data3/jjxiong/GEOS-OUTPUT/' + 'GEOSChem.Aerosols.20191230_0000z.nc4', 'r')["lat"][:]
    lon = nc.Dataset('/data3/jjxiong/GEOS-OUTPUT/' + 'GEOSChem.Aerosols.20191230_0000z.nc4', 'r')["lon"][:]

    return lat,lon,ec

def sync_nan_positions(ec_cal, ec_gc):
    
    ec_gc_processed = np.where(np.isnan(ec_cal), np.nan, ec_gc)
    
    return ec_gc_processed

def save_nan_data_CAL_and_GC(input_path,CALIOP_PATH,outpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    lat,lon,ec_gc = read_GC_data(input_path,year,mon,day)
    ec_gc_ll,_,_ = Resample_MERRA2_v2.extract_var_by_latlon_robust(lat, lon, ec_gc, lat_range = (0, 60), lon_range= (70, 150))
    ec_gc_ll = ec_gc_ll[:,1:24,:,:]
    ec_gc_ll = ec_gc_ll.transpose(0, 3, 2, 1)
    lon, lat, ec_cal, al = read_CALIOP_data(CALIOP_PATH,year,mon,day)
    ec_gc_nan = sync_nan_positions(ec_cal,ec_gc_ll)
    residual_gc_cal = ec_gc_nan - ec_cal

    newfile = nc.Dataset(outpath + f'TF-GC-inputdata-EC-{c[0]}{c[1]}{c[2]}' + '.nc', 'w', format='NETCDF4')
    newfile.title = f'GC-CAL_{c[0]}{c[1]}{c[2]}'
    newfile.Contact = '2361657963@qq.com'
    newfile.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    newfile.createDimension('lon', lon.shape[0])
    newfile.createDimension('lat', lon.shape[1])
    newfile.createDimension('altitude', al.shape[0])
    newfile.createDimension('time', ec_cal.shape[0])

    lon_var = newfile.createVariable('lon', 'f4', ('lon','lat'))
    lat_var = newfile.createVariable('lat', 'f4', ('lon','lat'))
    EC_cal = newfile.createVariable('EC_cal', 'f4', ('time','lon','lat','altitude'))
    EC_gc = newfile.createVariable('EC_gc', 'f4', ('time','lon','lat','altitude'))
    EC_residual = newfile.createVariable('EC_residual', 'f4', ('time','lon','lat','altitude'))
    al_var = newfile.createVariable('al', 'f4', ("altitude",))

    lon_var.units = '°'
    lat_var.units = '°'
    EC_cal.units = 'km-1'
    EC_gc.units = 'km-1'
    EC_residual.units = 'km-1'
    al_var.units = 'km'

    lon_var.long_name = "Longitude"
    lat_var.long_name = "Latitude"
    EC_cal.long_name = 'Extinction Coefficient (CALIOP)'
    EC_gc.long_name = 'Extinction Coefficient (GEOS-Chem)'
    EC_residual.long_name = 'Extinction Coefficient (GC - CAL)'
    al_var.long_name = "Altitude"

    lon_var[:] = lon.astype(np.float32)
    lat_var[:] = lat.astype(np.float32)
    EC_cal[:] = ec_cal.astype(np.float32)
    EC_gc[:] = ec_gc_nan.astype(np.float32)
    EC_residual[:] = residual_gc_cal.astype(np.float32)
    al_var[:] = al.astype(np.float32)

    newfile.close()

    return ec_gc_nan, ec_gc_ll, ec_gc



if __name__=="__main__":
    input_path = '/data2/jjxiong/GC/jjxiong-resample-v/'
    CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
    outpath = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC/'
    #year = 2019
    #mon = 1
    #day = 1
    #lat,lon,ec_gc = read_GC_data(input_path,year,mon,day)
    #ec_gc,_,_ = Resample_MERRA2_v2.extract_var_by_latlon_robust(lat, lon, ec_gc, lat_range = (0, 60), lon_range= (70, 150))
    #ec_gc = ec_gc[:,1:24,:,:]
    #ec_gc = ec_gc.transpose(0, 3, 2, 1)
    #lon, lat, ec_cal, al = read_CALIOP_data(CALIOP_PATH,year,mon,day)
    #print(ec_gc.shape,ec_cal.shape)
    #ec_gc_nan = sync_nan_positions(ec_cal,ec_gc)
    #residual_gc_cal = ec_gc_nan - ec_cal

    ec_gc_nan_all = []
    ec_gc_ll_all = []
    ec_gc_all = []
   
    for year in [2019]:
        for mon in range(1,13):
            if mon in [1, 3, 5, 7, 8, 10, 12]:
                daynum = 31
            elif mon in [4, 6, 9, 11]:
                daynum = 30
            else:
                if (year % 4 == 0 & year % 100 != 0) | (year % 400 == 0):
                    daynum = 29
                else:
                    daynum = 28
            for day in range(1,daynum+1):
                try:
                    
                    ec_gc_nan, ec_gc_ll, ec_gc = save_nan_data_CAL_and_GC(input_path,CALIOP_PATH,outpath,year,mon,day)
                    print(f"{year}-{mon}-{day}" + ' be saved')
                    #ec_gc_nan_all.append(ec_gc_nan)
                    #ec_gc_ll_all.append(ec_gc_ll)
                    #ec_gc_all.append(ec_gc)
                except:
                    continue
                   
    #data_nan = np.array(ec_gc_nan_all)
    #data_ll = np.array(ec_gc_ll_all)
    #data = np.array(ec_gc_all)
#
    #print('------------ec_gc_nan------------')
    #print(f"原始形状: {data_nan.shape}")
    #print(f"NaN数量: {np.isnan(data_nan).sum()}")
    #print(f"非NaN数量: {np.count_nonzero(~np.isnan(data_nan))}")
    #if np.any(~np.isnan(data_nan)):
    #    valid_data = data_nan[~np.isnan(data_nan)]
    #    print(f"最大值: {np.max(valid_data)}")
    #    print(f"最小值: {np.min(valid_data)}")
    #    print(f"平均值: {np.mean(valid_data)}")
    #else:
    #    print("所有值都是NaN!")
#
    #print('------------ec_gc_ll------------')
    #print(f"原始形状: {data_ll.shape}")
    #print(f"NaN数量: {np.isnan(data_ll).sum()}")
    #print(f"非NaN数量: {np.count_nonzero(~np.isnan(data_ll))}")
    #if np.any(~np.isnan(data_ll)):
    #    valid_data = data_ll[~np.isnan(data_ll)]
    #    print(f"最大值: {np.max(valid_data)}")
    #    print(f"最小值: {np.min(valid_data)}")
    #    print(f"平均值: {np.mean(valid_data)}")
    #else:
    #    print("所有值都是NaN!")
#
    #print('------------ec_gc------------')
    #print(f"原始形状: {data.shape}")
    #print(f"NaN数量: {np.isnan(data).sum()}")
    #print(f"非NaN数量: {np.count_nonzero(~np.isnan(data))}")
    #if np.any(~np.isnan(data)):
    #    valid_data = data[~np.isnan(data)]
    #    print(f"最大值: {np.max(valid_data)}")
    #    print(f"最小值: {np.min(valid_data)}")
    #    print(f"平均值: {np.mean(valid_data)}")
    #else:
    #    print("所有值都是NaN!")
#
    #print('----------!!!resample completed!!!----------')


    

    
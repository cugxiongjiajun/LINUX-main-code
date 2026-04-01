# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/10/11
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import Resample_GC
import matplotlib.pyplot as plt

# ------------------------------------

def read_CALIOP_data(CALIOP_PATH,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}.nc', 'r')
    ec_cal = f['EC'][:][:,:,:,1:24]#(时间、经度、维度、高度)
    lon = f['lon'][:]
    lat = f['lat'][:]
    al = f['al'][1:24]

    return lon,lat,ec_cal,al

def read_CALIOP_data_47(CALIOP_PATH,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}.nc', 'r')
    ec_cal = f['EC'][:][:,:,:,:]#(时间、经度、维度、高度)
    lon = f['lon'][:]
    lat = f['lat'][:]
    al = f['al'][:]

    return lon,lat,ec_cal,al

def extract_var_by_latlon_robust(lat, lon, var, lat_range = (26, 54), lon_range= (-130, -70), return_indices=False):
    lon_min, lon_max = lon_range
    if lon_max < lon_min:
        lon_mask = (lon >= lon_min) | (lon <= lon_max)
    else:
        lon_mask = (lon >= lon_min) & (lon <= lon_max)
    
    lat_mask = (lat >= lat_range[0]) & (lat <= lat_range[1])
    
    if not np.any(lat_mask) or not np.any(lon_mask):
        raise ValueError(f"在纬度范围 {lat_range} 和经度范围 {lon_range} 内没有找到数据")
    
    lat_indices = np.where(lat_mask)[0]
    lon_indices = np.where(lon_mask)[0]
    
    if len(lat_indices) > 0 and len(lon_indices) > 0:
        lat_start, lat_end = lat_indices[0], lat_indices[-1] + 1
        lon_start, lon_end = lon_indices[0], lon_indices[-1] + 1
        
        var_subset = var[:, :, lat_start:lat_end, lon_start:lon_end]
        lat_subset = lat[lat_start:lat_end]
        lon_subset = lon[lon_start:lon_end]
    else:
        var_subset = np.array([])
        lat_subset = np.array([])
        lon_subset = np.array([])
    
    if return_indices:
        return var_subset, lat_subset, lon_subset, (lat_start, lat_end), (lon_start, lon_end)
    else:
        return var_subset, lat_subset, lon_subset

def sync_nan_positions(ec_cal, ec_gc):
    
    ec_gc_processed = np.where(np.isnan(ec_cal), np.nan, ec_gc)
    
    return ec_gc_processed

#ec_gc会和ec_cal的nan对齐再输出，且残差会把cal也对应的位置去除掉
def save_nan_data_CAL_and_GC(input_path,CALIOP_PATH,outpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    ec_gc = Resample_GC.read_GC_data(input_path,year,mon,day)[:,1:24,:,:]
    if np.ma.is_masked(ec_gc):
        print("检测到输入数据是 Masked Array，正在转换为标准 NaN 数组...")
        # filled(np.nan) 会把所有显示 '--' 的地方变成 nan
        ec_gc = ec_gc.filled(np.nan)
    lon_gc =np.array(nc.Dataset("/data3/jjxiong/GEOS-OUTPUT/GEOSChem.Aerosols.20190101_0000z.nc4", "r")[
              "lon"][:])
    lat_gc =np.array(nc.Dataset("/data3/jjxiong/GEOS-OUTPUT/GEOSChem.Aerosols.20190101_0000z.nc4", "r")[
              "lat"][:])
    ec_gc,_,_ = extract_var_by_latlon_robust(lat_gc, lon_gc, ec_gc)

    ec_gc = ec_gc.transpose(0, 3, 2, 1)
    lon, lat, ec_cal, al = read_CALIOP_data(CALIOP_PATH,year,mon,day)
    ec_gc_nan = sync_nan_positions(ec_cal,ec_gc)
    residual_gc_cal = ec_gc_nan - ec_cal

    ########################################################
    #print('ec_gc',ec_gc.shape)
    #nan_ec_gc_count = np.sum(np.isnan(ec_gc))
    #print(f"ec_gc的NaN的数量: {nan_ec_gc_count}")
    #print(np.nanmax(ec_gc),np.nanmin(ec_gc))
#
    #print('##############################################')
    #total_nan = np.sum(np.isnan(ec_gc))
    #print(f"\n总NaN数量: {total_nan}")
    #nan_mask = np.isnan(ec_gc)
    ## 对第四维进行求和
    #nan_by_4th_dim = np.sum(nan_mask, axis=(0, 1, 2))
    #for i, count in enumerate(nan_by_4th_dim):
    #    percentage = (count / total_nan * 100) if total_nan > 0 else 0
    #    print(f"第四维索引 {i}: NaN数量 = {count}, 占总NaN的百分比 = {percentage:.2f}%")
    ## 找出NaN最多的第四维索引
    #if len(nan_by_4th_dim) > 0:
    #    max_nan_index = np.argmax(nan_by_4th_dim)
    #    print(f"\nNaN最多的第四维索引: {max_nan_index}, NaN数量: {nan_by_4th_dim[max_nan_index]}")
    #print('##############################################')
#
    #print('ec_gc_nan',ec_gc_nan.shape)
    #nan_ec_gc_nan_count = np.sum(np.isnan(ec_gc_nan))
    #print(f"ec_gc_nan的NaN的数量: {nan_ec_gc_nan_count}")
    #print(np.nanmax(ec_gc_nan),np.nanmin(ec_gc_nan))
#
#
    #print('ec_cal',ec_gc.shape)
    #nan_ec_cal_count = np.sum(np.isnan(ec_cal))
    #print(f"ec_cal的NaN的数量: {nan_ec_cal_count}")
    #
    #print('离地面高度', al)
    ##########################################################

    newfile = nc.Dataset(outpath + f'TF-GC-inputdata-EC-{c[0]}{c[1]}{c[2]}-ec_gc_nan' + '.nc', 'w', format='NETCDF4')
    newfile.title = f'GC-CAL_{c[0]}{c[1]}{c[2]}——ec_cal_nan——23 layer[1:24]'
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
    EC_gc.long_name = 'Extinction Coefficient (GEOS-Chem)_nan(CALIOP)'
    EC_residual.long_name = 'Extinction Coefficient (GC - CAL)'
    al_var.long_name = "Altitude"

    lon_var[:] = lon.astype(np.float32)
    lat_var[:] = lat.astype(np.float32)
    EC_cal[:] = ec_cal.astype(np.float32)
    EC_gc[:] = ec_gc_nan.astype(np.float32)
    EC_residual[:] = residual_gc_cal.astype(np.float32)
    al_var[:] = al.astype(np.float32)

    newfile.close()

    ##########################################################
    #data = np.nanmean(ec_gc_nan, axis=0)[5,20,:]
    #data2 = np.nanmean(ec_cal, axis=0)[5,20,:]
    #print(data)
    #plt.figure(figsize=(6,8))
    #plt.plot(data, al, 
    #         color="blue", 
    #         label="GEOS-Chem"
    #         )
    #plt.plot(data2, al, 
    #         color="red", 
    #         label="CALIOP"
    #         )
    #plt.xlabel("EC [km$^-$$^1$]")
    #plt.ylabel("Altitude [km]")
    ##plt.legend()
    #plt.axis([0,0.5,0,6])
    #plt.tight_layout()
    #plt.show()
    ################################################################

#ec_gc直接输出，且高度是47层,无EC_residual
def save_data_CAL_and_GC(input_path,CALIOP_PATH,outpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    ec_gc = Resample_GC.read_GC_data(input_path,year,mon,day)[:,:,:,:]
    if np.ma.is_masked(ec_gc):
        print("检测到输入数据是 Masked Array，正在转换为标准 NaN 数组...")
        # filled(np.nan) 会把所有显示 '--' 的地方变成 nan
        ec_gc = ec_gc.filled(np.nan)
    lon_gc =np.array(nc.Dataset("/data3/jjxiong/GEOS-OUTPUT/GEOSChem.Aerosols.20190101_0000z.nc4", "r")[
              "lon"][:])
    lat_gc =np.array(nc.Dataset("/data3/jjxiong/GEOS-OUTPUT/GEOSChem.Aerosols.20190101_0000z.nc4", "r")[
              "lat"][:])
    ec_gc,_,_ = extract_var_by_latlon_robust(lat_gc, lon_gc, ec_gc)

    ec_gc = ec_gc.transpose(0, 3, 2, 1)
    lon, lat, ec_cal, al = read_CALIOP_data_47(CALIOP_PATH,year,mon,day)
    

    newfile = nc.Dataset(outpath + f'TF-GC-inputdata-EC-{c[0]}{c[1]}{c[2]}-ec_gc' + '.nc', 'w', format='NETCDF4')
    newfile.title = f'GC-CAL_{c[0]}{c[1]}{c[2]}——ec_cal——47 layer'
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
    al_var = newfile.createVariable('al', 'f4', ("altitude",))

    lon_var.units = '°'
    lat_var.units = '°'
    EC_cal.units = 'km-1'
    EC_gc.units = 'km-1'
    
    al_var.units = 'km'

    lon_var.long_name = "Longitude"
    lat_var.long_name = "Latitude"
    EC_cal.long_name = 'Extinction Coefficient (CALIOP)'
    EC_gc.long_name = 'Extinction Coefficient (GEOS-Chem)'
    al_var.long_name = "Altitude"

    lon_var[:] = lon.astype(np.float32)
    lat_var[:] = lat.astype(np.float32)
    EC_cal[:] = ec_cal.astype(np.float32)
    EC_gc[:] = ec_gc.astype(np.float32)
    al_var[:] = al.astype(np.float32)

    newfile.close()

    
if __name__=="__main__":
    input_path = '/data2/jjxiong/GC/jjxiong-resample-v-elevation/'
    CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
    outpath = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC_elevation/'
    #year = 2017
    #mon = 1
    #day = 1

    #save_nan_data_CAL_and_GC(input_path,CALIOP_PATH,outpath,year,mon,day)
   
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
                    
                    save_nan_data_CAL_and_GC(input_path,CALIOP_PATH,outpath,year,mon,day)
                    save_data_CAL_and_GC(input_path,CALIOP_PATH,outpath,year,mon,day)
                    print(f"{year}-{mon}-{day}" + ' be saved')
                except:
                    continue
                   
    print('----------!!!resample completed!!!----------')


    

    
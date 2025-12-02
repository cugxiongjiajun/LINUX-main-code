# ------------------------------------

# @ project     :Resample_HEMCO
# @ Author      :JJXiong
# @ EndTime     :2025/11/19
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import traceback
import Resample_GC_morelayer_parallel

# ------------------------------------

def get_HEMCO_day(PATH, year, mon, lat_range = (0, 60), lon_range= (70, 150)):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')

    var = [
        'EmisXYLE_Total',
        'EmisTOLU_Total',
        'EmisSO4_Total',
        'EmisPRPE_Total',
        'EmisBCPO_Total',
        'EmisBCPI_Total',
        'EmisOCPI_Total',
        'EmisOCPO_Total',
        'EmisSOAP_Total',
        'EmisNH3_Total',
        'EmisNO_Total',
        'EmisISOP_Total',
        'EmisSO2_Total'
    ]

    variables = {}
    lat, lon = None, None

    file_path = PATH + f'HEMCO_diagnostics.{c[0]}{c[1]}010000.nc'
    with nc.Dataset(file_path, 'r') as f:
        if lat is None:
            altitule = Resample_GC_morelayer_parallel.get_v_grid()
            lat = f["lat"][:]
            lon = f["lon"][:]
        for var_name in var:
            variables[var_name] = f[var_name][:]
    
    processed_vars = {}
    for var_name, data in variables.items():
        processed_vars[var_name], lat_subset, lon_subset = Resample_GC_morelayer_parallel.extract_var_by_latlon_robust(
            lat, lon, data, lat_range, lon_range
        )
    
    return (
        lat_subset, 
        lon_subset, 
        altitule,
        [processed_vars[i] for i in var]
    )

def process_variables_compact(data_dict, var_list):
    result_dict = {}
    
    for var_name in var_list:
        original_data = data_dict[var_name]
        
        # 一步完成：求和 -> 去掉第一维 -> 扩展到24层
        result = np.repeat(np.sum(original_data, axis=1)[0][np.newaxis, :, :], 24, axis=0)
        
        result_dict[var_name] = result
    
    return result_dict

def save_resample_HEMCO(path, outpath, year, mon, day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')

    lat_subset, lon_subset, altitule, all_vars = get_HEMCO_day(path, year, mon)
    var_dict = {}
    start_idx = 0
    var = [
        'EmisXYLE_Total',
        'EmisTOLU_Total',
        'EmisSO4_Total',
        'EmisPRPE_Total',
        'EmisBCPO_Total',
        'EmisBCPI_Total',
        'EmisOCPI_Total',
        'EmisOCPO_Total',
        'EmisSOAP_Total',
        'EmisNH3_Total',
        'EmisNO_Total',
        'EmisISOP_Total',
        'EmisSO2_Total'
    ]

    for i, var_name in enumerate(var):
        var_dict[var_name] = all_vars[start_idx + i]
    start_idx += len(var)
    var_dict_new = process_variables_compact(var_dict, var)

    # 创建NetCDF文件
    f = nc.Dataset(outpath + f'HEMCO-{c[0]}{c[1]}{c[2]}' + '.nc', 'w', format='NETCDF4')
    f.title = f'HEMCO-resample'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#
    # 创建维度
    f.createDimension('lon',len(lon_subset))
    f.createDimension('lat',len(lat_subset))
    f.createDimension('time', 24)

    lon = f.createVariable('lon','f4',dimensions='lon')
    lat = f.createVariable('lat','f4',dimensions='lat')

    lon[:] = lon_subset
    lat[:] = lat_subset

    lon.units = '°'
    lat.units = '°'
    lon.long_name = "Longitude"
    lat.long_name = "Latitude"

    for name in var:
        var_data = var_dict_new[name]
        nc_var = f.createVariable(f'{name}','f4', dimensions=('time', 'lat', 'lon'))
        nc_var[:] = var_data
    
    f.close()
    print(f"文件保存成功: {outpath}HEMCO-{c[0]}{c[1]}{c[2]}.nc")

    #print(np.array(var_dict['EmisSO4_Total']).shape)
    #print(np.array(var_dict_new['EmisSO4_Total']).shape)



if __name__=="__main__":
    path = '/data3/jjxiong/GEOS-OUTPUT/'
    outpath = '/data2/jjxiong/GC/resample-HEMCO/'

    for year in [2017,2018,2019]:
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
                    
                    save_resample_HEMCO(path,outpath,year,mon,day)
                    print(f"{year}-{mon}-{day}" + ' be saved')
                except:
                    continue
                   
    print('----------!!!resample completed!!!----------')
    





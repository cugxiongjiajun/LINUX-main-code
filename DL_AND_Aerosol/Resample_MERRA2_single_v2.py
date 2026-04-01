# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/10/21
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import glob
from scipy.spatial import cKDTree
import itertools
import Resample_MERRA2_v2

# ------------------------------------

def extract_var_by_latlon_robust(lat, lon, var, lat_range, lon_range, return_indices=False):
    """
    更健壮的版本，处理各种边界情况
    """
    
    # 处理经度环绕（如果经度范围跨越 180°）
    lon_min, lon_max = lon_range
    if lon_max < lon_min:
        # 处理如 (170, -170) 的情况
        lon_mask = (lon >= lon_min) | (lon <= lon_max)
    else:
        lon_mask = (lon >= lon_min) & (lon <= lon_max)
    
    lat_mask = (lat >= lat_range[0]) & (lat <= lat_range[1])
    
    # 检查是否有数据在范围内
    if not np.any(lat_mask) or not np.any(lon_mask):
        raise ValueError(f"在纬度范围 {lat_range} 和经度范围 {lon_range} 内没有找到数据")
    
    # 提取连续的区域（避免布尔索引产生不连续切片）
    lat_indices = np.where(lat_mask)[0]
    lon_indices = np.where(lon_mask)[0]
    
    # 确保索引是连续的
    if len(lat_indices) > 0 and len(lon_indices) > 0:
        lat_start, lat_end = lat_indices[0], lat_indices[-1] + 1
        lon_start, lon_end = lon_indices[0], lon_indices[-1] + 1
        
        var_subset = var[:, lat_start:lat_end, lon_start:lon_end]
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

def get_MERRA2_singlelayer_var_day(PATH,year,mon,day,lat_range = (26, 54), lon_range= (-130, -70)):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')

    for kind in ["A1","I3"]:
        f = nc.Dataset(PATH +f"{c[0]}/" + f"{c[1]}/" + f'MERRA2.{c[0]}{c[1]}{c[2]}.{kind}.2x25.nc4', 'r')
        if kind == "I3":
            time = f["time"][:]
            lat = f["lat"][:]
            lon = f["lon"][:]
            PS = f["PS"][:]
        if kind == "A1":
            ALBEDO = f["ALBEDO"][:]
            CLDTOT = f["CLDTOT"][:]
            EFLUX = f["EFLUX"][:]
            EVAP = f["EVAP"][:]
            FRSEAICE = f["FRSEAICE"][:]
            FRSNO = f["FRSNO"][:]
            GRN = f["GRN"][:]
            GWETROOT = f["GWETROOT"][:]
            GWETTOP = f["GWETTOP"][:]
            HFLUX = f["HFLUX"][:]
            LAI = f["LAI"][:]
            LWI = f["LWI"][:]
            LWGNT = f["LWGNT"][:]
            LWTUP = f["LWTUP"][:]
            PARDF = f["PARDF"][:]
            PARDR = f["PARDR"][:]
            PBLH = f["PBLH"][:]
            PRECANV = f["PRECANV"][:]
            PRECCON = f["PRECCON"][:]
            PRECLSC = f["PRECLSC"][:]
            PRECSNO = f["PRECSNO"][:]
            PRECTOT = f["PRECTOT"][:]
            QV2M = f["QV2M"][:]
            SEAICE00 = f["SEAICE00"][:]
            SEAICE10 = f["SEAICE10"][:]
            SEAICE20 = f["SEAICE20"][:]
            SEAICE30 = f["SEAICE30"][:]
            SEAICE40 = f["SEAICE40"][:]
            SEAICE50 = f["SEAICE50"][:]
            SEAICE60 = f["SEAICE60"][:]
            SEAICE70 = f["SEAICE70"][:]
            SEAICE80 = f["SEAICE80"][:]
            SEAICE90 = f["SEAICE90"][:]
            SLP = f["SLP"][:]
            SNODP = f["SNODP"][:]
            SNOMAS = f["SNOMAS"][:]
            SWGDN = f["SWGDN"][:]
            TO3 = f["TO3"][:]
            TROPPT = f["TROPPT"][:]
            TS = f["TS"][:]
            T2M = f["T2M"][:]
            U10M = f["U10M"][:]
            USTAR = f["USTAR"][:]
            V10M = f["V10M"][:]
            Z0M = f["Z0M"][:]
            T10M = f["T10M"][:]
            Q850 = f["Q850"][:]

    PS, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,PS,lat_range,lon_range)
    ALBEDO, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,ALBEDO,lat_range,lon_range)
    CLDTOT, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,CLDTOT,lat_range,lon_range)
    EFLUX, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,EFLUX,lat_range,lon_range)
    EVAP, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,EVAP,lat_range,lon_range)
    FRSEAICE, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,FRSEAICE,lat_range,lon_range)
    FRSNO, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,FRSNO,lat_range,lon_range)
    GRN, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,GRN,lat_range,lon_range)
    GWETROOT, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,GWETROOT,lat_range,lon_range)
    GWETTOP, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,GWETTOP,lat_range,lon_range)
    HFLUX, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,HFLUX,lat_range,lon_range)
    LAI, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,LAI,lat_range,lon_range)
    LWI, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,LWI,lat_range,lon_range)
    LWGNT, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,LWGNT,lat_range,lon_range)
    LWTUP, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,LWTUP,lat_range,lon_range)
    PARDF, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,PARDF,lat_range,lon_range)
    PARDR, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,PARDR,lat_range,lon_range)
    PBLH, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,PBLH,lat_range,lon_range)
    PRECANV, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,PRECANV,lat_range,lon_range)
    PRECCON, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,PRECCON,lat_range,lon_range)
    PRECLSC, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,PRECLSC,lat_range,lon_range)
    PRECSNO, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,PRECSNO,lat_range,lon_range)
    PRECTOT, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,PRECTOT,lat_range,lon_range)
    QV2M, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,QV2M,lat_range,lon_range)
    SEAICE00, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SEAICE00,lat_range,lon_range)
    SEAICE10, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SEAICE10,lat_range,lon_range)
    SEAICE20, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SEAICE20,lat_range,lon_range)
    SEAICE30, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SEAICE30,lat_range,lon_range)
    SEAICE40, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SEAICE40,lat_range,lon_range)
    SEAICE50, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SEAICE50,lat_range,lon_range)
    SEAICE60, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SEAICE60,lat_range,lon_range)
    SEAICE70, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SEAICE70,lat_range,lon_range)
    SEAICE80, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SEAICE80,lat_range,lon_range)
    SEAICE90, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SEAICE90,lat_range,lon_range)
    SLP, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SLP,lat_range,lon_range)
    SNODP, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SNODP,lat_range,lon_range)
    SNOMAS, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SNOMAS,lat_range,lon_range)
    SWGDN, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,SWGDN,lat_range,lon_range)
    TO3, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,TO3,lat_range,lon_range)
    TROPPT, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,TROPPT,lat_range,lon_range)
    TS, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,TS,lat_range,lon_range)
    T2M, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,T2M,lat_range,lon_range)
    U10M, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,U10M,lat_range,lon_range)
    USTAR, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,USTAR,lat_range,lon_range)
    V10M, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,V10M,lat_range,lon_range)
    Z0M, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,Z0M,lat_range,lon_range)
    T10M, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,T10M,lat_range,lon_range)
    Q850, lat_subset, lon_subset = extract_var_by_latlon_robust(lat,lon,Q850,lat_range,lon_range)

    PS = Resample_MERRA2_v2.interpolate_time(PS, time)[:,:,:].astype(float)

    print(PS.shape,TS.shape)

    return time,lat_subset,lon_subset,PS,ALBEDO,CLDTOT,EFLUX,EVAP,FRSEAICE,FRSNO,GRN,GWETROOT,GWETTOP,HFLUX,LAI,LWI,LWGNT,LWTUP,PARDF,PARDR,PBLH,PRECANV,PRECCON,PRECLSC,PRECSNO,PRECTOT,QV2M,SEAICE00,SEAICE10,SEAICE20,SEAICE30,SEAICE40,SEAICE50,SEAICE60,SEAICE70,SEAICE80,SEAICE90,SLP,SNODP,SNOMAS,SWGDN,TO3,TROPPT,TS,T2M,U10M,USTAR,V10M,Z0M,T10M,Q850

def save_resample_single_MERRA2(path,outpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')

    time,lat_subset,lon_subset,PS,ALBEDO,CLDTOT,EFLUX,EVAP,FRSEAICE,FRSNO,GRN,GWETROOT,GWETTOP,HFLUX,LAI,LWI,LWGNT,LWTUP,PARDF,PARDR,PBLH,PRECANV,PRECCON,PRECLSC,PRECSNO,PRECTOT,QV2M,SEAICE00,SEAICE10,SEAICE20,SEAICE30,SEAICE40,SEAICE50,SEAICE60,SEAICE70,SEAICE80,SEAICE90,SLP,SNODP,SNOMAS,SWGDN,TO3,TROPPT,TS,T2M,U10M,USTAR,V10M,Z0M,T10M,Q850 = get_MERRA2_singlelayer_var_day(path,year,mon,day)

    var_dict = {
        'PS': PS, 'ALBEDO': ALBEDO, 'CLDTOT': CLDTOT, 'EFLUX': EFLUX, 'EVAP': EVAP,
        'FRSEAICE': FRSEAICE, 'FRSNO': FRSNO, 'GRN': GRN, 'GWETROOT': GWETROOT,
        'GWETTOP': GWETTOP, 'HFLUX': HFLUX, 'LAI': LAI, 'LWI': LWI, 'LWGNT': LWGNT,
        'LWTUP': LWTUP, 'PARDF': PARDF, 'PARDR': PARDR, 'PBLH': PBLH, 'PRECANV': PRECANV,
        'PRECCON': PRECCON, 'PRECLSC': PRECLSC, 'PRECSNO': PRECSNO, 'PRECTOT': PRECTOT,
        'QV2M': QV2M, 'SEAICE00': SEAICE00, 'SEAICE10': SEAICE10, 'SEAICE20': SEAICE20,
        'SEAICE30': SEAICE30, 'SEAICE40': SEAICE40, 'SEAICE50': SEAICE50, 'SEAICE60': SEAICE60,
        'SEAICE70': SEAICE70, 'SEAICE80': SEAICE80, 'SEAICE90': SEAICE90, 'SLP': SLP,
        'SNODP': SNODP, 'SNOMAS': SNOMAS, 'SWGDN': SWGDN, 'TO3': TO3, 'TROPPT': TROPPT,
        'TS': TS, 'T2M': T2M, 'U10M': U10M, 'USTAR': USTAR, 'V10M': V10M, 'Z0M': Z0M,
        'T10M': T10M, 'Q850': Q850
    }

    f = nc.Dataset(outpath + f'resample-single-MERRA2-{c[0]}{c[1]}{c[2]}' + '.nc' , 'w' , format = 'NETCDF4')
    f.title = f'MERRA2_2°*2.5°_0-6km-resample_single'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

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

    for speciesname in ['PS','ALBEDO','CLDTOT','EFLUX','EVAP','FRSEAICE','FRSNO','GRN','GWETROOT','GWETTOP','HFLUX','LAI','LWI','LWGNT','LWTUP','PARDF','PARDR','PBLH','PRECANV','PRECCON','PRECLSC','PRECSNO','PRECTOT','QV2M','SEAICE00','SEAICE10','SEAICE20','SEAICE30','SEAICE40','SEAICE50','SEAICE60','SEAICE70','SEAICE80','SEAICE90','SLP','SNODP','SNOMAS','SWGDN','TO3','TROPPT','TS','T2M','U10M','USTAR','V10M','Z0M','T10M','Q850']:
        var_data = var_dict[speciesname]
        nc_var = f.createVariable(f'{speciesname}','f4', dimensions=('time', 'lat', 'lon'))
        nc_var[:] = var_data

    f.close()
    print(f"文件保存成功: {outpath}resample-single-MERRA2-{c[0]}{c[1]}{c[2]}.nc")


if __name__=="__main__":
    path = "/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/"
    outpath = '/data2/jjxiong/MERRA2_resample_v2_elevation_NA/'
    #save_resample_single_MERRA2(path,outpath,2019,1,1)

    for year in [2018]:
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
                    
                    save_resample_single_MERRA2(path,outpath,year,mon,day)
                    print(f"{year}-{mon}-{day}" + ' be saved')
                except:
                    continue
                   
    print('----------!!!resample completed!!!----------')
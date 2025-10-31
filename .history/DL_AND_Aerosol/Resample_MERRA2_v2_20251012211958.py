# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/10/11
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import glob
from scipy.spatial import cKDTree
import itertools

# ------------------------------------

def get_v_grid():
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel72.txt","r",encoding="gbk") as f:
        lev_al = f.readlines()
    edg=lev_al[::2]
    cen=lev_al[1::2]
    EDG=[]
    CEN=[]
    for i in edg:
        i=i[35:41]
        EDG.append(float(i))
    for i in cen:
        i=i[35:41]
        CEN.append(float(i))
    return np.array(CEN[::-1])

def read_CALIOP_data(CALIOP_PATH,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}.nc', 'r')
    ec_cal = f['EC'][:][:12,:,:,1:24]#(时间、经度、维度、高度)
    lon = f['lon'][:]
    lat = f['lat'][:]
    al = f['al'][1:24]

    return lon,lat,ec_cal,al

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
    
def interpolate_time(var_LL, time_minutes, target_hours=24):
    """
    将时间维度从8个时次插值到24小时
    
    参数:
    var_LL: 原始数据数组 (8, 72, 31, 33)
    time_minutes: 时间分钟数组 (8,)
    target_hours: 目标小时数，默认为24
    
    返回:
    插值后的数组 (24, 72, 31, 33)
    """
    # 将分钟转换为小时
    time_hours = time_minutes / 60.0  # [1.5, 4.5, 7.5, 10.5, 13.5, 16.5, 19.5, 22.5]
    
    # 目标小时位置 [0, 1, 2, ..., 23]
    target_hours_positions = np.arange(target_hours)
    
    # 初始化结果数组
    result = np.zeros((target_hours,) + var_LL.shape[1:])
    
    for target_hour in target_hours_positions:
        # 计算目标小时与所有原始时间点的距离
        distances = np.abs(target_hour - time_hours)
        
        # 找到最近的距离
        min_distance = np.min(distances)
        
        # 找到所有达到最小距离的点
        min_indices = np.where(distances == min_distance)[0]
        
        if len(min_indices) == 1:
            # 只有一个最近点，直接取值
            result[target_hour] = var_LL[min_indices[0]]
        else:
            # 有多个等距离的最近点，取平均值
            result[target_hour] = np.mean(var_LL[min_indices], axis=0)
    
    return result

def get_MERRA2_morelayer_var_day(PATH,year,mon,day,lat_range = (0, 60), lon_range= (70, 150)):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    

    for kind in ["A3cld","A3dyn","A3mstC","A3mstE","I3"]:
        f = nc.Dataset(PATH +f"{c[0]}/" + f"{c[1]}/" + f'MERRA2.{c[0]}{c[1]}{c[2]}.{kind}.2x25.nc4', 'r')
        if kind == "A3cld":
            time = f["time"][:]
            lev = f["lev"][:]
            altitule = get_v_grid()
            lat = f["lat"][:]
            lon = f["lon"][:]
            CLOUD = f["CLOUD"][:][:,1:24,:,:]
            OPTDEPTH = f["OPTDEPTH"][:][:,1:24,:,:]
            QI = f["QI"][:][:,1:24,:,:]
            QL = f["QL"][:][:,1:24,:,:]
            TAUCLI = f["TAUCLI"][:][:,1:24,:,:]
            TAUCLW = f["TAUCLW"][:][:,1:24,:,:]
        if kind =="A3dyn":
            DTRAIN = f["DTRAIN"][:][:,1:24,:,:]
            OMEGA = f["OMEGA"][:][:,1:24,:,:]
            RH = f["RH"][:][:,1:24,:,:]
            U = f["U"][:][:,1:24,:,:]
            V = f["V"][:][:,1:24,:,:]
        if kind =="A3mstC":
            DQRCU = f["DQRCU"][:][:,1:24,:,:]
            DQRLSAN = f["DQRLSAN"][:][:,1:24,:,:]
            REEVAPCN = f["REEVAPCN"][:][:,1:24,:,:]
            REEVAPLS = f["REEVAPLS"][:][:,1:24,:,:]
        if kind =="A3mstE":
            CMFMC = f["CMFMC"][:][:,1:24,:,:]
            PFICU = f["PFICU"][:][:,1:24,:,:]
            PFILSAN = f["PFILSAN"][:][:,1:24,:,:]
            PFLCU = f["PFLCU"][:][:,1:24,:,:]
            PFLLSAN = f["PFLLSAN"][:][:,1:24,:,:]
        if kind =="I3":
            PV = f["PV"][:][:,1:24,:,:]
            QV = f["QV"][:][:,1:24,:,:]
            T = f["T"][:][:,1:24,:,:]

    CLOUD_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,CLOUD,lat_range,lon_range)
    OPTDEPTH_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,OPTDEPTH,lat_range,lon_range)
    QI_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,QI,lat_range,lon_range)
    QL_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,QL,lat_range,lon_range)
    TAUCLI_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,TAUCLI,lat_range,lon_range)
    TAUCLW_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,TAUCLW,lat_range,lon_range)
    DTRAIN_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,DTRAIN,lat_range,lon_range)
    OMEGA_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,OMEGA,lat_range,lon_range)
    RH_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,RH,lat_range,lon_range)
    U_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,U,lat_range,lon_range)
    V_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,V,lat_range,lon_range)
    DQRCU_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,DQRCU,lat_range,lon_range)
    DQRLSAN_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,DQRLSAN,lat_range,lon_range)
    REEVAPCN_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,REEVAPCN,lat_range,lon_range)
    REEVAPLS_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,REEVAPLS,lat_range,lon_range)
    CMFMC_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,CMFMC,lat_range,lon_range)
    PFICU_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,PFICU,lat_range,lon_range)
    PFILSAN_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,PFILSAN,lat_range,lon_range)
    PFLCU_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,PFLCU,lat_range,lon_range)
    PFLLSAN_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,PFLLSAN,lat_range,lon_range)
    PV_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,PV,lat_range,lon_range)
    QV_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,QV,lat_range,lon_range)
    T_LL,lat_subset,lon_subset = extract_var_by_latlon_robust(lat,lon,T,lat_range,lon_range)

    CLOUD_new = interpolate_time(CLOUD_LL, time)[:,:,:,:].astype(float)
    OPTDEPTH_new = interpolate_time(OPTDEPTH_LL, time)[:,:,:,:].astype(float)
    QI_new = interpolate_time(QI_LL, time)[:,:,:,:].astype(float)
    QL_new = interpolate_time(QL_LL, time)[:,:,:,:].astype(float)
    TAUCLI_new = interpolate_time(TAUCLI_LL, time)[:,:,:,:].astype(float)
    TAUCLW_new = interpolate_time(TAUCLW_LL, time)[:,:,:,:].astype(float)
    DTRAIN_new = interpolate_time(DTRAIN_LL, time)[:,:,:,:].astype(float)
    OMEGA_new = interpolate_time(OMEGA_LL, time)[:,:,:,:].astype(float)
    RH_new = interpolate_time(RH_LL, time)[:,:,:,:].astype(float)
    U_new = interpolate_time(U_LL, time)[:,:,:,:].astype(float)
    V_new = interpolate_time(V_LL, time)[:,:,:,:].astype(float)
    DQRCU_new = interpolate_time(DQRCU_LL, time)[:,:,:,:].astype(float)
    DQRLSAN_new = interpolate_time(DQRLSAN_LL, time)[:,:,:,:].astype(float)
    REEVAPCN_new = interpolate_time(REEVAPCN_LL, time)[:,:,:,:].astype(float)
    REEVAPLS_new = interpolate_time(REEVAPLS_LL, time)[:,:,:,:].astype(float)
    CMFMC_new = interpolate_time(CMFMC_LL, time)[:,:,:,:].astype(float)
    PFICU_new = interpolate_time(PFICU_LL, time)[:,:,:,:].astype(float)
    PFILSAN_new = interpolate_time(PFILSAN_LL, time)[:,:,:,:].astype(float)
    PFLCU_new = interpolate_time(PFLCU_LL, time)[:,:,:,:].astype(float)
    PFLLSAN_new = interpolate_time(PFLLSAN_LL, time)[:,:,:,:].astype(float)
    PV_new = interpolate_time(PV_LL, time)[:,:,:,:].astype(float)
    QV_new = interpolate_time(QV_LL, time)[:,:,:,:].astype(float)
    T_new = interpolate_time(T_LL, time)[:,:,:,:].astype(float)

    print(T_new.shape)
    return time,lat_subset,lon_subset,altitule,CLOUD_new,OPTDEPTH_new,QI_new,QL_new,TAUCLI_new,TAUCLW_new,DTRAIN_new,OMEGA_new,RH_new,U_new,V_new,DQRCU_new,DQRLSAN_new,REEVAPCN_new,REEVAPLS_new,CMFMC_new,PFICU_new,PFILSAN_new,PFLCU_new,PFLLSAN_new,PV_new,QV_new,T_new
    
def save_resample_MERRA2(path,outpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    
    time,lat_subset,lon_subset,altitule,CLOUD,OPTDEPTH,QI,QL,TAUCLI,TAUCLW,DTRAIN,OMEGA,RH,U,V,DQRCU,DQRLSAN,REEVAPCN,REEVAPLS,CMFMC,PFICU,PFILSAN,PFLCU,PFLLSAN,PV,QV,T = get_MERRA2_morelayer_var_day(path,year,mon,day)

    var_dict = {
        'CLOUD': CLOUD, 'OPTDEPTH': OPTDEPTH, 'QI': QI, 'QL': QL, 
        'TAUCLI': TAUCLI, 'TAUCLW': TAUCLW, 'DTRAIN': DTRAIN, 'OMEGA': OMEGA, 
        'RH': RH, 'U': U, 'V': V, 'DQRCU': DQRCU, 'DQRLSAN': DQRLSAN, 
        'REEVAPCN': REEVAPCN, 'REEVAPLS': REEVAPLS, 'CMFMC': CMFMC, 'PFICU': PFICU,
        'PFILSAN': PFILSAN, 'PFLCU': PFLCU, 'PFLLSAN': PFLLSAN, 'PV': PV, 
        'QV': QV, 'T': T
    }

    f = nc.Dataset(outpath + f'resample-MERRA2-{c[0]}{c[1]}{c[2]}' + '.nc' , 'w' , format = 'NETCDF4')
    f.title = f'MERRA2_2°*2.5°_0-6km-resample'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    f.createDimension('lon',len(lon_subset))
    f.createDimension('lat',len(lat_subset))
    f.createDimension('altitude', len(altitule[1:24]))
    f.createDimension('time', 24)

    lon = f.createVariable('lon','f4',dimensions='lon')
    lat = f.createVariable('lat','f4',dimensions='lat')
    al = f.createVariable('al','f4',dimensions='altitude')

    lon[:] = lon_subset
    lat[:] = lat_subset
    al[:] = altitule[1:24]

    lon.units = '°'
    lat.units = '°'
    al.units = 'km'
    al.long_name = "Altitude"
    lon.long_name = "Longitude"
    lat.long_name = "Latitude"

    for speciesname in ['CLOUD','OPTDEPTH','QI','QL','TAUCLI','TAUCLW','DTRAIN','OMEGA','RH','U','V','DQRCU','DQRLSAN','REEVAPCN','REEVAPLS','CMFMC','PFICU','PFILSAN','PFLCU','PFLLSAN','PV','QV','T']:
        var_data = var_dict[speciesname]
        nc_var = f.createVariable(f'{speciesname}', 'f4', dimensions=('time','altitude', 'lat', 'lon'))
        nc_var[:] = var_data
    
    f.close()
    print(f"文件保存成功: {outpath}resample-MERRA2-{c[0]}{c[1]}{c[2]}.nc")



if __name__=="__main__":
    path = "/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/"
    CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
    outpath = '/data2/jjxiong/MERRA2_resample_v2/'
    #get_MERRA2_morelayer_var_day(path,2019,1,1,lat_range = (0, 60), lon_range= (70, 150))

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
                    
                    save_resample_MERRA2(path,outpath,year,mon,day,t)
                    print(f"{year}-{mon}-{day}-{t}" + ' be saved')
                except:
                    continue
                   
    print('----------!!!resample completed!!!----------')


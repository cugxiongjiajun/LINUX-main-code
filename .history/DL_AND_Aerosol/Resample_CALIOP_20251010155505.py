# ------------------------------------

# @ project  :calipso_L2_AP_4.51_resample
# @ Author   :JJXiong
# @ Time     :2025/9/24
# @ Email    :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import glob
import numpy as np 
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pyhdf.SD import SD
from scipy.integrate import simpson

# ------------------------------------

def get_v_grid():
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt","r",encoding="gbk") as f:
        data=f.readlines()
    edg=data[::2]
    cen=data[1::2]
    EDG=[]
    CEN=[]
    for i in edg:
        i=i[35:41]
        EDG.append(float(i))
    for i in cen:
        i=i[35:41]
        CEN.append(float(i))
    return np.array(EDG[::-1]),np.array(CEN[::-1])

def read_calipso_l2_day(input_filename,year,mon,day,t='*'):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    filelist = glob.glob(input_filename + f"CAL_LID_L2_05kmAPro-Standard-V4-51.{c[0]}-{c[1]}-{c[2]}*{t}_Subset.hdf")
    lon=np.array([])
    lat=np.array([])
    time=np.array([])
    dn=np.array([])
    surface_altitude=np.array([])
    T=None
    EC=None
    ECU=None
    EQF=None
    AVD=None
    CAD=None
    CF=None
    for filename in filelist:
        data=SD(filename)
        lon=np.hstack((lon,np.array(data.select("Longitude").get())[:,1]))
        lat = np.hstack((lat, np.array(data.select("Latitude").get())[:,1]))
        time = np.hstack((time, np.array(data.select("Profile_Time").get())[:,1]))
        surface_altitude=np.hstack((surface_altitude, np.array(data.select("Surface_Elevation_Statistics").get())[:,2]))

        if CF is None:
            CF=np.array(data.select("Cloud_Layer_Fraction").get())
        else:
            CF = np.vstack((CF, np.array(data.select("Cloud_Layer_Fraction").get())))
        if EC is None:
            EC=np.array(data.select("Extinction_Coefficient_532").get())
        else:
            EC = np.vstack((EC, np.array(data.select("Extinction_Coefficient_532").get())))
        if ECU is None:
            ECU=np.array(data.select("Extinction_Coefficient_Uncertainty_532").get())
        else:
            ECU = np.vstack((ECU, np.array(data.select("Extinction_Coefficient_Uncertainty_532").get())))
        if EQF is None:
            EQF=np.array(data.select("Extinction_QC_Flag_532").get()[:,:,0])
        else:
            EQF = np.vstack((EQF, np.array(data.select("Extinction_QC_Flag_532").get()[:,:,0])))
        if AVD is None:
             AVD=np.array(data.select("Atmospheric_Volume_Description").get()[:,:,0])
        else:
             AVD = np.vstack((AVD, np.array(data.select("Atmospheric_Volume_Description").get()[:,:,0])))
        if CAD is None:
            CAD=np.array(data.select("CAD_Score").get()[:,:,0])
        else:
            CAD = np.vstack((CAD, np.array(data.select("CAD_Score").get()[:,:,0])))
        if T is None:
            T=np.array(data.select("Temperature").get())
        else:
            T = np.vstack((T, np.array(data.select("Temperature").get())))
    
    time_hours = np.array([to_nearest_hour(t) for t in convert_netcdf_time_to_utc(time)])
    return lon,lat,time_hours,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T

def get_bin(n):
    sbin = str(bin(n))[2:]
    res = sbin.zfill(16)
    return res

def quality_control(lon, lat, time, EC, ECU, EQF, AVD, CAD, CF, surface_altitude, T,  sat_altitude, range1=[70, 150, 0, 60]):
    """
    改进的质量控制函数
    """
    # 初始化输出数组
    EC_QC_list = []  # 临时存储有效剖面的EC数据
    time_QC_list = []  # 临时存储有效剖面的时间
    lon_QC_list = []  # 临时存储有效剖面的经度
    lat_QC_list = []  # 临时存储有效剖面的纬度
    elevation_QC_list = []
    
    sat_point = EC.shape[0]
    sat_level = EC.shape[1]
    
    # 创建EC的副本，避免修改原始数据
    EC_processed = EC.copy()
    
    for x in range(sat_point):
        # 空间范围筛选
        if lon[x] < range1[0] or lon[x] > range1[1] or lat[x] < range1[2] or lat[x] > range1[3]:
            continue
        
        CF_QC = 0
        ECU_QC = 0
        profile_has_valid_data = False  # 标记该剖面是否有有效数据
        
        # 为当前剖面创建一个数组，初始化为NaN
        profile_ec = np.full(sat_level, np.nan)
        profile_elevation = np.full(sat_level, np.nan)

        
        for y in range(190, sat_level):
            avd = get_bin(AVD[x, y])
            elevation = sat_altitude[y] - surface_altitude[x]
            
            if CF_QC == 1:
                continue
            if CF[x, y] > 28:
                CF_QC = 1
                continue
            if ECU_QC == 1:
                continue
            if ECU[x, y] == 99.9:
                ECU_QC = 1
                continue
            
            # 初始化当前层的EC值
            current_ec = EC_processed[x, y]
            
            if avd[-3:] == '011':
                if (avd[-12:-9] != '010') and (avd[-12:-9] != '011') and ((avd[-12:-9] != '101')) and ((avd[-12:-9] != '111')) and ((avd[-12:-9] != '110')):
                    current_ec = 0
                
                if (CAD[x, y] < -100) or (CAD[x, y] > -20):
                    continue
                if (EQF[x, y] != 0) and (EQF[x, y] != 1) and (EQF[x, y] != 18) and (EQF[x, y] != 16):
                    continue
                
                if y == sat_level - 1:
                    avd_t = get_bin(AVD[x, y - 1])
                    if sat_altitude[y] > 4 and (
                    (avd_t[-3:] == "010" and T[x, y - 1] and (avd_t[-7:-5] == "11" or avd_t[-7:-5] == "01"))):
                        continue
                    if ((avd_t[-3:] == "010" and (
                            avd_t[-12:-9] == "001" or avd_t[-12:-9] == "101" or avd_t[-12:-9] == "111"))):
                        continue
                
                avd_t = get_bin(AVD[x, y - 1])
                avd_b = get_bin(AVD[x, y + 1])
                if sat_altitude[y] > 4.0 and ((avd_t[-3:] == "010" and T[x, y - 1] and (
                        avd_t[-7:-5] == "11" or avd_t[-7:-5] == "01")) or (avd_b[-3:] == "010" and T[
                    x, y + 1] and (avd_b[-7:-5] == "11" or avd_b[-7:-5] == "01"))):
                    continue
                if ((avd_t[-3:] == "010" and (
                        avd_t[-12:-9] == "001" or avd_t[-12:-9] == "101" or avd_t[-12:-9] == "111")) or (
                        avd_b[-3:] == "010" and (
                        avd_b[-12:-9] == "001" or avd_b[-12:-9] == "101" or avd_b[-12:-9] == "111"))):
                    continue
                
                avd_l = get_bin(AVD[x - 1, y])
                if x + 1 < AVD.shape[0]:
                    avd_r = get_bin(AVD[x + 1, y])
                else:
                    avd_r = '011'
                if avd[-16:-13] == '101':
                    if (avd_l[-3:] != '011') and (avd_r[-3:] != '011'):
                        continue

            elif avd[-3:] == '001':
                if elevation >= 0.25:
                    current_ec = 0
                else:
                    continue
            else:
                continue

            # 最终的质量控制条件
            if current_ec > 2 or current_ec < 0:
                continue
            
            # 如果通过了所有质量控制，标记为有效数据点
            profile_ec[y] = current_ec
            profile_elevation[y] = elevation
            profile_has_valid_data = True
        
        # 如果该剖面有至少一个有效数据点，则保留整个剖面
        if profile_has_valid_data:
            EC_QC_list.append(profile_ec)
            time_QC_list.append(time[x])  
            lon_QC_list.append(lon[x])
            lat_QC_list.append(lat[x])
            elevation_QC_list.append(profile_elevation)
    
    # 转换为numpy数组
    if EC_QC_list:  # 如果有有效数据
        EC_QC = np.array(EC_QC_list)
        time_QC = np.array(time_QC_list)
        lon_QC = np.array(lon_QC_list)
        lat_QC = np.array(lat_QC_list)
        elevation_QC = np.array(elevation_QC_list)
        
    else:  # 如果没有有效数据，返回空数组
        EC_QC = np.empty((0, sat_level))
        time_QC = np.empty(0)
        lon_QC = np.empty(0)
        lat_QC = np.empty(0)
        elevation_QC = np.empty((0, sat_level))
        
    #print(EC_QC.shape)
    return EC_QC, time_QC, lon_QC, lat_QC,elevation_QC

def convert_netcdf_time_to_utc(profile_time):
    import astropy.time as time
    reference_tai_jd = 2448988.5
    tai_jd = reference_tai_jd + (profile_time / 86400.0)
    t_tai = time.Time(tai_jd, format='jd', scale='tai')
    t_utc = t_tai.utc
    utc_str = t_utc.iso
    return utc_str      

def to_nearest_hour(time_str):
    """
    修复版本：正确解析包含秒的时间字符串
    """
    # 解析包含秒的时间格式
    dt = datetime.strptime(time_str, '%Y-%m-%d %H:%M:%S.%f')
    
    hour, minute = dt.hour, dt.minute
    # 你的原始逻辑：分钟≥30就进1小时
    return hour + 1 if minute >= 30 else hour

def reshape_EC_to_hourly(EC, time, hours=24):
    """
    将EC数据按小时重新组织为24小时分布
    
    参数:
    EC: 原始EC数据, 形状 (n_profiles, 399)
    time: 时间数据, 形状 (n_profiles,), 表示离当天00时的小时数
    hours: 小时数, 默认为24
    
    返回:
    EC_hourly: 按小时组织的EC数据, 形状 (hours, max_profiles_per_hour, 399)
    """
    # 将时间离散化为整点小时
    hour_indices = np.floor(time).astype(int)
    
    # 找出每个小时有多少个剖面
    profiles_per_hour = []
    for hour in range(hours):
        mask = hour_indices == hour
        profiles_per_hour.append(np.sum(mask))
    
    max_profiles = max(profiles_per_hour)
    
    # 创建结果数组，用nan填充
    EC_hourly = np.full((hours, max_profiles, EC.shape[1]), np.nan)
    
    # 将数据填充到对应的小时段
    for hour in range(hours):
        mask = hour_indices == hour
        hour_profiles = EC[mask]
        
        if len(hour_profiles) > 0:
            EC_hourly[hour, :len(hour_profiles), :] = hour_profiles
    
    return EC_hourly

def reshape_var_to_hourly(var, time, hours=24):
    """
    将一维变量按小时重新组织为24小时分布
    
    参数:
    var: 原始变量数据, 形状 (n_profiles,)
    time: 时间数据, 形状 (n_profiles,), 表示离当天00时的小时数
    hours: 小时数, 默认为24
    
    返回:
    var_hourly: 按小时组织的变量数据, 形状 (hours, max_profiles_per_hour)
    """
    # 将时间离散化为整点小时
    hour_indices = np.floor(time).astype(int)
    
    # 找出每个小时有多少个剖面
    profiles_per_hour = []
    for hour in range(hours):
        mask = hour_indices == hour
        profiles_per_hour.append(np.sum(mask))
    
    max_profiles = max(profiles_per_hour)
    
    # 创建结果数组，用nan填充
    var_hourly = np.full((hours, max_profiles), np.nan)
    
    # 将数据填充到对应的小时段
    for hour in range(hours):
        mask = hour_indices == hour
        hour_data = var[mask]
        
        if len(hour_data) > 0:
            var_hourly[hour, :len(hour_data)] = hour_data
    
    return var_hourly

def resample_EC_by_elevation_vectorized(EC_hourly, elevation_hourly, edg, cen):
    """
    向量化版本的高度层重采样
    """
    n_hours, n_profiles, n_altitudes = EC_hourly.shape
    n_layers = len(cen)
    
    # 初始化结果数组
    EC_resampled = np.full((n_hours, n_profiles, n_layers), np.nan)
    
    # 将edg扩展到与elevation_hourly相同的形状进行比较
    edg_lower = edg[:-1].reshape(1, 1, 1, -1)  # (1, 1, 1, 47)
    edg_upper = edg[1:].reshape(1, 1, 1, -1)   # (1, 1, 1, 47)
    
    elev_expanded = elevation_hourly[:, :, :, np.newaxis]  # (24, 1288, 399, 1)
    
    # 创建掩码：确定每个数据点属于哪个高度层
    mask = (elev_expanded >= edg_lower) & (elev_expanded < edg_upper)  # (24, 1288, 399, 47)
    
    # 对每个高度层计算平均值
    for layer in range(n_layers):
        layer_mask = mask[:, :, :, layer]  # (24, 1288, 399)
        
        # 对每个剖面计算该层的平均值
        for hour in range(n_hours):
            for profile in range(n_profiles):
                profile_EC = EC_hourly[hour, profile, :]
                profile_mask = layer_mask[hour, profile, :]
                
                if np.any(profile_mask):
                    valid_EC = profile_EC[profile_mask]
                    valid_EC = valid_EC[~np.isnan(valid_EC)]
                    if len(valid_EC) > 0:
                        EC_resampled[hour, profile, layer] = np.mean(valid_EC)
    
    return EC_resampled

def resample_ec(EC, lon, lat, lon_range=(68.75, 151.25), lat_range=(-1, 61)):
    #print(f"Input time shape: {time.shape}")
    lon_min, lon_max = lon_range[0], lon_range[1]
    lat_min, lat_max = lat_range[0], lat_range[1]
    
    # 创建网格边界
    lon_bins = np.arange(lon_min, lon_max + 2.5, 2.5)
    lat_bins = np.arange(lat_min, lat_max + 2, 2)
    
    # 创建网格中心点（用于数据插值）
    lon_centers = (lon_bins[:-1] + lon_bins[1:]) / 2
    lat_centers = (lat_bins[:-1] + lat_bins[1:]) / 2
    grid_lon_center, grid_lat_center = np.meshgrid(lon_centers, lat_centers)
    
    # 创建完整网格（用于坐标输出）
    grid_lon_full, grid_lat_full = np.meshgrid(lon_bins, lat_bins)
    
    nx, ny = len(lon_bins) - 1, len(lat_bins) - 1

    EC_new = np.full((24,nx,ny,EC.shape[2]), np.nan)

    for hour in range(24):
        # 计算网格计数
        grid_count, _, _ = np.histogram2d(lon[hour,:], lat[hour,:], bins=[lon_bins, lat_bins])
    
        # 初始化结果数组
        n_features = EC.shape[2]
        grid_avg_3d = np.full((nx, ny, n_features), np.nan)
    
        # 对每个特征进行网格化
        for i in range(n_features):
            grid_sum, _, _ = np.histogram2d(
                lon[hour,:], lat[hour,:], bins=[lon_bins, lat_bins], weights=EC[hour, :, i]
            )
        
            # 计算平均值，避免除零
            with np.errstate(divide='ignore', invalid='ignore'):
                grid_avg = np.where(grid_count > 0, grid_sum / grid_count, np.nan)
            grid_avg_3d[:, :, i] = grid_avg  
        
        EC_new[hour,:,:,:] = grid_avg_3d
    
    return grid_lon_center.T, grid_lat_center.T, EC_new

def save_model(input_filename, year, mon, day , out_filename):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T = read_calipso_l2_day(input_filename,year,mon,day,t)
    EC_QC,time_QC,lon_QC,lat_QC,elevation_QC = quality_control(lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,sat_altitude)
    EC_hourly = reshape_EC_to_hourly(EC_QC, time_QC)
    lon_hourly = reshape_var_to_hourly(lon_QC, time_QC)
    lat_hourly = reshape_var_to_hourly(lat_QC, time_QC)
    elevation_hourly = reshape_EC_to_hourly(elevation_QC, time_QC)
    edg, cen = get_v_grid()
    EC_V = resample_EC_by_elevation_vectorized(EC_hourly, elevation_hourly, edg, cen)
    lon_new,lat_new,ec_new = resample_ec(EC_V,lon_hourly,lat_hourly,lon_range=(68.75, 151.25), lat_range=(-1, 61))

    newfile = nc.Dataset(out_filename + f'resample-caliop-{c[0]}{c[1]}{c[2]}' + '.nc', 'w', format='NETCDF4')
    newfile.title = f'CALIOP-EC-{c[0]}{c[1]}{c[2]}'
    newfile.Contact = '2361657963@qq.com'
    newfile.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    newfile.createDimension('lon', lon_new.shape[0])
    newfile.createDimension('lat', lon_new.shape[1])
    newfile.createDimension('altitude', ec_new.shape[3])
    newfile.createDimension('time', ec_new.shape[0])

    lon_var = newfile.createVariable('lon', 'f4', ('lon','lat'))
    lat_var = newfile.createVariable('lat', 'f4', ('lon','lat'))
    EC_var = newfile.createVariable('EC', 'f4', ('time','lon','lat','altitude'))
    hour_var = newfile.createVariable('Hour', 'f4', ('lon','lat'))
    al_var = newfile.createVariable('al', 'f4', ("altitude",))

    lon_var.units = '°'
    lat_var.units = '°'
    EC_var.units = 'km-1'
    hour_var.units = 'h'
    al_var.units = 'km'

    lon_var.long_name = "Longitude"
    lat_var.long_name = "Latitude"
    EC_var.long_name = 'Extinction Coefficient'
    hour_var.long_name = 'UTC 00:00 - Hour'
    al_var.long_name = "Altitude"

    lon_var[:] = lon_new.astype(np.float32)
    lat_var[:] = lat_new.astype(np.float32)
    EC_var[:] = ec_new.astype(np.float32)
    hour_var[:,:] = hour_new.astype(str)
    al_var[:] = al_new.astype(np.float32)

    newfile.close()


if __name__=="__main__":
    sat_altitude=np.array(pd.read_csv("/home/jjxiong/code/CALIPSO/calipso_l2_altitude.csv")["altitude"])
    input_filename = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60/'
    lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T = read_calipso_l2_day(input_filename,2019,1,1,t='*')
    
    
    EC_QC,time_QC,lon_QC,lat_QC,elevation_QC = quality_control(lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,sat_altitude)


    EC_hourly = reshape_EC_to_hourly(EC_QC, time_QC)
    lon_hourly = reshape_var_to_hourly(lon_QC, time_QC)
    lat_hourly = reshape_var_to_hourly(lat_QC, time_QC)
    elevation_hourly = reshape_EC_to_hourly(elevation_QC, time_QC)

    edg, cen = get_v_grid()

    EC_V = resample_EC_by_elevation_vectorized(EC_hourly, elevation_hourly, edg, cen)

    lon_new,lat_new,ec_new = resample_ec( EC_V,lon_hourly,lat_hourly,lon_range=(68.75, 151.25), lat_range=(-1, 61))



    
    
    



    #input_filename = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60/'
    #out_filename = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
##
    #for t in ['D','N']:#'D'
    #    for year in [2018,2019]:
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
    #                    save_model(input_filename,year,mon,day,t,out_filename)
    #                    print(f"{year}-{mon}-{day}-{t}" + ' be saved')
    #                except:
    #                    continue
    #               
    #print('----------!!!resample completed!!!----------')
    
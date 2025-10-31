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

def read_calipso_l2_day(year,mon,day,t='*'):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    filelist = glob.glob(f"/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60/CAL_LID_L2_05kmAPro-Standard-V4-51.{c[0]}-{c[1]}-{c[2]}*{t}_Subset.hdf")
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
        dn = np.hstack((dn, np.array(data.select("Day_Night_Flag").get())[:,0]))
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
        
    
    return lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,dn

def get_bin(n):
    sbin = str(bin(n))[2:]
    res = sbin.zfill(16)
    return res

def quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,dn,sat_altitude,range1=[70,150,0,60]):
    EC_QC = []
    time_QC = []
    lon_QC = []
    lat_QC = []
    dn_QC = []
    sat_point=EC.shape[0]
    sat_level=EC.shape[1]
    for x in range(sat_point):
        if lon[x]<range1[0]:
            continue
        if lon[x]>range1[1]:
            continue
        if lat[x]<range1[2]:
            continue
        if lat[x]>range1[3]:
            continue
    
        CF_QC=0
        ECU_QC=0

        for y in range(190,sat_level):
            avd=get_bin(AVD[x,y])
            elevation=sat_altitude[y]-surface_altitude[x]
            if CF_QC==1:
                continue
            if CF[x,y]>28:
                CF_QC=1
                continue
            if ECU_QC==1:
                continue
            if ECU[x,y]==99.9:
                ECU_QC=1
                continue
            if avd[-3:]=='011':
                if (avd[-12:-9]!='010') and (avd[-12:-9]!='011') and ((avd[-12:-9]!='101')) and ((avd[-12:-9]!='111'))and ((avd[-12:-9]!='110')):
                    EC[x,y]=0
                if (CAD[x,y]<-100) or (CAD[x,y]>-20):
                    continue
                if (EQF[x,y]!=0) and (EQF[x,y]!=1) and (EQF[x,y]!=18) and (EQF[x,y]!=16):
                    continue
                #if (avd[-12:-9]!='010') and (avd[-12:-9]!='110') and (avd[-12:-9]!='101') :
                #    EC[x,y]=0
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
                                                  avd_b[-12:-9] == "001" or avd_b[-12:-9] == "101" or avd_b[
                                                                                                      -12:-9] == "111"))):
                    continue
                
                avd_l = get_bin(AVD[x - 1, y])
                avd_r = get_bin(AVD[x + 1, y])
                if avd[-16:-13]=='101':
                    if (avd_l[-3:]!='011') and (avd_r[-3:]!='011'):
                        continue     

            elif avd[-3:]=='001':
                if elevation>=0.25:
                    EC[x,y]=0
                else:
                    continue
            else:
                continue

            if EC[x,y]>2:
                continue
            if EC[x,y]<0:
                continue

            
            
        

    return EC_QC,time_QC,lon_QC,lat_QC,dn_QC



def quality_control_1(lon, lat, EC, ECU, EQF, AVD, CAD, CF, surface_altitude, T, dn, sat_altitude, range1=[70, 150, 0, 60]):
    """
    改进的质量控制函数
    """
    # 初始化输出数组
    EC_QC_list = []  # 临时存储有效剖面的EC数据
    time_QC_list = []  # 临时存储有效剖面的时间
    lon_QC_list = []  # 临时存储有效剖面的经度
    lat_QC_list = []  # 临时存储有效剖面的纬度
    dn_QC_list = []  # 临时存储有效剖面的dn
    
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
                avd_r = get_bin(AVD[x + 1, y])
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
            profile_has_valid_data = True
        
        # 如果该剖面有至少一个有效数据点，则保留整个剖面
        if profile_has_valid_data:
            EC_QC_list.append(profile_ec)
            time_QC_list.append(time[x])  
            lon_QC_list.append(lon[x])
            lat_QC_list.append(lat[x])
            dn_QC_list.append(dn[x])
    
    # 转换为numpy数组
    if EC_QC_list:  # 如果有有效数据
        EC_QC = np.array(EC_QC_list)
        time_QC = np.array(time_QC_list)
        lon_QC = np.array(lon_QC_list)
        lat_QC = np.array(lat_QC_list)
        dn_QC = np.array(dn_QC_list)
    else:  # 如果没有有效数据，返回空数组
        EC_QC = np.empty((0, sat_level))
        time_QC = np.empty(0)
        lon_QC = np.empty(0)
        lat_QC = np.empty(0)
        dn_QC = np.empty(0)
    
    #print(EC_QC.shape)
    return EC_QC[:,-7:-(108+1):-1], time_QC, lon_QC, lat_QC, dn_QC

def convert_netcdf_time_to_utc(time):
    """安全转换NetCDF时间到UTC datetime"""
    try:
        # 获取时间单位和日历信息
        units = time.units if hasattr(time, 'units') else 'days since 1993-01-01'
        calendar = getattr(time, 'calendar', 'standard')
        
        # 检查时间值范围
        time_values = time[:]
        print(f"时间单位: {units}")
        print(f"时间值范围: {time_values.min()} 到 {time_values.max()}")
        print(f"时间值数据类型: {time_values.dtype}")
        
        # 如果时间值过大，尝试重新基准化
        if np.abs(time_values).max() > 1e15:  # 数值过大
            print("检测到异常大的时间值，尝试重新基准化...")
            
            # 方法1: 转换为相对较小的时间基准
            new_units = 'days since 2000-01-01'
            base_time = nc.num2date(0, units=units, calendar=calendar)
            time_values = nc.date2num(base_time, units=new_units, calendar=calendar)
            units = new_units
            
        # 分批处理大数组
        datetime_objects = []
        chunk_size = 1000  # 分批处理避免内存问题
        
        for i in range(0, len(time_values), chunk_size):
            chunk = time_values[i:i+chunk_size]
            datetime_chunk = nc.num2date(chunk, units=units, calendar=calendar)
            datetime_objects.extend(datetime_chunk)
            
        return np.array(datetime_objects)
        

def to_nearest_hour(time_str):
    dt = datetime.strptime(time_str, '%Y-%m-%d %H:%M')
    hour, minute = dt.hour, dt.minute
    return hour + 1 if minute >= 30 else hour

def resample_ec(EC,lon,lat,time,lon_range=(70, 150), lat_range=(0, 60)):
    print(time.shape)
    selected_times = convert_netcdf_time_to_utc(time)
    lon_min, lon_max = lon_range[0], lon_range[1]
    lat_min, lat_max = lat_range[0], lat_range[1]
    lon_bins = np.arange(lon_min, lon_max + 2.5, 2.5)
    lat_bins = np.arange(lat_min, lat_max + 2, 2)
    grid_lon2d, grid_lat2d = np.meshgrid(lon_bins, lat_bins)
    
    grid_count, _, _ = np.histogram2d(
        lon, lat, 
        bins=[lon_bins, lat_bins]
    )
    
    grid_sum_3d = np.zeros((len(lon_bins)-1, len(lat_bins)-1, EC.shape[1]))
    grid_avg_3d = np.full((len(lon_bins)-1, len(lat_bins)-1, EC.shape[1]), np.nan)
    for i in range(EC.shape[1]):
        # 计算当前特征的网格和
        grid_sum_3d[:, :, i], _, _ = np.histogram2d(
            lon, lat,
            bins=[lon_bins, lat_bins],
            weights=EC[:, i] 
        )
        
        # 计算当前特征的网格平均值
        grid_avg_3d[:, :, i] = np.divide(
            grid_sum_3d[:, :, i],
            grid_count,
            out=np.full_like(grid_count, np.nan),
            where=grid_count > 0
        )

    print(grid_sum_3d.shape)

    nearest_hours = np.array([to_nearest_hour(t) for t in selected_times])
    print(selected_times.shape,nearest_hours.shape)
    print(selected_times[1],nearest_hours[1])
    print(np.unique(selected_times),np.unique(nearest_hours))

    

if __name__=="__main__":
    sat_altitude=np.array(pd.read_csv("/home/jjxiong/code/CALIPSO/calipso_l2_altitude.csv")["altitude"])
    lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,dn = read_calipso_l2_day(2019,1,1,t='*')
    EC_QC,time_QC,lon_QC,lat_QC,dn_QC = quality_control_1(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,dn,sat_altitude)
    
    resample_ec( EC_QC,lon_QC,lat_QC,time_QC,lon_range=(70, 150), lat_range=(0, 60))

    print(np.unique(EC_QC))
    #print(sat_altitude[-7:-(108+1):-1])
    
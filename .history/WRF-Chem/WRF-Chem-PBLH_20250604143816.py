# ------------------------------------

# @ project     :WRF-Chem-PBLH
# @ Author      :JJXiong
# @ EndTime     :2024/6/7
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES

# ------------------------------------

def read_PBL_day(inputpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inputpath + filename, "r")
    pblh = to_np(getvar(data,"PBLH",timeidx=ALL_TIMES, method="cat"))#[13:24,:,:]
    swdown = to_np(getvar(data,"SWDOWN",timeidx=ALL_TIMES, method="cat"))#[13:24,:,:]
    hfx = to_np(getvar(data,"HFX",timeidx=ALL_TIMES, method="cat"))#[13:24,:,:]
    hgt = to_np(getvar(data,"HGT",timeidx=ALL_TIMES, method="cat"))
    t2 = to_np(getvar(data,"T2",timeidx=ALL_TIMES, method="cat")) - 273.15
    dry_de_v = to_np(getvar(data,"DRYDEPVEL",timeidx=ALL_TIMES, method="cat"))
    pblh = np.array(np.nanmean(pblh,axis=0))
    swdown = np.array(np.nanmean(swdown,axis=0))
    hfx = np.array(np.nanmean(hfx,axis=0))
    hgt = np.array(np.nanmean(hgt,axis=0))
    t2 = np.array(np.nanmean(t2,axis=0))
    dry_de_v = np.array(np.nanmean(dry_de_v,axis=0))

    return pblh,hgt,t2,dry_de_v,swdown,hfx

def read_PBL_mon(inputpath,year,mon):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    PBLH_mon = []
    HGT_mon = []
    T2_mon = []
    DRY_DE_V_mon = []
    SWDOWN_mon = []
    HFX_mon = []
    for day in range(2,31):
        PBLH_day,HGT_day,T2_day,DRY_DE_V_day,SWDOWN_day,HFX_day = read_PBL_day(inputpath,year,mon,day)
        PBLH_day_mean = np.mean(PBLH_day)
        HGT_day_mean = np.mean(HGT_day)
        T2_day_mean = np.mean(T2_day)
        DRY_DE_V_day_mean = np.mean(DRY_DE_V_day)
        SWDOWN_day_mean = np.mean(SWDOWN_day)
        HFX_day_mean = np.mean(HFX_day)

        PBLH_mon.append(PBLH_day_mean)
        HGT_mon.append(HGT_day_mean)
        T2_mon.append(T2_day_mean)
        DRY_DE_V_mon.append(DRY_DE_V_day_mean)
        SWDOWN_mon.append(SWDOWN_day_mean)
        HFX_mon.append(HFX_day_mean)
        
        
        
    PBLH_mon_mean = np.nanmean(PBLH_mon)
    HGT_mon_mean = np.nanmean(HGT_mon)
    T2_mon_mean = np.nanmean(T2_mon)
    DRY_DE_V_mon = np.nanmean(DRY_DE_V_mon)
    SWDOWN_mon_mean = np.nanmean(SWDOWN_mon)
    HFX_mon_mean = np.nanmean(HFX_mon)

    return PBLH_mon_mean,HGT_mon_mean,T2_mon_mean, DRY_DE_V_mon,SWDOWN_mon_mean,HFX_mon_mean

def PBLH_TIME(inputpath,year,mon):
    PBLH_TMP=[]
    for day in range(2,31):
        time = f"{year}-{mon}-{day}"
        date = datetime.strptime(time, "%Y-%m-%d").date()
        b = str(date)
        c = b.split('-')
        filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
        data = nc.Dataset(inputpath + filename, "r")
        pblh = to_np(getvar(data,"PBLH",timeidx=ALL_TIMES, method="cat"))#[13:24,:,:]
        pblh = np.array(np.nanmean(pblh,axis=(1,2)))
        PBLH_TMP.append(pblh)
    PBLH_2D = np.stack(PBLH_TMP)
    PBLH_TIME_MON = np.mean(PBLH_2D, axis=0)
    print(PBLH_TIME_MON.shape)
    return PBLH_TIME_MON
    
def figure(PBLH1,PBLH2,PBLH3,PBLH4):
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from datetime import datetime, timedelta

    start_time = datetime(2017, 7, 1, 20)  # 任意日期，时间设为08:00
    time_points = [start_time + timedelta(hours=i) for i in range(24)]
    # 2. 创建图形
    plt.figure(figsize=(12, 6))  # 设置图形大小

    # 3. 绘制边界层高度随时间变化
    plt.plot(time_points, PBLH4, 
               linewidth=2,label='ERA5',color='red', markersize=8)
    plt.plot(time_points, PBLH1, 
               linewidth=2,label='CONTROL(YSU)'plt.plot(time_points, PBLH4, 
               linewidth=2,label='ERA5', markersize=8), markersize=8)
    plt.plot(time_points, PBLH2, 
               linewidth=2,label='ACM2', markersize=8)
    plt.plot(time_points, PBLH3, 
               linewidth=2,label='MYNN2', markersize=8)
    

    # 4. 设置坐标轴标签和标题
    plt.xlabel('TIME (UTC+8:00:00)', fontsize=12)
    plt.ylabel('PBLH [m]', fontsize=12)
    #plt.title('边界层高度日内变化', fontsize=14)

    # 5. 设置横坐标格式（每2小时一个刻度）
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    plt.gca().xaxis.set_major_locator(mdates.HourLocator(interval=2))
    plt.gcf().autofmt_xdate()  # 自动旋转日期标签
    plt.ylim()  
    plt.legend(fontsize=16)
    plt.show()

def choose_ll(data, lon, lat):
    lat_min, lat_max = 36, 41
    lon_min, lon_max = 114, 119

    # 确保 lat 和 lon 是单调的，并获取索引
    lat_indices = np.where((lat >= lat_min) & (lat <= lat_max))[0]
    lon_indices = np.where((lon >= lon_min) & (lon <= lon_max))[0]

    # 如果 lat 是降序排列，需要反转索引
    if lat[0] > lat[-1]:
        lat_indices = lat_indices[::-1]  # 反转索引顺序

    # 使用高级索引提取数据
    selected_data = data[:, lat_indices[:, None], lon_indices]  # 或者 data[:, np.ix_(lat_indices, lon_indices)]

    return selected_data


def ERA5_pblh():
    data = nc.Dataset('/data3/jjxiong/ERA5/BLH/e5.oper.an.sfc.128_159_blh.ll025sc.2017070100_2017073123.nc')
    lon = data['longitude'][:]
    lat = data['latitude'][:]
    time = data['utc_date'][36:708]
    BLH = data['BLH'][36:708,:,:]
    print(time,BLH.shape)
    BLH_ll = np.nanmean(choose_ll(BLH,lon,lat),axis=(1,2))
    BLH_hourly = np.nanmean(BLH_ll.reshape(28,24),axis=0)
    return BLH_hourly


if __name__=="__main__":
    input_path = '/data3/jjxiong/WRF-Chem/WRF-3.9/run-38/'
    year = 2017
    mon = 7
    #PBLH_mean,HGT_mean,T2_mean,DRY_DE_V_mean,SWDOWN_mean,HFX_mean = read_PBL_mon(input_path,year,mon)
    
    #print(PBLH_mean)
    #print(SWDOWN_mean)
    #print(HFX_mean)
    #print(HGT_mean)
    #print(T2_mean)
    #print(DRY_DE_V_mean)
    input_path1 = '/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/'
    PBLH_YSU = PBLH_TIME(input_path1,year,mon)
    input_path1 = '/data3/jjxiong/WRF-Chem/WRF-3.9/run-36/'
    PBLH_ACM2 = PBLH_TIME(input_path1,year,mon)
    input_path1 = '/data3/jjxiong/WRF-Chem/WRF-3.9/run-38/'
    PBLH_MYNN2 = PBLH_TIME(input_path1,year,mon)

    PBLH_ERA5 = ERA5_pblh()
    
    figure(PBLH_YSU,PBLH_ACM2,PBLH_MYNN2,PBLH_ERA5)
    
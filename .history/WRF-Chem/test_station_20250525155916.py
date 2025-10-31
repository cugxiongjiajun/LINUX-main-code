# ------------------------------------

# @ project     :WRF-Chem-EC
# @ Author      :JJXiong
# @ EndTime     :2025/5/23
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
import pandas as pd
from scipy.integrate import simps
from pathlib import Path
from scipy import stats

# ------------------------------------

def read_WF_data(inpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inpath + filename, "r")
    PM25 = to_np(getvar(data,"PM2_5_DRY",timeidx=ALL_TIMES, method="cat"))
    PM10 = to_np(getvar(data,"PM10",timeidx=ALL_TIMES, method="cat"))
    height_agl = to_np(getvar(data, "height_agl"))
    lat = to_np(getvar(data, "lat"))
    lon = to_np(getvar(data, "lon")) 
    HGT = to_np(getvar(data,"HGT"))
    z = to_np(getvar(data,'z'))

    return PM25,PM10,height_agl/1000,lat,lon

def read_station_data(code):
    station_path = rf'/data3/jjxiong/station/NCP_2017_7/{code}.csv'
    station_df = pd.read_csv(station_path)
    lon = station_df['lon'][0]
    lat = station_df['lat'][0]
    pm10_station = station_df['PM10']
    pm25_station = station_df['PM2.5']
    time = station_df['time']
    time = pd.to_datetime(time)
    return lon,lat,time,pm10_station,pm25_station

def find_closest_index(lon_station, lat_station, lon_wrf, lat_wrf):
    # 将目标经纬度转换为弧度
    lat_target = np.radians(lat_station)
    lon_target = np.radians(lon_station)
    
    # 将网格的经纬度数组转换为弧度
    lat = np.radians(lat_wrf)
    lon = np.radians(lon_wrf)
    
    # 计算经纬度差值
    dlon = lon - lon_target
    dlat = lat - lat_target
    
    # 应用Haversine公式计算距离
    a = np.sin(dlat/2)**2 + np.cos(lat_target) * np.cos(lat) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    distance = 6371 * c  # 地球半径6371公里，结果单位为公里
    
    # 找到最小距离的索引
    min_index = np.argmin(distance)
    i, j = np.unravel_index(min_index, distance.shape)
    
    return (i, j)

def resample_wrf_data(input_path,year,mon,indexing):    
    pm25_wrf_re = []
    pm10_wrf_re = []
    for day in range(2,31):
        pm25_wrf,pm10_wrf,AGL,lat_wrf,lon_wrf = read_WF_data(input_path,year,mon,day)
        for hour in range(0,24):
            pm25_wrf_re.append(pm25_wrf[hour,0,indexing[0],indexing[1]])
            pm10_wrf_re.append(pm10_wrf[hour,0,indexing[0],indexing[1]])
    
    return np.array(pm25_wrf_re),np.array(pm10_wrf_re)

def pm_scatter_total(input_path,year,mon):
    pm25_wrf,pm10_wrf,AGL,lat_wrf,lon_wrf = read_WF_data(input_path,year,mon,3)
    folder = Path('/data3/jjxiong/station/NCP_2017_7/')  # 替换为你的文件夹路径
    code = [f.stem for f in folder.glob('*.csv')]  
    pm25_station_total = []
    pm10_station_total = []
    pm25_wrf_total = []
    pm10_wrf_total = []
    for station_id in code:
        lon_station,lat_station,time,pm10_station,pm25_station = read_station_data(station_id)
        pm10_station = pm10_station[24:720]
        pm25_station = pm25_station[24:720]
        indexing = find_closest_index(lon_station, lat_station, lon_wrf, lat_wrf)
        pm25_wrf,pm10_wrf = resample_wrf_data(input_path,year,mon,indexing)
        pm25_station_total.append(pm25_station)
        pm10_station_total.append(pm10_station)
        pm25_wrf_total.append(pm25_wrf)
        pm10_wrf_total.append(pm10_wrf)

    pm25_station_total = np.concatenate(pm25_station_total)
    pm10_station_total= np.concatenate(pm10_station_total)
    pm25_wrf_total= np.concatenate(pm25_wrf_total)
    pm10_wrf_total= np.concatenate(pm10_wrf_total)
    print(pm25_station_total.shape)
    
    mask = ~np.isnan(pm25_station_total)
    filtered_station = pm25_station_total[mask]
    filtered_wrf = pm25_wrf_total[mask]

    plt.figure(figsize=(8, 6))
    plt.scatter(filtered_station, filtered_wrf, color='blue', alpha=0.7)
    plt.xlabel('PM2.5 Station Total')
    plt.ylabel('PM2.5 WRF Total')
    plt.title('Scatter Plot of PM2.5: Station vs WRF')
    plt.grid(True)
    plt.show()

if __name__=="__main__":
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    #output_path="/data2/jjxiong/figure/WRF-Chem/resample_level/run32_AGL/"
    year=2017
    mon=7

    pm25_wrf,pm10_wrf,AGL,lat_wrf,lon_wrf = read_WF_data(input_path,year,mon,3)
    folder = Path('/data3/jjxiong/station/NCP_2017_7/')  # 替换为你的文件夹路径
    code = [f.stem for f in folder.glob('*.csv')]  
    
    station_id = '1009A'

    lon_station,lat_station,time,pm10_station,pm25_station = read_station_data(station_id)
    pm10_station = pm10_station[24:720]
    pm25_station = pm25_station[24:720]
    indexing = find_closest_index(lon_station, lat_station, lon_wrf, lat_wrf)
    pm25_wrf,pm10_wrf = resample_wrf_data(input_path,year,mon,indexing)

    mask = ~np.isnan(pm25_station)
    filtered_station = pm25_station[mask]
    filtered_wrf = pm25_wrf[mask]

    # 计算统计指标
    slope, intercept, r_value, p_value, std_err = stats.linregress(filtered_station, filtered_wrf)
    r_squared = r_value**2
    equation = f'y = {slope:.2f}x + {intercept:.2f}'

    # 创建图形
    plt.figure(figsize=(8, 6), dpi=300)
    ax = plt.gca()

    # 绘制散点
    scatter = ax.scatter(filtered_station, filtered_wrf, 
                        c='#1f77b4',    # 更专业的蓝色
                        alpha=0.6,
                        edgecolors='w',  # 白色边缘
                        linewidths=0.5,
                        s=40)           # 点大小

    # 添加1:1参考线
    max_val = 100
    x = np.linspace(0, max_val, 100)
    ax.plot(x, x, color='#ff7f0e', linestyle='--', linewidth=1.5, 
           label='1:1 Line')

    # 添加回归线
    reg_line = slope * x + intercept
    ax.plot(x, reg_line, color='#2ca02c', linestyle='-', linewidth=1.5,
           label='Linear Fit')

    # 设置坐标轴
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel('Observed PM$_{2.5}$ (µg/m³)', fontsize=12, labelpad=10)
    ax.set_ylabel('Simulated PM$_{2.5}$ (µg/m³)', fontsize=12, labelpad=10)

    # 添加统计信息文本
    text_str = (f'$R^2$ = {r_squared:.2f}\n'
               f'{equation}')
    ax.text(0.95, 0.15, text_str,
           transform=ax.transAxes,
           ha='right', va='bottom',
           bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'),
           fontsize=10)

    # 调整刻度
    ax.tick_params(axis='both', which='major', labelsize=10)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_yticks(np.arange(0, 101, 20))

    # 添加网格
    ax.grid(True, color='#dddddd', linestyle='--', linewidth=0.5)

    # 添加图例
    ax.legend(loc='upper left', frameon=True, fontsize=10,
             facecolor='white', edgecolor='none')

    # 优化布局
    plt.tight_layout()

    # 保存图片
    #plt.savefig('/home/jjxiong/pm_stationwrf_mean.png', dpi=300, bbox_inches='tight')
    #plt.close()
    plt.show()

    
    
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
    #code = [f.stem for f in folder.glob('*.csv')]  
    code = ['1628A','1049A','1631A','1050A','1627A','1624A','1064A','1300A','1306A','1625A','1062A','2878A','3064A','1071A','1073A','1299A','3059A','1622A','1063A','1305A','1302A','1304A','1301A','3066A','1962A','1303A','1616A','1065A','1656A','1009A','1633A','1074A','1076A','1658A','1961A']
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
    
    pm25_station_total = np.array(pm25_station_total)
    pm10_station_total= np.array(pm10_station_total)
    pm25_wrf_total= np.array(pm25_wrf_total)
    pm10_wrf_total= np.array(pm10_wrf_total)
    print(pm10_wrf_total.shape)

    pm25_station_total = pm25_station_total.reshape(-1)
    pm10_station_total= pm10_station_total.reshape(-1)
    pm25_wrf_total= pm25_wrf_total.reshape(-1)
    pm10_wrf_total= pm10_wrf_total.reshape(-1)
    print(pm25_station_total.shape)
    
    mask = ~np.isnan(pm25_station_total)
    filtered_station = pm25_station_total[mask]
    filtered_wrf = pm25_wrf_total[mask]

    df = pd.DataFrame({
        'pm25_station':filtered_station,
        'pm25_wrf':filtered_wrf,
    })
    df.to_excel('/data3/jjxiong/station/pm_section_stationwrf.xlsx', index=False)


    plt.figure(figsize=(8, 6))
    plt.scatter(filtered_station, filtered_wrf, color='blue', alpha=0.7)
    plt.xlabel('PM2.5 Station Total')
    plt.ylabel('PM2.5 WRF Total')
    plt.title('Scatter Plot of PM2.5: Station vs WRF')
    plt.grid(True)
    plt.show()

def pm_scatter_average_total(input_path,year,mon):
    pm25_wrf,pm10_wrf,AGL,lat_wrf,lon_wrf = read_WF_data(input_path,year,mon,3)
    folder = Path('/data3/jjxiong/station/NCP_2017_7/')  # 替换为你的文件夹路径
    #code = [f.stem for f in folder.glob('*.csv')] 
    #code = ['1628A','1049A','1629A','1959A','2860A','1018A','1631A','1630A','1058A','3051A','1017A','1050A','1057A','1072A','1627A','1059A','1624A','1064A','1300A','1306A','1625A','1062A','2878A','2858A','1010A','3064A','1071A','1073A','1021A','1061A','1002A','1299A','3059A','1622A','1063A','1657A','1305A','1302A','1304A','1301A','3066A','1023A','1026A','1962A','1303A','2859A','1616A','1027A','1065A','1075A','1656A','1009A','1633A','1074A','1076A','1658A','1961A','1024A'] 
    code = ['1628A','1049A','1631A','1050A','1627A','1624A','1064A','1300A','1306A','1625A','1062A','2878A','3064A','1071A','1073A','1299A','3059A','1622A','1063A','1305A','1302A','1304A','1301A','3066A','1962A','1303A','1616A','1065A','1656A','1009A','1633A','1074A','1076A','1658A','1961A']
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

    pm25_station_total = np.array(pm25_station_total)
    pm10_station_total= np.array(pm10_station_total)
    pm25_wrf_total= np.array(pm25_wrf_total)
    pm10_wrf_total= np.array(pm10_wrf_total)
    

    pm25_station_total = np.nanmean(pm25_station_total, axis=0)
    pm10_station_total= np.nanmean(pm10_station_total, axis=0)
    pm25_wrf_total= np.nanmean(pm25_wrf_total, axis=0)
    pm10_wrf_total= np.nanmean(pm10_wrf_total, axis=0)

    print(pm25_station_total.shape)
    
    mask = ~np.isnan(pm25_station_total)
    filtered_station = pm25_station_total[mask]
    filtered_wrf = pm25_wrf_total[mask]
    print(filtered_station.shape)

    df = pd.DataFrame({
        'pm25_station':filtered_station,
        'pm25_wrf':filtered_wrf,
    })
    df.to_excel('/data3/jjxiong/station/pm_section_codemean_stationwrf.xlsx', index=False)

    #mask2 = filtered_wrf <= 80
    #filtered_station = filtered_station[mask2]
    #filtered_wrf = filtered_wrf[mask2]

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
    plt.savefig('/home/jjxiong/pm_stationwrf_mean.png', dpi=300, bbox_inches='tight')
    plt.close()
    #plt.show()

def pm_density_average_total(input_path,year,mon):
    pm25_wrf,pm10_wrf,AGL,lat_wrf,lon_wrf = read_WF_data(input_path,year,mon,3)
    folder = Path('/data3/jjxiong/station/NCP_2017_7/')
    #code = ['1628A','1049A','1631A','1050A','1627A','1624A','1064A','1300A','1306A','1625A','1062A','2878A','3064A','1071A','1073A','1299A','3059A','1622A','1063A','1305A','1302A','1304A','1301A','3066A','1962A','1303A','1616A','1065A','1656A','1009A','1633A','1074A','1076A','1658A','1961A']
    code = [f.stem for f in folder.glob('*.csv')] 
    pm25_station_total = []
    pm25_wrf_total = []
    for station_id in code:
        lon_station,lat_station,time,pm10_station,pm25_station = read_station_data(station_id)
        pm25_station = pm25_station[24:720]
        indexing = find_closest_index(lon_station, lat_station, lon_wrf, lat_wrf)
        pm25_wrf,pm10_wrf = resample_wrf_data(input_path,year,mon,indexing)
        pm25_station_total.append(pm25_station)
        pm25_wrf_total.append(pm25_wrf)

    pm25_station_total = np.nanmean(np.array(pm25_station_total), axis=0)
    pm25_wrf_total = np.nanmean(np.array(pm25_wrf_total), axis=0)

    mask = ~np.isnan(pm25_station_total)
    filtered_station = pm25_station_total[mask]
    filtered_wrf = pm25_wrf_total[mask]

    df = pd.DataFrame({
        'pm25_station':filtered_station,
        'pm25_wrf':filtered_wrf,
    })
    df.to_excel('/data3/jjxiong/station/pm25_all_stationwrf.xlsx', index=False)

    plt.figure(figsize=(8, 6), dpi=300)
    ax = plt.gca()

    # 绘制六边形分箱图
    hexbin = ax.hexbin(filtered_station, filtered_wrf, 
                      gridsize=50, 
                      cmap='PuRd', 
                      bins='log', 
                      mincnt=1,
                      extent=[0, 100, 0, 100])
    
    # 添加颜色条
    cb = plt.colorbar(hexbin, ax=ax, pad=0.01)
    cb.set_label('Number of points', fontsize=10)

    # 绘制参考线
    max_val = 100
    x = np.linspace(0, max_val, 100)
    
    # 1:1线
    ax.plot(x, x, color='#ff7f0e', linestyle='-', linewidth=1.5, label='1:1 Line')
    
    # 两倍差线
    ax.plot(x, 2*x, color='red', linestyle='--', linewidth=1.2, label='Factor of 2')
    ax.plot(x, 0.5*x, color='red', linestyle='--', linewidth=1.2)

    # 设置图形属性
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel('Observed PM$_{2.5}$ [µg/m³]', fontsize=12, labelpad=10)
    ax.set_ylabel('Simulated PM$_{2.5}$ [µg/m³]', fontsize=12, labelpad=10)
    ax.tick_params(axis='both', which='major', labelsize=10)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(True, color='#dddddd', linestyle='--', linewidth=0.5)
    
    # 简化图例
    ax.legend(loc='upper left', frameon=True, fontsize=10,
             facecolor='white', edgecolor='none')

    plt.tight_layout()
    plt.savefig('/home/jjxiong/pm25_secstationwrf_mean.png', dpi=300, bbox_inches='tight')
    plt.close()

def calculate_r2(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    corr = np.corrcoef(y_true, y_pred)[0][1]
    return corr

def pm_stationwrf_R2(input_path,year,mon):
    pm25_wrf,pm10_wrf,AGL,lat_wrf,lon_wrf = read_WF_data(input_path,year,mon,3)
    folder = Path('/data3/jjxiong/station/NCP_2017_7/')  # 替换为你的文件夹路径
    code = [f.stem for f in folder.glob('*.csv')]  
    pm25_r2_total = []
    pm10_r2_total = []
    for station_id in code:
        lon_station,lat_station,time,pm10_station,pm25_station = read_station_data(station_id)
        pm10_station = pm10_station[24:720]
        pm25_station = pm25_station[24:720]
        indexing = find_closest_index(lon_station, lat_station, lon_wrf, lat_wrf)
        pm25_wrf,pm10_wrf = resample_wrf_data(input_path,year,mon,indexing)
        mask = ~np.isnan(pm25_station)
        pm25_filtered_station = pm25_station[mask]
        pm25_filtered_wrf = pm25_wrf[mask]
        mask1 = ~np.isnan(pm10_station)
        pm10_filtered_station = pm10_station[mask1]
        pm10_filtered_wrf = pm10_wrf[mask1]
        pm25_r2=calculate_r2(pm25_filtered_station, pm25_filtered_wrf)
        pm10_r2=calculate_r2(pm10_filtered_station, pm10_filtered_wrf)
        #pm25_r2_total.append(pm25_r2)
        #pm10_r2_total.append(pm10_r2)
        print(station_id,pm25_r2,pm10_r2)

        

    #df = pd.DataFrame({
    #    'pm25_r2':pm25_r2_total,
    #    'pm10_r2':pm10_r2_total,
    #})
    #df.to_excel('/data3/jjxiong/station/pm_r2_stationwrf.xlsx', index=False)



if __name__=="__main__":
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    #output_path="/data2/jjxiong/figure/WRF-Chem/resample_level/run32_AGL/"
    year=2017
    mon=7

    
    #lon_station,lat_station,time,pm10_station,pm25_station = read_station_data('1001A')
    #pm10_station = pm10_station[12:708]
    #pm25_station = pm25_station[12:708]
    #indexing = find_closest_index(lon_station, lat_station, lon_wrf, lat_wrf)

    #pm25_wrf,pm10_wrf = resample_wrf_data(input_path,year,mon,indexing)


    #print(pm10_wrf.shape)
    #print(pm25_station[12:708].shape,pm10_station[12:708].shape)
    #print(pm25_station[12:708])
    #print(indexing)
    #print(lon_wrf[indexing],lat_wrf[indexing])
    #print(pm10_wrf[0,3,indexing[0],indexing[1]],pm25_wrf[0,3,indexing[0],indexing[1]])
    #print(pm25_wrf.shape,pm10_wrf.shape)
    #plt.plot(range(1,pm25_wrf.shape[0] + 1),pm25_wrf)
    #plt.plot(range(1,pm25_wrf.shape[0] + 1),pm25_station)
    #plt.show()

    #stations_path = r'/data3/jjxiong/station/filtered_stations.xlsx'
    #stations_df = pd.read_excel(stations_path, dtype={'code': str})
    #code = stations_df['code']
    #code = ['1001A','1002A','1003A','1004A','1005A','1006A','1007A','1008A','1009A','1010A','1011A','1012A','1013A','1014A','1015A','1016A','1017A','1018A','1019A','1020A','1021A','1023A','1024A','1025A','1026A','1027A','1029A','1030A','1031A','1032A','1033A','1034A','1035A','1036A','1037A','1038A','1039A','1040A','1041A','1047A','1048A','1049A','1050A','1051A','1052A','1053A','1054A','1055A','1056A','1057A','1058A','1059A','1060A','1061A','1062A','1063A','1064A','1065A','1067A','1068A','1069A','1070A','1071A','1072A','1073A','1074A','1075A','1076A','1077A','1078A','1079A','1080A','1299A','1300A','1301A','1302A','1303A','1304A','1305A','1306A','1615A','1616A','1617A','1622A','1623A','1624A','1625A','1626A','1627A','1628A','1629A','1630A','1631A','1632A','1633A','1634A','1635A','1636A','1656A','1657A','1658A','1665A','1666A','1667A','1668A','1818A','1819A','1820A','1821A','1822A','1959A','1960A','1961A','1962A','2858A','2859A','2860A','2862A','2878A','2919A','2922A','3020A','3036A','3051A','3059A','3064A','3066A']
    
    
    
    #pm_scatter_total(input_path,year,mon)
    #pm_stationwrf_R2(input_path,year,mon)
    #pm_scatter_average_total(input_path,year,mon)
    pm_density_average_total(input_path,year,mon)

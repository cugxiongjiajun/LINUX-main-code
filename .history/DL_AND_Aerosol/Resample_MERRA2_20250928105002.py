# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/9/24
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
            CLOUD = f["CLOUD"][:]
            OPTDEPTH = f["OPTDEPTH"][:]
            QI = f["QI"][:]
            QL = f["QL"][:]
            TAUCLI = f["TAUCLI"][:]
            TAUCLW = f["TAUCLW"][:]
        if kind =="A3dyn":
            DTRAIN = f["DTRAIN"][:]
            OMEGA = f["OMEGA"][:]
            RH = f["RH"][:]
            U = f["U"][:]
            V = f["V"][:]
        if kind =="A3mstC":
            DQRCU = f["DQRCU"][:]
            DQRLSAN = f["DQRLSAN"][:]
            REEVAPCN = f["REEVAPCN"][:]
            REEVAPLS = f["REEVAPLS"][:]
        if kind =="A3mstE":
            CMFMC = f["CMFMC"][:]
            PFICU = f["PFICU"][:]
            PFILSAN = f["PFILSAN"][:]
            PFLCU = f["PFLCU"][:]
            PFLLSAN = f["PFLLSAN"][:]
        if kind =="I3":
            PV = f["PV"][:]
            QV = f["QV"][:]
            T = f["T"][:]

    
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

    print(time)
    
    return time,lat_subset,lon_subset,altitule,CLOUD_LL,OPTDEPTH_LL,QI_LL,QL_LL,TAUCLI_LL,TAUCLW_LL,DTRAIN_LL,OMEGA_LL,RH_LL,U_LL,V_LL,DQRCU_LL,DQRLSAN_LL,REEVAPCN_LL,REEVAPLS_LL,CMFMC_LL,PFICU_LL,PFILSAN_LL,PFLCU_LL,PFLLSAN_LL,PV_LL,QV_LL,T_LL

def count_unique_values(cell):
    """计算单个单元格中的独特值个数"""
    if cell == '' or cell is None:
        return 0
    # 将字符串按逗号分割，转换为数字，然后计算独特值个数
    values = cell.split(',')
    # 过滤空字符串并转换为整数
    numeric_values = [int(x) for x in values if x.strip() != '']
    return len(set(numeric_values))

def time_resampling(var_LL, time_minutes, CALIOP_Hour, data_hour_mask, unique_hour_num):
    """
    对var_LL进行时间重采样
    
    参数:
    var_LL: 原始数据数组 (8, 72, 31, 33) - (time, lev, lat, lon)
    time_minutes: 时间分钟数组 (8,) - [90, 270, 450, 630, 810, 990, 1170, 1350]
    CALIOP_Hour: CALIOP小时数据 (33, 31) - 字符串格式
    data_hour_mask: 时间掩码 (33, 31) - 1表示有时间，0表示无时间
    unique_hour_num: 独特值个数 (33, 31)
    
    返回:
    resampled_data: 重采样后的数据 (72, 31, 33)
    """
     
     # 将时间从分钟转换为小时
    time_hours = time_minutes / 60.0  # [1.5, 4.5, 7.5, 10.5, 13.5, 16.5, 19.5, 22.5]
    # 初始化结果数组
    resampled_data = np.full((72, 31, 33), np.nan)  # (lev, lat, lon)

    # 遍历每个网格点
    for lon_idx in range(33):
        for lat_idx in range(31):
            # 检查该网格点是否有有效数据
            if data_hour_mask[lon_idx, lat_idx] == 0:
                continue
                
            # 获取该点的CALIOP小时数据
            caliop_str = CALIOP_Hour[lon_idx, lat_idx]
            unique_count = unique_hour_num[lon_idx, lat_idx]
            # 处理空字符串情况
            if caliop_str == '' or caliop_str is None or unique_count == 0:
                continue

            try:
                # 解析CALIOP小时字符串
                caliop_hours = [float(x.strip()) for x in caliop_str.split(',') if x.strip() != '']

                if not caliop_hours:
                    continue

                # 根据独特值个数选择处理策略
                if unique_count == 1:
                    # 只有一个独特值，选择最接近的时间
                    target_hour = caliop_hours[0]
                    time_diff = np.abs(time_hours - target_hour)
                    nearest_time_idx = np.argmin(time_diff)
                    resampled_data[:, lat_idx, lon_idx] = var_LL[nearest_time_idx, :, lat_idx, lon_idx]                







def get_CALIOP_Hour(CALIOP_PATH,year,mon,day,t):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}-{t}' + '.nc')
    lon = f.variables["lon"][:]
    lat = f.variables["lat"][:]
    CALIOP_Hour = f.variables["Hour"][:]
    EC = f.variables["EC"][:]
    data_mask = (~np.all(np.isnan(EC), axis=-1)).astype(int)

    # 向量化函数
    vectorized_count = np.vectorize(count_unique_values)
    # 应用函数
    unique_hour_num = vectorized_count(CALIOP_Hour)

    unique_hour_num = np.where(data_mask, unique_hour_num, 0)
    data_hour_mask = (unique_hour_num != 0).astype(int)

    #print(f.variables["EC"][:][9,27,-2])
    #print(CALIOP_Hour[9,27])
    #print(data_mask[9,27])
    #print(unique_hour_num[9,27])
    

    


    




if __name__=="__main__":
    path = "/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/"
    CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
    year = 2019
    mon = 1
    day = 1
    t = 'D'

    #get_MERRA2_morelayer_var_day(path,2019,1,1)
    get_CALIOP_Hour(CALIOP_PATH,year,mon,day,t)



    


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

def filter_sat_altitude_by_model(model_altitude, sat_altitude):
    model_altitude = model_altitude[:24]
        # 获取 model_altitude 中的有效高度（非 NaN 值）
    valid_model_heights = model_altitude[~np.isnan(model_altitude)]
    
    # 获取 sat_altitude 中的有效高度（非 NaN 值）及其索引
    sat_valid_mask = ~np.isnan(sat_altitude)
    sat_valid_heights = sat_altitude[sat_valid_mask]
    sat_valid_indices = np.where(sat_valid_mask)[0]
    
    # 创建一个全为 NaN 的结果数组，形状与 sat_altitude 相同
    result = np.full_like(sat_altitude, np.nan)
    
    sat_valid_idx = []

    # 对于每个有效的 model 高度，找到最接近的 sat 高度
    for model_height in valid_model_heights:
        # 计算与当前 model 高度的绝对差值
        differences = np.abs(sat_valid_heights - model_height)
        
        # 找到最小差值的索引
        min_diff_idx = np.argmin(differences)
        
        # 获取对应的 sat 索引和高度值
        sat_idx = sat_valid_indices[min_diff_idx]
        sat_height = sat_valid_heights[min_diff_idx]
        
        # 将最接近的高度值保留在结果数组中
        result[sat_idx] = sat_height
        sat_valid_idx.append(sat_idx)
        
        # 从有效 sat 高度中移除已匹配的值，避免重复匹配
        sat_valid_heights = np.delete(sat_valid_heights, min_diff_idx)
        sat_valid_indices = np.delete(sat_valid_indices, min_diff_idx)
    
    return result,np.array(sat_valid_idx)

def resample_altitude_var(var_LL,CALIOP_EC,MERRA2_al,CALIOP_al):
    result = np.full_like(var_LL, np.nan)
    CALIOP_al_new,idx = filter_sat_altitude_by_model(MERRA2_al,CALIOP_al)
    for lon in range(CALIOP_EC.shape[0]):
        for lat in range(CALIOP_EC.shape[1]):
            for al in range(MERRA2_al[:24].shape[0]):
                if  np.isnan(CALIOP_EC[lon,lat,idx[al]]):
                    result[:,al,lat,lon] = np.nan
                else:
                    result[:,al,lat,lon] = var_LL[:,al,lat,lon]

    return result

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

def get_MERRA2_morelayer_var_day(PATH,year,mon,day,t,lat_range = (0, 60), lon_range= (70, 150)):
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
            CMFMC = f["CMFMC"][:][:,:72,:,:]
            PFICU = f["PFICU"][:][:,:72,:,:]
            PFILSAN = f["PFILSAN"][:][:,:72,:,:]
            PFLCU = f["PFLCU"][:][:,:72,:,:]
            PFLLSAN = f["PFLLSAN"][:][:,:72,:,:]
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
    
    CALIOP_al = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}-{t}' + '.nc')['al'][:]
    CALIOP_EC = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}-{t}' + '.nc')['EC'][:]
    CALIOP_Hour, data_hour_mask, unique_hour_num = get_CALIOP_Hour(CALIOP_PATH,year,mon,day,t)

    CLOUD_al = resample_altitude_var(CLOUD_LL,CALIOP_EC,altitule,CALIOP_al)
    OPTDEPTH_al = resample_altitude_var(OPTDEPTH_LL,CALIOP_EC,altitule,CALIOP_al)
    QI_al = resample_altitude_var(QI_LL,CALIOP_EC,altitule,CALIOP_al)
    QL_al = resample_altitude_var(QL_LL,CALIOP_EC,altitule,CALIOP_al)
    TAUCLI_al = resample_altitude_var(TAUCLI_LL,CALIOP_EC,altitule,CALIOP_al)
    TAUCLW_al = resample_altitude_var(TAUCLW_LL,CALIOP_EC,altitule,CALIOP_al)
    DTRAIN_al = resample_altitude_var(DTRAIN_LL,CALIOP_EC,altitule,CALIOP_al)
    OMEGA_al = resample_altitude_var(OMEGA_LL,CALIOP_EC,altitule,CALIOP_al)
    RH_al = resample_altitude_var(RH_LL,CALIOP_EC,altitule,CALIOP_al)
    U_al = resample_altitude_var(U_LL,CALIOP_EC,altitule,CALIOP_al)
    V_al = resample_altitude_var(V_LL,CALIOP_EC,altitule,CALIOP_al)
    DQRCU_al = resample_altitude_var(DQRCU_LL,CALIOP_EC,altitule,CALIOP_al)
    DQRLSAN_al = resample_altitude_var(DQRLSAN_LL,CALIOP_EC,altitule,CALIOP_al)
    REEVAPCN_al = resample_altitude_var(REEVAPCN_LL,CALIOP_EC,altitule,CALIOP_al)
    REEVAPLS_al = resample_altitude_var(REEVAPLS_LL,CALIOP_EC,altitule,CALIOP_al)
    CMFMC_al = resample_altitude_var(CMFMC_LL,CALIOP_EC,altitule,CALIOP_al)
    PFICU_al = resample_altitude_var(PFICU_LL,CALIOP_EC,altitule,CALIOP_al)
    PFILSAN_al = resample_altitude_var(PFILSAN_LL,CALIOP_EC,altitule,CALIOP_al)
    PFLCU_al = resample_altitude_var(PFLCU_LL,CALIOP_EC,altitule,CALIOP_al)
    PFLLSAN_al = resample_altitude_var(PFLLSAN_LL,CALIOP_EC,altitule,CALIOP_al)
    PV_al = resample_altitude_var(PV_LL,CALIOP_EC,altitule,CALIOP_al)
    QV_al = resample_altitude_var(QV_LL,CALIOP_EC,altitule,CALIOP_al)
    T_al = resample_altitude_var(T_LL,CALIOP_EC,altitule,CALIOP_al)

    CLOUD_new = time_resampling(CLOUD_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    OPTDEPTH_new = time_resampling(OPTDEPTH_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    QI_new = time_resampling(QI_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    QL_new = time_resampling(QL_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    TAUCLI_new = time_resampling(TAUCLI_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    TAUCLW_new = time_resampling(TAUCLW_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    DTRAIN_new = time_resampling(DTRAIN_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    OMEGA_new = time_resampling(OMEGA_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    RH_new = time_resampling(RH_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    U_new = time_resampling(U_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    V_new = time_resampling(V_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    DQRCU_new = time_resampling(DQRCU_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    DQRLSAN_new = time_resampling(DQRLSAN_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    REEVAPCN_new = time_resampling(REEVAPCN_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    REEVAPLS_new = time_resampling(REEVAPLS_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    CMFMC_new = time_resampling(CMFMC_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    PFICU_new = time_resampling(PFICU_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    PFILSAN_new = time_resampling(PFILSAN_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    PFLCU_new = time_resampling(PFLCU_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    PFLLSAN_new = time_resampling(PFLLSAN_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    PV_new = time_resampling(PV_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    QV_new = time_resampling(QV_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    T_new = time_resampling(T_al, time, CALIOP_Hour, data_hour_mask, unique_hour_num)[:24,:,:].astype(float)
    #print(T_new[:24,14,32])
    #print(T_al[0,:24,14,32])
    #print(T_al[1,:24,14,32])
    
    return time,lat_subset,lon_subset,altitule,CLOUD_new,OPTDEPTH_new,QI_new,QL_new,TAUCLI_new,TAUCLW_new,DTRAIN_new,OMEGA_new,RH_new,U_new,V_new,DQRCU_new,DQRLSAN_new,REEVAPCN_new,REEVAPLS_new,CMFMC_new,PFICU_new,PFILSAN_new,PFLCU_new,PFLLSAN_new,PV_new,QV_new,T_new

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
    正确的时间重采样算法：
    对于每个网格点，根据CALIOP_Hour中的所有独特小时值，找到对应的var_LL时间层数据，然后求平均
    
    参数:
    var_LL: 原始数据数组 (8, 72, 31, 33) - (time, lev, lat, lon)
    time_minutes: 时间分钟数组 (8,) - [90, 270, 450, 630, 810, 990, 1170, 1350]
    CALIOP_Hour: CALIOP小时数据 (33, 31) - 字符串格式
    data_hour_mask: 时间掩码 (33, 31) - 1表示有时间,0表示无时间
    unique_hour_num: 独特值个数 (33, 31)
    
    返回:
    resampled_data: 重采样后的数据 (72, 31, 33)
    """
    
    # 将时间从分钟转换为小时
    time_hours = time_minutes / 60.0  # [1.5, 4.5, 7.5, 10.5, 13.5, 16.5, 19.5, 22.5]
    
    # 初始化结果数组
    resampled_data = np.full((72, 31, 33), np.nan)
    
    # 遍历每个网格点
    for lon_idx in range(33):
        for lat_idx in range(31):
            # 检查该网格点是否有有效数据
            if data_hour_mask[lon_idx, lat_idx] == 0:
                continue
                
            # 获取该点的CALIOP小时数据和独特值个数
            caliop_str = CALIOP_Hour[lon_idx, lat_idx]
            unique_count = unique_hour_num[lon_idx, lat_idx]
            
            # 处理空字符串或无效数据情况
            if caliop_str == '' or caliop_str is None or unique_count == 0:
                continue
            
            try:
                # 解析CALIOP小时字符串，转换为浮点数
                caliop_hours = [float(x.strip()) for x in caliop_str.split(',') if x.strip() != '']
                
                if not caliop_hours:
                    continue
                
                # 获取所有独特的小时值
                unique_caliop_hours = list(set(caliop_hours))
                
                # 为每个独特小时值找到最接近的var_LL时间索引
                selected_time_indices = []
                
                for cal_hour in unique_caliop_hours:
                    # 计算与所有var_LL时间的差异
                    time_diffs = np.abs(time_hours - cal_hour)
                    # 找到最接近的时间索引
                    nearest_idx = np.argmin(time_diffs)
                    selected_time_indices.append(nearest_idx)
                
                # 去除重复的时间索引（如果多个CALIOP小时映射到同一个var_LL时间）
                selected_time_indices = list(set(selected_time_indices))
                
                # 提取对应的var_LL数据
                selected_data = []
                for time_idx in selected_time_indices:
                    selected_data.append(var_LL[time_idx, :, lat_idx, lon_idx])
                
                # 如果找到了有效数据，计算平均值
                if selected_data:
                    # 沿着时间维度求平均
                    averaged_data = np.nanmean(selected_data, axis=0)
                    resampled_data[:, lat_idx, lon_idx] = averaged_data
                
                # 打印调试信息（可选）
                #if len(selected_time_indices) > 1:
                #    print(f"网格点({lon_idx}, {lat_idx}): CALIOP小时{unique_caliop_hours} -> "
                #          f"var_LL时间索引{selected_time_indices} -> 求平均")
                
            except Exception as e:
                print(f"处理网格点({lon_idx}, {lat_idx})时出错: {e}")
                continue
    
    return resampled_data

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

    return CALIOP_Hour, data_hour_mask, unique_hour_num

    #print(f.variables["EC"][:][9,27,-2])
    #print(CALIOP_Hour[9,27])
    #print(data_mask[9,27])
    #print(unique_hour_num[9,27])
    
def save_resample_MERRA2(path,outpath,year,mon,day,t):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    
    time,lat_subset,lon_subset,altitule,CLOUD,OPTDEPTH,QI,QL,TAUCLI,TAUCLW,DTRAIN,OMEGA,RH,U,V,DQRCU,DQRLSAN,REEVAPCN,REEVAPLS,CMFMC,PFICU,PFILSAN,PFLCU,PFLLSAN,PV,QV,T = get_MERRA2_morelayer_var_day(path,year,mon,day,t)

    var_dict = {
        'CLOUD': CLOUD, 'OPTDEPTH': OPTDEPTH, 'QI': QI, 'QL': QL, 
        'TAUCLI': TAUCLI, 'TAUCLW': TAUCLW, 'DTRAIN': DTRAIN, 'OMEGA': OMEGA, 
        'RH': RH, 'U': U, 'V': V, 'DQRCU': DQRCU, 'DQRLSAN': DQRLSAN, 
        'REEVAPCN': REEVAPCN, 'REEVAPLS': REEVAPLS, 'CMFMC': CMFMC, 'PFICU': PFICU,
        'PFILSAN': PFILSAN, 'PFLCU': PFLCU, 'PFLLSAN': PFLLSAN, 'PV': PV, 
        'QV': QV, 'T': T
    }

    f = nc.Dataset(outpath + f'resample-MERRA2-{c[0]}{c[1]}{c[2]}-{t}' + '.nc' , 'w' , format = 'NETCDF4')
    f.title = f'MERRA2_2°*2.5°_0-6km-resample'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    f.createDimension('lon',len(lon_subset))
    f.createDimension('lat',len(lat_subset))
    f.createDimension('altitude', len(altitule[:24]))

    lon = f.createVariable('lon','f4',dimensions='lon')
    lat = f.createVariable('lat','f4',dimensions='lat')
    al = f.createVariable('al','f4',dimensions='altitude')

    lon[:] = lon_subset
    lat[:] = lat_subset
    al[:] = altitule[:24]

    lon.units = '°'
    lat.units = '°'
    al.units = 'km'
    al.long_name = "Altitude"
    lon.long_name = "Longitude"
    lat.long_name = "Latitude"

    for speciesname in ['CLOUD','OPTDEPTH','QI','QL','TAUCLI','TAUCLW','DTRAIN','OMEGA','RH','U','V','DQRCU','DQRLSAN','REEVAPCN','REEVAPLS','CMFMC','PFICU','PFILSAN','PFLCU','PFLLSAN','PV','QV','T']:
        var_data = var_dict[speciesname]
        nc_var = f.createVariable(f'{speciesname}', 'f4', dimensions=('altitude', 'lat', 'lon'))
        nc_var[:] = var_data
    
    f.close()
    print(f"文件保存成功: {outpath}resample-MERRA2-{c[0]}{c[1]}{c[2]}-{t}.nc")


if __name__=="__main__":
    path = "/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/"
    CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
    outpath = '/data2/jjxiong/MERRA2_resample/'
    #year = 2019
    #mon = 1
    #day = 1
    #t = 'D'

    
    #CALIOP_Hour, data_hour_mask, unique_hour_num = get_CALIOP_Hour(CALIOP_PATH,2019,1,1,'D')
    #time,lat_subset,lon_subset,altitule,CLOUD_new,OPTDEPTH_new,QI_new,QL_new,TAUCLI_new,TAUCLW_new,DTRAIN_new,OMEGA_new,RH_new,U_new,V_new,DQRCU_new,DQRLSAN_new,REEVAPCN_new,REEVAPLS_new,CMFMC_new,PFICU_new,PFILSAN_new,PFLCU_new,PFLLSAN_new,PV_new,QV_new,T_new = get_MERRA2_morelayer_var_day(path,2019,1,1,'D')

    #print(lon_subset.shape)

    for t in ['D','N']:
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
    


# ------------------------------------
# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/12/01
# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import traceback
# 确保 utils.py 和此脚本在同一目录下
from utils import get_mod_day_altitude_AGL, resample_multiple_vars, get_latlon_indices, get_v_grid

# ------------------------------------

def interpolate_time(var_LL, time_minutes, target_hours=24):
    """
    将时间维度插值到24小时 (Nearest Neighbor or Average)
    """
    # 将分钟转换为小时
    time_hours = time_minutes / 60.0
    target_hours_positions = np.arange(target_hours)
    
    # 初始化结果数组 (24, Lev, Lat, Lon)
    result = np.zeros((target_hours,) + var_LL.shape[1:], dtype=np.float32)
    
    for target_hour in target_hours_positions:
        distances = np.abs(target_hour - time_hours)
        min_distance = np.min(distances)
        min_indices = np.where(distances == min_distance)[0]
        
        if len(min_indices) == 1:
            result[target_hour] = var_LL[min_indices[0]]
        else:
            result[target_hour] = np.mean(var_LL[min_indices], axis=0)
    
    return result

def get_MERRA2_data_raw(PATH, year, mon, day, lat_range, lon_range):
    """
    读取原始 MERRA2 数据并插值时间
    """
    c = [f"{year}", f"{mon:02d}", f"{day:02d}"]
    
    # 1. 预先计算经纬度索引 (只读一次 metadata)
    # 随便找个文件读经纬度，假设 A3cld 存在
    try:
        sample_file = PATH + f"{c[0]}/{c[1]}/MERRA2.{c[0]}{c[1]}{c[2]}.A3cld.2x25.nc4"
        with nc.Dataset(sample_file) as f:
            lat = f["lat"][:]
            lon = f["lon"][:]
    except FileNotFoundError:
        # 如果 A3cld 不在，尝试 I3
        sample_file = PATH + f"{c[0]}/{c[1]}/MERRA2.{c[0]}{c[1]}{c[2]}.I3.2x25.nc4"
        with nc.Dataset(sample_file) as f:
            lat = f["lat"][:]
            lon = f["lon"][:]

    lat_idx, lon_idx = get_latlon_indices(lat, lon, lat_range, lon_range)
    lat_subset = lat[lat_idx]
    lon_subset = lon[lon_idx]
    lat_s, lat_e = lat_idx[0], lat_idx[-1] + 1
    lon_s, lon_e = lon_idx[0], lon_idx[-1] + 1

    # 定义变量组
    var_groups = {
        "A3cld": ['CLOUD', 'OPTDEPTH', 'QI', 'QL', 'TAUCLI', 'TAUCLW'],
        "A3dyn": ['DTRAIN', 'OMEGA', 'RH', 'U', 'V'],
        "A3mstC": ['DQRCU', 'DQRLSAN', 'REEVAPCN', 'REEVAPLS'],
        "A3mstE": ['CMFMC', 'PFICU', 'PFILSAN', 'PFLCU', 'PFLLSAN'],
        "I3": ['PV', 'QV', 'T']
    }
    
    raw_data_dict = {}
    
    # 2. 循环读取并插值
    for kind, vars_list in var_groups.items():
        file_path = PATH + f"{c[0]}/{c[1]}/MERRA2.{c[0]}{c[1]}{c[2]}.{kind}.2x25.nc4"
        try:
            with nc.Dataset(file_path, 'r') as f:
                time_raw = f['time'][:] # 分钟
                
                for var in vars_list:
                    # 读取数据 (Time, Lev, Lat, Lon)
                    # 注意：这里我们读取所有层，不硬编码 1:24，让重采样函数决定用多少层
                    data = f[var][:, :, lat_s:lat_e, lon_s:lon_e] 
                    
                    # 时间插值
                    interp_data = interpolate_time(data, time_raw, target_hours=24)
                    raw_data_dict[var] = interp_data
        except FileNotFoundError:
            print(f"Warning: File not found {file_path}, skipping variables {vars_list}")
            continue

    return raw_data_dict, lat_subset, lon_subset

def save_resample_MERRA2(path, outpath, year, mon, day):
    # 1. 获取原始 MERRA2 数据 (已插值时间，原始层)
    raw_vars, lat_subset, lon_subset = get_MERRA2_data_raw(
        path, year, mon, day, 
        lat_range=(0, 60), lon_range=(70, 150)
    )
    
    if not raw_vars:
        raise ValueError("No MERRA2 data read!")

    # 2. 获取 GEOS-Chem 的驱动高度场 (AGL)
    # 这一步保证了 MERRA2 和 GC 使用完全相同的 AGL 坐标系
    gc_met_path = "/data3/jjxiong/GEOS-OUTPUT/" 
    
    # 3. 获取目标网格
    target_edg, target_cen = get_v_grid()
    
    # 4. 执行重采样
    resampled_data = resample_multiple_vars(
        year, mon, day, gc_met_path, 
        raw_vars, 
        lat_subset, lon_subset, 
        target_edg
    )
    
    # 5. 保存 NetCDF
    c = [f"{year}", f"{mon:02d}", f"{day:02d}"]
    filename = outpath + f'resample-MERRA2-{c[0]}{c[1]}{c[2]}.nc'
    f = nc.Dataset(filename, 'w', format='NETCDF4')
    
    f.title = f'MERRA2_2x2.5_Resampled_AGL'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 获取维度大小
    sample_val = next(iter(resampled_data.values()))
    n_time, n_alt, n_lat, n_lon = sample_val.shape
    
    f.createDimension('lon', n_lon)
    f.createDimension('lat', n_lat)
    f.createDimension('altitude', n_alt)
    f.createDimension('time', n_time)

    # 创建坐标变量
    lon_var = f.createVariable('lon', 'f4', dimensions='lon')
    lat_var = f.createVariable('lat', 'f4', dimensions='lat')
    al_var = f.createVariable('al', 'f4', dimensions='altitude')

    # 【重要修复】写入坐标值
    lon_var[:] = lon_subset
    lat_var[:] = lat_subset
    # 防止 cen 和数据维度不一致
    al_var[:] = target_cen[:n_alt] 

    lon_var.units = 'degrees_east'
    lat_var.units = 'degrees_north'
    al_var.units = 'km (AGL)'

    # 保存数据变量
    for name, data in resampled_data.items():
        v = f.createVariable(name, 'f4', ('time', 'altitude', 'lat', 'lon'))
        v[:] = data
        
    f.close()

if __name__=="__main__":
    path = "/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/"
    outpath = '/data2/jjxiong/MERRA2_resample_v2_elevation/' # 确保此目录存在
    
    # 测试一天
    #save_resample_MERRA2(path, outpath, 2019, 1, 1)
    
    for year in [2017,2018,2019]:
        for mon in range(1, 13):
             # 简单的日期逻辑
            if mon in [1, 3, 5, 7, 8, 10, 12]: daynum = 31
            elif mon in [4, 6, 9, 11]: daynum = 30
            else: daynum = 29 if (year%4==0 and year%100!=0) or (year%400==0) else 28
            
            for day in range(1, daynum + 1):
                try:
                    save_resample_MERRA2(path, outpath, year, mon, day)
                    print(f"SUCCESS: {year}-{mon}-{day}")
                except Exception as e:
                    print(f"FAILED: {year}-{mon}-{day} : {e}")
                    traceback.print_exc() # 打印详细报错
                    continue
                    
    print('----------!!!resample completed!!!----------')
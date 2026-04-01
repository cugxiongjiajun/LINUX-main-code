import netCDF4 as nc
import numpy as np
from datetime import datetime


def get_mod_day_altitude_AGL(year, mon, day, path):
    """
    计算相对地面高度 (AGL)
    """
    timen = f"{year}-{mon}-{day}"
    date = datetime.strptime(timen, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename = f"GEOSChem.StateMet.{c[0]}{c[1]}{c[2]}_0000z.nc4"
    
    with nc.Dataset(path + filename, "r") as data:
        T = np.array(data["Met_T"])
        pressure = np.array(data["Met_PMID"])
        surface_pressure = np.array(data["Met_PSC2WET"])
        sur_t = np.array(data["Met_TS"])
        
    altitude = np.zeros_like(pressure)
    
    # 1. 计算第一层高度 (AGL)
    altitude[:,0,:,:] = (sur_t/0.0065)*(1-(pressure[:,0,:,:]/surface_pressure)**((0.0065*287)/9.80665))
    
    # 2. 累加后续层
    for i in range(1, 47):
        tem = (T[:,i-1,:,:]/0.0065)*(1-(pressure[:,i,:,:]/pressure[:,i-1,:,:])**((0.0065*287)/9.80665))
        altitude[:,i,:,:] = altitude[:,i-1,:,:] + tem
        
    # [关键] 纯 AGL 高度，不加 Surface Height
    return np.array(altitude) / 1000

def get_v_grid():
    # 确保路径正确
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
    # 确保返回的是从小到大的高度序列 (Surface -> TOA)
    return np.array(EDG[::-1]), np.array(CEN[::-1])

def get_latlon_indices(lat, lon, lat_range, lon_range):
    """
    预先计算经纬度索引，避免读取整个文件
    """
    lon_min, lon_max = lon_range
    if lon_max < lon_min:
        lon_mask = (lon >= lon_min) | (lon <= lon_max)
    else:
        lon_mask = (lon >= lon_min) & (lon <= lon_max)
    
    lat_mask = (lat >= lat_range[0]) & (lat <= lat_range[1])
    
    if not np.any(lat_mask) or not np.any(lon_mask):
        raise ValueError(f"No data in range Lat:{lat_range} Lon:{lon_range}")
    
    lat_indices = np.where(lat_mask)[0]
    lon_indices = np.where(lon_mask)[0]
    
    return lat_indices, lon_indices

def resample_multiple_vars(year, mon, day, path, var_dict, lat_subset, lon_subset, target_edg):
    """
    向量化重采样，速度极大提升
    """
    # 1. 获取全球高度场 (AGL)
    full_al = get_mod_day_altitude_AGL(year, mon, day, path) # (24, 47, global_lat, global_lon)
    
    # 2. 裁剪高度场 (必须和变量的裁剪范围完全一致)
    sample_file = path + f"GEOSChem.StateMet.{year}{mon:02d}{day:02d}_0000z.nc4"
    with nc.Dataset(sample_file) as f:
        lat = f['lat'][:]
        lon = f['lon'][:]
        lat_idx, lon_idx = get_latlon_indices(lat, lon, lat_range=(26, 54), lon_range=(-130, -70))
        lat_s, lat_e = lat_idx[0], lat_idx[-1] + 1
        lon_s, lon_e = lon_idx[0], lon_idx[-1] + 1
        
    al_subset = full_al[:, :, lat_s:lat_e, lon_s:lon_e] # (24, 47, n_lat, n_lon)

    # 3. 准备输出容器
    target_lev_num = len(target_edg) - 1
    shape = al_subset.shape 
    n_time, n_lev_src, n_lat, n_lon = shape
    
    # 初始化
    resampled_vars = {name: np.zeros((n_time, target_lev_num, n_lat, n_lon), dtype=np.float32) 
                      for name in var_dict.keys()}
    count = np.zeros((n_time, target_lev_num, n_lat, n_lon), dtype=np.float32)

    print(f"正在重采样 {len(var_dict)} 个变量 (Vectorized)...")
    
    # 4. 向量化分箱 (Vectorized Binning)
    # 利用 np.searchsorted 快速找到每个点所属的目标层索引
    # target_edg 必须是单调递增的
    
    # 遍历原始层 (src_k)
    for k in range(n_lev_src):
        h = al_subset[:, k, :, :] # 当前层的高度场 (time, lat, lon)
        
        # 找到 h 在 target_edg 中的插入位置
        # indices = 0 说明 h < edg[0] (地下/错误)
        # indices = 1 说明 edg[0] <= h < edg[1] (属于第0层)
        # indices = N 说明 h >= edg[N] (超出最高层)
        inds = np.searchsorted(target_edg, h, side='right')
        
        # 我们只关心落在 1 到 target_lev_num 之间的索引
        # 对应的目标层索引是 inds - 1
        valid_mask = (inds > 0) & (inds <= target_lev_num)
        
        # 获取有效的目标层索引
        target_indices = inds[valid_mask] - 1
        
        # 对应的 Time, Lat, Lon 坐标
        # 使用 np.where 获取 valid_mask 为 True 的坐标
        t_idx, lat_idx, lon_idx = np.where(valid_mask)
        
        # 累加数据
        # 注意：这里利用了高级索引 (Advanced Indexing)
        count[t_idx, target_indices, lat_idx, lon_idx] += 1
        
        for name, data in var_dict.items():
            # data[:, k, :, :] 是原始第 k 层的数据
            src_values = data[:, k, :, :][valid_mask]
            resampled_vars[name][t_idx, target_indices, lat_idx, lon_idx] += src_values

    # 5. 平均
    with np.errstate(divide='ignore', invalid='ignore'):
        c_masked = count
        c_masked[c_masked == 0] = np.nan # 防止除0
        
        for name in resampled_vars.keys():
            resampled_vars[name] = resampled_vars[name] / c_masked
            # 如果需要填充0而不是nan，取消下面注释
            # resampled_vars[name] = np.nan_to_num(resampled_vars[name], nan=0.0)

    return resampled_vars
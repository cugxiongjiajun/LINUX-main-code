# ------------------------------------

# @ project     :POST_CAL_GC
# @ Author      :JJXiong
# @ EndTime     :2025/11/25
# @ Email       :2361657963@qq.com
# @ env         :python3116

# ------------------------------------

import netCDF4 as nc
import numpy as np
import os
from datetime import datetime, timedelta
import glob

# ------------------------------------

def reconstruct_ec_data(input_path, output_path, cal_gc_path,inpur_EC_name,train_name,val_name,version):
    """
    将exp2_input_ec_Data.nc中的EC数据复原并保存为按日期组织的文件
    """

    # 读取输入数据
    print("正在读取输入数据...")
    ec_data = nc.Dataset(input_path + inpur_EC_name, 'r')
    pred_train = nc.Dataset(input_path + train_name, 'r')
    pred_val = nc.Dataset(input_path + val_name, 'r')

    # 从输入数据中读取变量
    CAL_EC_train = ec_data['CAL_EC_train'][:]
    GC_EC_train = ec_data['GC_EC_train'][:]
    CAL_EC_val = ec_data['CAL_EC_val'][:]
    GC_EC_val = ec_data['GC_EC_val'][:]
    
    year_train = ec_data['year_train'][:]
    mon_train = ec_data['mon_train'][:] 
    day_train = ec_data['day_train'][:] 
    hour_train = ec_data['hour_train'][:]
    
    year_val = ec_data['year_val'][:]
    mon_val = ec_data['mon_val'][:]      
    day_val = ec_data['day_val'][:]      
    hour_val = ec_data['hour_val'][:]

    # ==========================================
    # [关键修改 1] 必须读取对应的经纬度信息！
    # 假设输入文件中变量名为 lat_train/lon_train，如果不一致请修改此处
    # ==========================================
    print("正在读取经纬度坐标列...")
    try:
        lat_train = pred_train['latitude'][:]
        lon_train = pred_train['longitude'][:]
        lat_val = pred_val['latitude'][:]
        lon_val = pred_val['longitude'][:]
    except KeyError:
        print("错误：在 exp2_input_ec_Data.nc 中找不到 'lat_train' 或 'lon_train' 等变量。")
        print("复原数据必须依赖原始数据点的经纬度坐标。")
        return

    # 从预测文件中读取预测值
    pred_train_data = pred_train['prediction'][:]
    pred_val_data = pred_val['prediction'][:]

    # 计算EC_tf
    EC_tf_train = np.where(GC_EC_train - pred_train_data < 0, GC_EC_train, GC_EC_train - pred_train_data)
    EC_tf_val = np.where(GC_EC_val - pred_val_data < 0, GC_EC_val, GC_EC_val - pred_val_data)

    # 从原始CAL_and_GC文件中获取经纬度和高度信息
    print("正在获取网格信息...")
    sample_files = glob.glob(cal_gc_path + 'TF-GC-inputdata-EC-*.nc')
    
    # 初始化网格坐标轴
    lon_axis = None
    lat_axis = None
    
    if sample_files:
        sample_file = nc.Dataset(sample_files[0], 'r')
        lon_grid_2d = sample_file['lon'][:]  
        lat_grid_2d = sample_file['lat'][:]  
        al_grid = sample_file['al'][:]
        sample_file.close()
        
        # 尝试提取一维坐标轴（假设网格是规则的）
        # 这里的逻辑是：如果是meshgrid生成的，第一列和第一行分别代表轴
        # 注意：需要确认 lon 随哪个维度变化
        if lon_grid_2d.ndim == 2:
            # 假设 lon_grid_2d 形状是 (n_lon, n_lat)，通常 lon 沿第一维变化
            lon_axis = lon_grid_2d[:, 0]
            lat_axis = lat_grid_2d[0, :]
            
            # 简单的验证
            if len(np.unique(lon_grid_2d[0, :])) > 1: # 如果第一维不变，说明轴反了
                 print("检测到网格可能转置，调整轴提取方式...")
                 lon_axis = lon_grid_2d[0, :]
                 lat_axis = lat_grid_2d[:, 0]
        else:
            lon_axis = lon_grid_2d
            lat_axis = lat_grid_2d
            
        print(f"网格信息: lon_shape={lon_grid_2d.shape}, al={al_grid.shape}")
    else:
        # 默认网格
        lon_axis = np.arange(70, 150.1, 2.5)  
        lat_axis = np.arange(0, 60.1, 2)      
        al_grid = np.arange(23)               
        lon_grid_2d, lat_grid_2d = np.meshgrid(lon_axis, lat_axis, indexing='ij')
        print("使用默认网格信息")

    # 处理训练数据
    print("正在处理训练数据...")
    process_year_data(CAL_EC_train, GC_EC_train, EC_tf_train, 
                      lat_train, lon_train,  # 传入坐标
                      year_train, mon_train, day_train, hour_train, 
                      lon_axis, lat_axis, al_grid, output_path, 'train') # 传入1D轴
    
    # 处理验证数据
    print("正在处理验证数据...")
    process_year_data(CAL_EC_val, GC_EC_val, EC_tf_val,
                      lat_val, lon_val,      # 传入坐标
                      year_val, mon_val, day_val, hour_val,
                      lon_axis, lat_axis, al_grid, output_path, 'val')

    ec_data.close()
    pred_train.close()
    pred_val.close()
    print("数据处理完成！")

def process_year_data(CAL_EC, GC_EC, EC_tf, flat_lats, flat_lons, 
                      years, months, days, hours, 
                      lon_axis, lat_axis, al_grid, output_path, data_type):
    """
    处理数据 (利用经纬度坐标进行精确映射)
    """
    unique_dates = set()
    for i in range(len(years)):
        unique_dates.add((int(years[i]), int(months[i]), int(days[i])))
    
    print(f"{data_type}数据中共有 {len(unique_dates)} 个唯一日期")
    
    # 网格维度
    n_lon = len(lon_axis)
    n_lat = len(lat_axis)
    n_alt = len(al_grid)
    
    # 创建经纬度到索引的映射 (加速查找)
    # 使用容差匹配，防止浮点数精度问题
    def get_geo_index(val, axis, tol=0.1):
        # 找到最接近的值的索引
        idx = (np.abs(axis - val)).argmin()
        if np.abs(axis[idx] - val) > tol:
            return -1 # 匹配失败
        return idx

    for year, month, day in unique_dates:
        file_date_str = f"{year}{month:02d}{day:02d}"
        output_file = f"{output_path}TF-GC-outputdata-EC-{file_date_str}-{version}.nc"
        
        if os.path.exists(output_file):
            print(f"文件 {output_file} 已存在，跳过")
            continue
        
        print(f"处理 {year} 年 {month} 月 {day} 日...")
        
        # 1. 找到当天数据掩码
        day_mask = (years == year) & (months == month) & (days == day)
        day_indices = np.where(day_mask)[0]
        
        if len(day_indices) == 0:
            continue

        # 2. 初始化 4D 数组 (Time, Lon, Lat, Alt)
        n_time = 24
        EC_cal_4d = np.full((n_time, n_lon, n_lat, n_alt), np.nan)
        EC_gc_4d = np.full((n_time, n_lon, n_lat, n_alt), np.nan)
        EC_tf_4d = np.full((n_time, n_lon, n_lat, n_alt), np.nan)
        
        # 3. 填充数据
        # 提取当天的元数据，避免在循环中重复索引
        current_hours = hours[day_indices]
        current_lats = flat_lats[day_indices]
        current_lons = flat_lons[day_indices]
        
        # 遍历当天的每一个数据点
        # 相比按小时循环，直接遍历点可能更直观，或者向量化处理
        for k, idx in enumerate(day_indices):
            h = int(current_hours[k])
            lat_val = current_lats[k]
            lon_val = current_lons[k]
            
            if h >= 24: continue

            # ==========================================
            # [关键修改 2] 查找该点在网格中的真实坐标索引
            # ==========================================
            i_lon = get_geo_index(lon_val, lon_axis)
            i_lat = get_geo_index(lat_val, lat_axis)
            
            # 只有当经纬度都在网格范围内时才赋值
            if i_lon != -1 and i_lat != -1:
                EC_cal_4d[h, i_lon, i_lat, :] = CAL_EC[idx, :]
                EC_gc_4d[h, i_lon, i_lat, :] = GC_EC[idx, :]
                EC_tf_4d[h, i_lon, i_lat, :] = EC_tf[idx, :]
        
        # 构造用于保存的 2D 网格 (如果需要保存 meshgrid 形式)
        lon_grid_2d, lat_grid_2d = np.meshgrid(lon_axis, lat_axis, indexing='ij')
        
        save_to_netcdf(output_file, EC_cal_4d, EC_gc_4d, EC_tf_4d, 
                       lon_grid_2d, lat_grid_2d, al_grid, year, month, day)

def save_to_netcdf(filename, EC_cal, EC_gc, EC_tf, lon_2d, lat_2d, al, year, month, day):
    """
    将数据保存为NetCDF文件
    """
    f = nc.Dataset(filename, 'w', format='NETCDF4')
    
    # 定义维度
    f.createDimension('time', EC_cal.shape[0])
    f.createDimension('lon', EC_cal.shape[1])
    f.createDimension('lat', EC_cal.shape[2])
    f.createDimension('altitude', EC_cal.shape[3])
    
    # 创建变量
    lon_var = f.createVariable('lon', 'f4', ('lon', 'lat'))
    lat_var = f.createVariable('lat', 'f4', ('lon', 'lat'))
    al_var = f.createVariable('al', 'f4', ('altitude',))
    
    EC_cal_var = f.createVariable('EC_cal', 'f4', ('time', 'lon', 'lat', 'altitude'))
    EC_gc_var = f.createVariable('EC_gc', 'f4', ('time', 'lon', 'lat', 'altitude'))
    EC_tf_var = f.createVariable('EC_tf', 'f4', ('time', 'lon', 'lat', 'altitude'))
    
    # 添加属性
    lon_var.units = "degrees_east"
    lat_var.units = "degrees_north"
    EC_cal_var.units = "km-1"
    
    # 填充数据
    lon_var[:] = lon_2d
    lat_var[:] = lat_2d
    al_var[:] = al
    EC_cal_var[:] = EC_cal
    EC_gc_var[:] = EC_gc
    EC_tf_var[:] = EC_tf
    
    f.title = f"GC-CAL-TF_{year:04d}{month:02d}{day:02d}"
    f.close()
    print(f"已保存: {filename}")

if __name__ == "__main__":
    # 路径设置
    input_path = '/data2/jjxiong/TF_GC_outputdata/exp2/'
    output_path = '/data2/jjxiong/TF_GC_outputdata/resample/exp2/v24/'
    cal_gc_path = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC/'

    inpur_EC_name='exp2_input_ec_Data.nc'
    train_name='predictions_train_exp2_v24.nc'
    val_name='predictions_val_exp2_v24.nc'
    version = 'v24'
    
    # 确保输出目录存在
    os.makedirs(output_path, exist_ok=True)
    
    reconstruct_ec_data(input_path, output_path, cal_gc_path,inpur_EC_name,train_name,val_name,version)
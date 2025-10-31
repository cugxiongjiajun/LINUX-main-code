import netCDF4 as nc
import glob
import numpy as np 
import matplotlib.pyplot as plt


#data=nc.Dataset("/data3/jjxiong/WRF-Chem/data/fnl_2012_nc/fnl_20120706_00_00.nc")
#pwat = data.variables["pwat"][:][0,0,:,:]
#lat = data.variables["lat"][:]
#lon = data.variables["lon"][:]
#lat_mask = (lat >= 36) & (lat <= 41)
#lon_mask = (lon >= 114) & (lon <= 119)
#lat_indices = np.where(lat_mask)[0]
#lon_indices = np.where(lon_mask)[0]
#pwat_subset = pwat[np.ix_(lat_indices, lon_indices)]
#lat_subset = lat[lat_indices]
#lon_subset = lon[lon_indices]
#print(np.nanmean(pwat_subset))

# 设置路径参数
data_dir = "/data3/jjxiong/WRF-Chem/data/fnl_2012_nc/"  # 注意年份改为2012
file_pattern = "fnl_201207*.nc"  # 匹配7月所有文件
all_files = glob.glob(data_dir + file_pattern)

# 定义区域范围
lat_range = [36, 41]
lon_range = [114, 119]

# 存储各文件的平均值
pwat_means = []

for file_path in all_files:
    try:
        # 读取数据
        data = nc.Dataset(file_path)
        pwat = data.variables["pwat"][:]
        lat = data.variables["lat"][:]
        lon = data.variables["lon"][:]

        # 创建区域掩膜
        lat_mask = (lat >= lat_range[0]) & (lat <= lat_range[1])
        lon_mask = (lon >= lon_range[0]) & (lon <= lon_range[1])
        
        # 获取索引
        lat_indices = np.where(lat_mask)[0]
        lon_indices = np.where(lon_mask)[0]
        
        # 提取子区域数据（假设pwat维度为[time, level, lat, lon]）
        # 取第一个时间步和第一个层次（根据原始数据维度调整）
        pwat_sub = pwat[0, 0, lat_indices, :][:, lon_indices]
        
        # 计算当前文件平均值（忽略NaN）
        file_mean = np.nanmean(pwat_sub)
        pwat_means.append(file_mean)
        
        data.close()
        
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        continue

# 计算7月整体平均
if len(pwat_means) > 0:
    monthly_mean = np.nanmean(pwat_means)
    print(f"2012年7月区域平均可降水量（PWAT）为：{monthly_mean:.2f} kg/m²")
else:
    print("未找到有效数据文件")

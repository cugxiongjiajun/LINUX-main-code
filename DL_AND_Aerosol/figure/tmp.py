import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings

# ===========================
# 配置区域
# ===========================
# 1. 数据路径 (和你画AOD时间序列的路径保持一致)
NC_ROOT = '/data2/jjxiong/TF_GC_outputdata/exp23_cv/final_nc_2019/'
GRID_FILE_PATH = "/home/jjxiong/code/GEOS-Chem/mainlevel47.txt"

# 2. 目标信息
TARGET_DATE = '20190930'
TARGET_HOUR = '19:00'  # 字符串格式
TARGET_INFO = {
    'lat': 39.93, 
    'lon': 116.32, 
    'name': 'Beijing-CAMS'
}

#TARGET_DATE = '20190430'
#TARGET_HOUR = '08:00'  # 字符串格式
#TARGET_INFO = {
#    'lat': 26.51, 
#    'lon': 80.23, 
#    'name': 'Kanpur'
#}

# ===========================
# 辅助函数
# ===========================
def get_layer_centers():
    """读取垂直层高度，返回层中心高度 (km)"""
    if not os.path.exists(GRID_FILE_PATH):
        print("Warning: Grid file not found, using indices.")
        return np.arange(47) # 默认返回索引
    
    with open(GRID_FILE_PATH, "r", encoding="gbk") as f:
        data = f.readlines()
    
    # 提取层中心 (Center)
    cen = data[1::2]
    CEN = []
    for i in cen:
        try: 
            # 这里的切片基于你之前的代码，假设单位是 hPa 或 m，需要根据实际情况转换
            # 通常 mainlevel47.txt 里可能是高度(m)或者压力
            # 这里暂时假设你之前的逻辑是对的，直接解析数值
            val = float(i[35:41]) 
            CEN.append(val)
        except: pass
    
    # 注意：通常 GEOS-Chem 47层文件的第一层是地面，还是顶层？
    # 你的之前代码有 [::-1]，说明可能是倒序的。
    # 这里我们返回 numpy 数组。如果你的 txt 里是 m，记得除以 1000 转 km
    # 假设解析出来的是 km 或者已经处理好的高度
    return np.array(CEN[::-1])[0:23] # 只取前23层，配合你的数据

def find_nearest_index(ds, t_lat, t_lon):
    """在网格数据中找最近邻"""
    grid_lat = ds['lat'].values
    grid_lon = ds['lon'].values
    
    # 计算距离平方
    dist_sq = (grid_lat - t_lat)**2 + (grid_lon - t_lon)**2
    min_idx = np.unravel_index(np.argmin(dist_sq, axis=None), dist_sq.shape)
    return min_idx[0], min_idx[1] # idx_lon, idx_lat (取决于文件维度的顺序)

# ===========================
# 主绘图逻辑
# ===========================
# 1. 读取文件
filename = f"GC-CAL-TF_{TARGET_DATE}.nc"
filepath = os.path.join(NC_ROOT, filename)

if not os.path.exists(filepath):
    print(f"Error: File {filepath} not found!")
else:
    print(f"Reading: {filepath}")
    with xr.open_dataset(filepath) as ds:
        # 2. 找到最近的经纬度索引
        # 注意：你需要确认 ds 的维度顺序是 (lon, lat) 还是 (lat, lon)
        # 这里假设是标准的 CF 格式
        
        # 为了保险，先检查 lat/lon 是 1D 还是 2D
        if ds['lat'].ndim == 1:
            lat_idx = np.abs(ds.lat - TARGET_INFO['lat']).argmin()
            lon_idx = np.abs(ds.lon - TARGET_INFO['lon']).argmin()
            # 提取数据
            ds_point = ds.isel(lat=lat_idx, lon=lon_idx)
        else:
            # 如果是二维经纬度
            idx1, idx2 = find_nearest_index(ds, TARGET_INFO['lat'], TARGET_INFO['lon'])
            # 这里需要根据实际维度名来isel，假设是 lon, lat
            ds_point = ds.isel(lon=idx1, lat=idx2)
        
        # 3. 选择时间
        # 构造完整的时间字符串
        full_time_str = f"{TARGET_DATE[:4]}-{TARGET_DATE[4:6]}-{TARGET_DATE[6:]} {TARGET_HOUR}"
        try:
            # 尝试直接用时间标签索引
            data = ds_point.sel(time=full_time_str, method='nearest')
        except:
            # 如果失败，假设数据是从 00:00 开始的每小时数据，直接用索引
            hour_idx = int(TARGET_HOUR.split(':')[0])
            data = ds_point.isel(time=hour_idx)
            print(f"Using time index: {hour_idx}")

        # 4. 获取高度轴
        # 尝试从文件读取 'al' (altitude)，如果没有则用 mainlevel47
        if 'al' in data.coords or 'al' in data.data_vars:
            altitude = data['al'].values
        else:
            altitude = get_layer_centers()
            # 如果 mainlevel 读取失败或长度对不上，做个简单的 range
            if len(altitude) != len(data['EC_gc']):
                altitude = np.arange(len(data['EC_gc']))
                print("Warning: Altitude length mismatch, using indices.")

        # 5. 绘图
        plt.figure(figsize=(6, 8))
        
        # 绘制 GEOS-Chem (Base)
        plt.plot(data['EC_gc'], altitude, 
                 label='GEOS-Chem (Final NC)', color='#4169E1', linestyle='--', linewidth=3)
        
        # 绘制 Transformer (Ours)
        plt.plot(data['EC_tf'], altitude, 
                 label='Transformer (Final NC)', color='#DC143C', linestyle='-', linewidth=3)
        
        # 装饰
        plt.title(f"{TARGET_INFO['name']} (Grid Data)\n{full_time_str}", fontsize=14, fontweight='bold')
        plt.xlabel("Extinction Coefficient [km$^{-1}$]", fontsize=12)
        plt.ylabel("Altitude [km] (Approx)", fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.ylim(0, 6) # 限制高度
        plt.xlim(xmin=0)
        
        plt.tight_layout()
        plt.show()
        
        # 6. 打印积分验证 (AOD)
        # 简单估算 AOD (假设高度单位是 km，如果没有高度层厚信息，只是简单的 sum)
        # 这里仅作数值大小对比
        print(f"\n--- Values at Surface (Lowest Layer) ---")
        print(f"GEOS-Chem: {data['EC_gc'].values[0]:.4f}")
        print(f"Transformer: {data['EC_tf'].values[0]:.4f}")
        
        print(f"\n--- Mean Extinction (All Layers) ---")
        print(f"GEOS-Chem Mean: {data['EC_gc'].mean():.4f}")
        print(f"Transformer Mean: {data['EC_tf'].mean():.4f}")
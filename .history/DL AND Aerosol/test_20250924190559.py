import numpy as np

# 示例数据：5个点的经纬度和EC值
lon = np.array([116.3, 116.4, 116.5, 116.3, 116.4])  # 经度
lat = np.array([39.9, 39.9, 40.0, 40.0, 40.1])       # 纬度
EC = np.array([10, 20, 30, 40, 50])                  # 排放量权重

# 定义网格边界
lon_bins = np.arange(116.0, 117.0, 0.2)  # [116.0, 116.2, 116.4, 116.6, ...]
lat_bins = np.arange(39.8, 40.2, 0.2)    # [39.8, 40.0, 40.2]

# 执行网格化求和
grid_sum, lon_edges, lat_edges = np.histogram2d(
    lon, lat, 
    bins=[lon_bins, lat_bins],
    weights=EC
)

print("网格求和结果:")
print(grid_sum)
print("经度边界:", lon_edges)
print("纬度边界:", lat_edges)
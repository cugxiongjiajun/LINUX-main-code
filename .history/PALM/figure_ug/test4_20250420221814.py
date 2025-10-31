# ------------------------------------

# @ project     :PALM-station-scatter
# @ Author      :JJXiong
# @ EndTime     :2025/3/16
# @ Email       :2361657963@qq.com

# ------------------------------------

import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.cm import ScalarMappable

# ------------------------------------
def get_3x3_average_3d(data, i, j):
    # 计算合法空间范围
    row_start = max(0, i-1)
    row_end = min(data.shape[1], i+2)  # 注意 data.shape[1] 是空间行数
    col_start = max(0, j-1)
    col_end = min(data.shape[2], j+2)  # data.shape[2] 是空间列数
    
    # 提取区域并计算均值
    regions = data[:, row_start:row_end, col_start:col_end]
    return np.mean(regions, axis=(1, 2))

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test2/OUTPUT/chem_wuhan2_test2_3d.000.nc')
x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]

f_s = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test2/INPUT/chem_wuhan2_test2_static')
T_HGT = f_s.variables["zt"][:]
# 修改HGT_ground的计算方式

HGT_id = np.searchsorted(zu_3d, T_HGT)

j, i = np.meshgrid(np.arange(500), np.arange(500))
T_TMP = f.variables["ta"][:][:]
kc_NO2_ppm = f.variables["kc_NO2"][:]
kc_NO2 = kc_NO2_ppm[:,HGT_id, i, j]
T = T_TMP[:,HGT_id, i, j]
NO2 = (46/22.4)*(273.15/(273.15+T))*kc_NO2*1000
palm_NO2 = []
m_list = [466,67,295,324,405,436,386,360,193,281,499,466,112,333,247,240,146,152,348,269,92,14,58,143]
n_list = [264,320,46,210,412,392,330,246,348,290,395,264,171,33,53,83,433,210,111,111,288,59,15,60]
for m,n in zip(m_list,n_list):
    for t in [8,4]:
        palm_no2_tmp = []
        palm_no2_tmp = get_3x3_average_3d(NO2,m,n)
        palm_no2_tmp_2 = palm_no2_tmp[t]
        palm_NO2.append(palm_no2_tmp_2)


station_NO2 = [55,58,65,63,61,57,63,64,74,80,61,65,65,69,68,74,65,65,74,72,61,65,55,58,63,61,64,61,65,63,56,56,78,78,75,72,62,57,67,60,65,63,32,34,47,50,60,63]


# 计算统计指标
correlation_matrix = np.corrcoef(station_NO2, palm_NO2)
R = correlation_matrix[0, 1]
R_squared = R ** 2
rmse = np.sqrt(np.mean((np.array(station_NO2) - np.array(palm_NO2)) ** 2))

# 创建散点图
plt.figure(figsize=(8, 6))
plt.scatter(station_NO2, palm_NO2, alpha=0.6, edgecolors='w', label='Data Points')

# 添加y=x参考线
max_val = max(max(station_NO2), max(palm_NO2))
min_val = min(min(station_NO2), min(palm_NO2))
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='y = x')

# -------------------------在原代码此处添加新指标-------------------------
# 转换为numpy数组
station_arr = np.array(station_NO2)
palm_arr = np.array(palm_NO2)

# 计算各项指标
MB = np.mean(palm_arr - station_arr)  # 平均偏差
MAE = np.mean(np.abs(palm_arr - station_arr))  # 平均绝对误差
NMB = 100 * np.sum(palm_arr - station_arr) / np.sum(station_arr)  # 标准化平均偏差

# -------------------------修改绘图文本部分-------------------------
# 修改后的统计信息文本
text_str = (f'$R^2$ = {R_squared:.2f}\n'
            f'RMSE = {rmse:.2f} µg/m³\n'
            f'MB = {MB:.2f} µg/m³\n'
            f'MAE = {MAE:.2f} µg/m³\n'
            f'NMB = {NMB:.2f}%')
plt.gca().text(0.05, 0.95, text_str, transform=plt.gca().transAxes,
               fontsize=12, verticalalignment='top',
               bbox=dict(facecolor='white', alpha=0.9))

# 添加标签和图例
plt.xlabel('station NO$_2$ (µg/m³)', fontsize=12)
plt.ylabel('palm NO$_2$ (µg/m³)', fontsize=12)
plt.title('station vs palm NO$_2$ Concentrations', fontsize=14)
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

plt.show()





# ------------------------------------
# @ project     :profile_ec
# @ Author      :JJXiong
# @ EndTime     :2025/11/18
# @ Email       :2361657963@qq.com
# @ env         :d2l_zh
# ------------------------------------

import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np
import netCDF4 as nc

# ------------------------------------

rcParams['font.size'] = 14
rcParams['font.family'] = 'DejaVu Sans'  # 确保支持英文

a = 1
if a == 1:
    x = 'train'
else:
    x = 'val'

path = '/data2/jjxiong/TF_GC_outputdata/exp2/'
cal_gc_name = 'exp2_input_ec_Data.nc'
tf_name = f'predictions_{x}_exp2_v24.nc'

# 读取数据
cal_ec = nc.Dataset(path + cal_gc_name, 'r')[f'CAL_EC_{x}'][:]
print(f"CAL_EC shape: {cal_ec.shape}")
gc_ec = nc.Dataset(path + cal_gc_name, 'r')[f'GC_EC_{x}'][:]
print(f"GC_EC shape: {gc_ec.shape}")
tf_ec_rd = nc.Dataset(path + tf_name, 'r')['prediction'][:]
tf_ec = gc_ec - tf_ec_rd
al = nc.Dataset(path + tf_name, 'r')['height'][:]

# 读取白天/夜晚信息
daynight_flag = nc.Dataset(path + tf_name, 'r')['daynight'][:]
print(f"Daynight flag shape: {daynight_flag.shape}")

# 将高度从米转换为千米
al_km = al
# 分离白天和夜晚的数据
day_indices = np.where(daynight_flag == 1)[0]  # 假设1表示白天
night_indices = np.where(daynight_flag == 0)[0]  # 假设0表示夜晚

print(f"Day samples: {len(day_indices)}, Night samples: {len(night_indices)}")

# 计算白天和夜晚的平均值
cal_ec_day_mean = np.nanmean(cal_ec[day_indices], axis=0)
gc_ec_day_mean = np.nanmean(gc_ec[day_indices], axis=0)
tf_ec_day_mean = np.nanmean(tf_ec[day_indices], axis=0)

cal_ec_night_mean = np.nanmean(cal_ec[night_indices], axis=0)
gc_ec_night_mean = np.nanmean(gc_ec[night_indices], axis=0)
tf_ec_night_mean = np.nanmean(tf_ec[night_indices], axis=0)

# 创建子图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8), sharey=True)

# 左侧子图：白天
ax1.plot(cal_ec_day_mean, al_km, color="red", label="CALIOP", linewidth=2)
ax1.plot(gc_ec_day_mean, al_km, color="blue", label="GEOS-Chem", linewidth=2)
ax1.plot(tf_ec_day_mean, al_km, color="green", label="Transformer", linewidth=2)
ax1.set_xlabel("EC [km$^{-1}$]")
ax1.set_ylabel("Altitude [km]")
ax1.set_title("Daytime")
ax1.legend()
ax1.grid(True, alpha=0.3)

# 右侧子图：夜晚
ax2.plot(cal_ec_night_mean, al_km, color="red", label="CALIOP", linewidth=2)
ax2.plot(gc_ec_night_mean, al_km, color="blue", label="GEOS-Chem", linewidth=2)
ax2.plot(tf_ec_night_mean, al_km, color="green", label="Transformer", linewidth=2)
ax2.set_xlabel("EC [km$^{-1}$]")
ax2.set_title("Nighttime")
ax2.legend()
ax2.grid(True, alpha=0.3)

# 设置y轴范围（可选）
ax1.set_ylim(bottom=0)  # 从地面开始

plt.tight_layout()
plt.show()

# 打印一些统计信息
print(f"Daytime CALIOP EC range: {np.nanmin(cal_ec_day_mean):.4f} - {np.nanmax(cal_ec_day_mean):.4f}")
print(f"Nighttime CALIOP EC range: {np.nanmin(cal_ec_night_mean):.4f} - {np.nanmax(cal_ec_night_mean):.4f}")
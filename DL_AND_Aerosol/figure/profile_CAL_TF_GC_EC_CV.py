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

path = '/data2/jjxiong/TF_GC_outputdata/exp100_cv/'
cal_gc_name = 'exp100_cv_input_ec_Data.nc'
tf_name = f'correction_2018_NA2018.nc'

# 读取原始数据
cal_ec = nc.Dataset(path + cal_gc_name, 'r')[f'CAL_EC_train'][:]
print("CAL_EC原始形状:", cal_ec.shape)
gc_ec = nc.Dataset(path + cal_gc_name, 'r')[f'GC_EC_train'][:]
print("GC_EC原始形状:", gc_ec.shape)
tf_ec_rd = nc.Dataset(path + tf_name, 'r')['prediction'][:]
al = nc.Dataset(path + tf_name, 'r')['height'][:]

## ============ 关键修改：创建掩码，将cal_ec为0的位置设为nan ============
## 创建掩码：cal_ec == 0 的位置为True，其他为False
#mask = (cal_ec == 0) | np.isnan(cal_ec)  # 同时处理nan值
#
## 将掩码应用到所有数据上
#cal_ec_masked = cal_ec.copy()
#gc_ec_masked = gc_ec.copy()
#tf_ec_rd_masked = tf_ec_rd.copy()
#
## 将cal_ec为0的位置设为nan
#cal_ec_masked[mask] = np.nan
#
## 将对应位置的gc_ec和tf_ec_rd也设为nan（保持数据对齐）
#gc_ec_masked[mask] = np.nan
#tf_ec_rd_masked[mask] = np.nan
#
#print(f"处理前有效数据点: {np.sum(~np.isnan(cal_ec)):,}")
#print(f"处理后有效数据点: {np.sum(~np.isnan(cal_ec_masked)):,}")
#print(f"被设为nan的数据点: {np.sum(mask):,}")
#
## ============ 计算Transformer结果（使用掩码后的数据） ============
tf_ec_masked = gc_ec - tf_ec_rd

# ============ 计算平均值（使用掩码后的数据） ============
cal_ec_mean = np.nanmean(cal_ec, axis=0)
gc_ec_mean = np.nanmean(gc_ec, axis=0)
tf_ec_mean = np.nanmean(tf_ec_masked, axis=0)

# ============ 可选：输出各高度层被掩码的比例 ============
# 计算每个高度层的掩码比例
#mask_per_layer = np.sum(mask, axis=0) / mask.shape[0]
#print("\n各高度层被掩码的比例：")
#for i, (height, ratio) in enumerate(zip(al, mask_per_layer)):
#    if ratio > 0:  # 只显示有掩码的层
#        print(f"  高度 {height:.1f} km: {ratio*100:.1f}% 数据被掩码")

# ============ 绘图 ============
plt.figure(figsize=(6,8))
plt.plot(cal_ec_mean, al, 
         color="red", 
         label="CALIOP",  # 修改标签说明
         linewidth=2)
plt.plot(gc_ec_mean, al, 
         color="blue", 
         label="GEOS-Chem", 
         linewidth=2)
plt.plot(tf_ec_mean, al, 
         color="green", 
         label="Transformer", 
         linewidth=2)

plt.xlabel("EC [km$^{-1}$]", fontsize=14, fontweight='bold')
plt.ylabel("Altitude [km]", fontsize=14, fontweight='bold')
plt.title("Vertical EC Profile (CALIOP=0 values masked)", fontsize=16, fontweight='bold')
plt.legend(fontsize=12, loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
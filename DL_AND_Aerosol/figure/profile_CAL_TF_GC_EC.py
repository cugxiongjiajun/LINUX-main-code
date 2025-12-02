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

a = 12
if a == 1:
    x = 'train'
else:
    x = 'val'

path = '/data2/jjxiong/TF_GC_outputdata/exp2/v19/'
cal_gc_name = 'exp2_input_ec_Data.nc'
tf_name = f'predictions_{x}_exp2_v13.nc'

cal_ec = nc.Dataset(path + cal_gc_name, 'r')[f'CAL_EC_{x}'][:]
print(cal_ec.shape)
gc_ec = nc.Dataset(path + cal_gc_name, 'r')[f'GC_EC_{x}'][:]
print(gc_ec.shape)
tf_ec_rd = nc.Dataset(path + tf_name, 'r')['prediction'][:]
tf_ec = gc_ec - tf_ec_rd
al = nc.Dataset(path + tf_name, 'r')['height'][:]

cal_ec_mean = np.nanmean(cal_ec, axis=0)
gc_ec_mean = np.nanmean(gc_ec, axis=0)
tf_ec_mean = np.nanmean(tf_ec, axis=0)


plt.figure(figsize=(6,8))
plt.plot(cal_ec_mean, al, 
         color="red", 
         label="CALIOP")
plt.plot(gc_ec_mean, al, 
         color="blue", 
         label="GEOS-Chem")
plt.plot(tf_ec_mean, al, 
         color="green", 
         label="Transformer")

plt.xlabel("EC [km$^-$$^1$]")
plt.ylabel("Altitude [km]")
plt.legend()
plt.tight_layout()
plt.show()
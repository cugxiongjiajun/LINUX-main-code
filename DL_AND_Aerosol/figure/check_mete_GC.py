# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/10/11
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

# ------------------------------------

def read_CALIOP_data(CALIOP_PATH,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}.nc', 'r')
    ec_cal = f['EC'][:][:,:,:,1:24]#(时间、经度、维度、高度)
    lon = f['lon'][:]
    lat = f['lat'][:]
    al = f['al'][1:24]

    return lon,lat,ec_cal,al

CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
input_path = '/data2/jjxiong/GC/jjxiong-GC-other-elevation/'
f = nc.Dataset(input_path + 'resample-GC-other-morelayer-20170101.nc', 'r')
data = f['SpeciesConc_NO2'][:][:,1:24,:,:]
lon, lat, ec_cal, al = read_CALIOP_data(CALIOP_PATH,2017,1,1)

print('data',data.shape)
nan_data_count = np.sum(np.isnan(data))
print(f"data的NaN的数量: {nan_data_count}")
print(np.nanmax(data),np.nanmin(data))

print('##############################################')
total_nan = np.sum(np.isnan(data))
print(f"\n总NaN数量: {total_nan}")
nan_mask = np.isnan(data)
# 对第四维进行求和
nan_by_4th_dim = np.sum(nan_mask, axis=(0, 2, 3))
for i, count in enumerate(nan_by_4th_dim):
    percentage = (count / total_nan * 100) if total_nan > 0 else 0
    print(f"第四维索引 {i}: NaN数量 = {count}, 占总NaN的百分比 = {percentage:.2f}%")
# 找出NaN最多的第四维索引
if len(nan_by_4th_dim) > 0:
    max_nan_index = np.argmax(nan_by_4th_dim)
    print(f"\nNaN最多的第四维索引: {max_nan_index}, NaN数量: {nan_by_4th_dim[max_nan_index]}")
print('##############################################')




import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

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
def calculate_residual_with_nan(ec_gc, ec_cal):
    """
    计算 ec_residual = ec_gc - ec_cal，保持NaN位置一致
    """
    # 直接计算差值
    ec_residual = ec_gc - ec_cal
    
    # 确保NaN位置与原始数据一致
    # 如果ec_gc或ec_cal中任意一个为NaN，那么ec_residual也应该是NaN
    nan_mask = np.isnan(ec_gc) | np.isnan(ec_cal)
    ec_residual[nan_mask] = np.nan
    
    return ec_residual

def read_EC_data_day(EC_path,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(EC_path + f'TF-GC-inputdata-EC-{c[0]}{c[1]}{c[2]}-ec_gc_nan.nc', 'r')
    ec_cal = f['EC_cal'][:][:,:,:,:]#(时间、经度、维度、高度)
    ec_gc = f['EC_gc'][:][:,:,:,:]#(时间、经度、维度、高度)
    
    #ec_gc = replace_abnormal_values(ec_gc)
    ec_residual = calculate_residual_with_nan(ec_gc, ec_cal)

    return ec_cal,ec_gc,ec_residual

EC_path = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC_elevation/'
path = '/data2/jjxiong/TF_GC_outputdata/exp2/'
_,al = get_v_grid()
ec_cal,ec_gc,ec_residual = read_EC_data_day(EC_path,2017,1,1)

data = np.nanmean(ec_gc,axis=0)[5,20,:]
data2 = np.nanmean(ec_cal,axis=0)[5,20,:]
#print(data)

#gc = nc.Dataset(path + 'exp2_input_ec_Data.nc')['GC_EC_train'][:]
#cal = nc.Dataset(path + 'exp2_input_ec_Data.nc')['CAL_EC_train'][:]
#
#nan_count1 = np.sum(np.isnan(gc))
#print(f"NaN的数量: {nan_count1}")
#nan_count2 = np.sum(np.isnan(cal))
#print(f"NaN的数量: {nan_count2}")

plt.figure(figsize=(6,8))
plt.plot(data, al[1:24], 
         #color="red", 
         label="gc"
         )
plt.plot(data2, al[1:24], 
         #color="red", 
         label="CALIOP"
         )

plt.xlabel("EC [km$^-$$^1$]")
plt.ylabel("Altitude [km]")
plt.legend()
plt.tight_layout()
plt.show()
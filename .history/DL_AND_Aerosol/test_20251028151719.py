import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import Resample_MERRA2

#def read_GC_data(input_path,year,mon,day):
#    f = nc.Dataset(input_path + f'resample_v_model_{year}_{mon}_{day}.nc', 'r')
#    ec = f['EC_model'][:]
#
#    return ec
#
#if __name__=="__main__":
#    input_path = '/data2/jjxiong/GC/jjxiong-resample-v/'



def read_EC_data_day(EC_path,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(EC_path + f'TF-GC-inputdata-EC-{c[0]}{c[1]}{c[2]}.nc', 'r')
    ec_cal = f['EC_cal'][:][:,:,:,:]#(时间、经度、维度、高度)
    ec_gc = f['EC_gc'][:][:,:,:,:]#(时间、经度、维度、高度)
    ec_residual = f['EC_residual'][:][:,:,:,:]#(时间、经度、维度、高度)
    lon = f['lon'][:]
    lat = f['lat'][:]
    al = f['al'][:]

    return lon,lat,ec_cal,ec_gc,ec_residual,al

if __name__=="__main__":
    EC_path = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC/'
    train_ec_rd = []
    for year in [2019]:
        for mon in range(1,13):
            if mon in [1, 3, 5, 7, 8, 10, 12]:
                daynum = 31
            elif mon in [4, 6, 9, 11]:
                daynum = 30
            else:
                if (year % 4 == 0 & year % 100 != 0) | (year % 400 == 0):
                    daynum = 29
                else:
                    daynum = 28
            for day in range(1,daynum+1):
                try:
                    lon,lat,ec_cal,ec_gc,ec_residual,al = read_EC_data_day(EC_path,year,mon,day)
                    train_ec_rd.append(ec_gc)
                except:
                    continue
    
    data_np =  np.stack(train_ec_rd, axis=0)

    print(f"原始形状: {data_np.shape}")
    print(f"NaN数量: {np.isnan(data_np).sum()}")
    print(f"非NaN数量: {np.count_nonzero(~np.isnan(data_np))}")

    # 计算非NaN值的统计量
    if np.any(~np.isnan(data_np)):
        valid_data = data_np[~np.isnan(data_np)]
        print(f"最大值: {np.max(valid_data)}")
        print(f"最小值: {np.min(valid_data)}")
        print(f"平均值: {np.mean(valid_data)}")
    else:
        print("所有值都是NaN!")

    # 定义异常值的阈值（根据你的数据特性调整）
    threshold = 1e10  # 10^10，远小于9.96e+36但远大于正常值
    
    # 统计异常大值的数量
    abnormal_large = np.sum(data_np > threshold)
    print(f"超过阈值 {threshold} 的异常大值数量: {abnormal_large}")
    
    # 统计正常值的数量
    normal_values = np.sum(data_np <= threshold)
    print(f"正常值数量: {normal_values}")
    
    # 统计各种数值范围的数量
    print("\n不同数值范围的统计:")
    print(f"值 <= 0: {np.sum(data_np <= 0)}")
    print(f"0 < 值 <= 1: {np.sum((data_np > 0) & (data_np <= 1))}")
    print(f"1 < 值 <= 10: {np.sum((data_np > 1) & (data_np <= 10))}")
    print(f"10 < 值 <= 100: {np.sum((data_np > 10) & (data_np <= 100))}")
    print(f"100 < 值 <= 1000: {np.sum((data_np > 100) & (data_np <= 1000))}")
    print(f"1000 < 值 <= {threshold}: {np.sum((data_np > 1000) & (data_np <= threshold))}")
    print(f"值 > {threshold}: {abnormal_large}")


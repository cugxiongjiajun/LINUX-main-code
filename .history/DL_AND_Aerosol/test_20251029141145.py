import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import Resample_MERRA2

def read_GC_data(input_path,year,mon,day):
    f = nc.Dataset(input_path + f'resample_v_model_{year}_{mon}_{day}.nc', 'r')
    ec = f['EC_model'][:]

    return ec

if __name__=="__main__":
    input_path = '/data2/jjxiong/GC/jjxiong-resample-v/'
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
                #try:
                    lat,lon,ec_gc = read_GC_data(input_path,year,mon,day)
                    train_ec_rd.append(ec_gc)
                #except:
                #    continue
    
    data_np =  np.array(train_ec_rd)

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


   





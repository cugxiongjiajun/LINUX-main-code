# ------------------------------------

# @ project     :POST_CAL_GC
# @ Author      :JJXiong
# @ EndTime     :2025/11/18
# @ Email       :2361657963@qq.com
# @ env         :d2l_zh

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime

# ------------------------------------
def replace_abnormal_values(data, threshold=20):
    """
    将超过阈值的异常值替换为NaN
    
    Parameters:
    - data: 输入数组
    - threshold: 阈值，超过此值的将被视为异常
    """
    data_clean = data.copy()  # 创建副本，避免修改原数据
    data_clean[data_clean > threshold] = np.nan
    return data_clean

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

def get_EC_data(YEAR, EC_path):
    ec_cal_year = []
    ec_gc_year = []
    train_ec_rd = []
    year_new = []
    mon_new = []
    day_new = []
    hour_new = []
    for year in YEAR:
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
                    ec_cal,ec_gc,ec_residual = read_EC_data_day(EC_path,year,mon,day)
                    train_ec_rd.append(ec_residual)
                    ec_cal_year.append(ec_cal)
                    ec_gc_year.append(ec_gc)
                    year_new.append(year)
                    mon_new.append(mon)
                    day_new.append(day)
                    hour_new.append(range(24))
                
                except:
                    print(f"{year}-{mon}-{day}" + ' is not found !')
                    continue
    
    ec_cal_year = np.array(ec_cal_year)
    ec_gc_year = np.array(ec_gc_year)
    train_ec_rd = np.array(train_ec_rd)
    year_new = np.array(year_new)
    mon_new = np.array(mon_new)
    day_new = np.array(day_new)
    hour_new = np.array(hour_new)
    print(train_ec_rd.shape,year_new.shape,day_new.shape,hour_new.shape)
    year_new = np.tile(
        year_new.reshape(-1,1,1,1),
        (1, train_ec_rd.shape[1], train_ec_rd.shape[2], train_ec_rd.shape[3])
    )
    mon_new = np.tile(
        mon_new.reshape(-1,1,1,1),
        (1, train_ec_rd.shape[1], train_ec_rd.shape[2], train_ec_rd.shape[3])
    )
    day_new = np.tile(
        day_new.reshape(-1,1,1,1),
        (1, train_ec_rd.shape[1], train_ec_rd.shape[2], train_ec_rd.shape[3])
    )
    hour_new = np.tile(
        hour_new.reshape(train_ec_rd.shape[0], train_ec_rd.shape[1], 1, 1),
          (1, 1, train_ec_rd.shape[2], train_ec_rd.shape[3]))
    print(train_ec_rd.shape,year_new.shape,day_new.shape,hour_new.shape)

    ec_cal_year_2d = ec_cal_year.reshape(-1, 23)
    ec_gc_year_2d = ec_gc_year.reshape(-1, 23)
    train_ec_rd_2d = train_ec_rd.reshape(-1, 23)
    year_new_2d = year_new.reshape(-1)
    mon_new_2d = mon_new.reshape(-1)
    day_new_2d = day_new.reshape(-1)
    hour_new_2d = hour_new.reshape(-1)
    print(train_ec_rd_2d.shape,year_new_2d.shape)

    filtered_ec_cal_year_2d = ec_cal_year_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)]
    filtered_ec_gc_year_2d = ec_gc_year_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)]
    filtered_train_ec_rd_2d = train_ec_rd_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)]
    filtered_year_new_2d   = year_new_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_mon_new_2d   = mon_new_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_day_new_2d   = day_new_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_hour_new_2d   = hour_new_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    print(filtered_train_ec_rd_2d.shape,filtered_year_new_2d.shape)

    
    return filtered_ec_cal_year_2d, filtered_ec_gc_year_2d, filtered_train_ec_rd_2d, filtered_year_new_2d[:,0], filtered_mon_new_2d[:,0], filtered_day_new_2d[:,0], filtered_hour_new_2d[:,0]

if __name__=="__main__":
    EC_path = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC_elevation_NA/'
    YEAR = [2018]
    CAL_EC_train, GC_EC_train, RD_EC_train, year_train, mon_train, day_train, hour_train = get_EC_data(YEAR, EC_path)
    #print(CAL_EC_train.shape,GC_EC_train.shape,RD_EC_train.shape)
    print(np.unique(mon_train),np.unique(day_train),np.unique(hour_train))
    
    ##############################################################################################
    mask = CAL_EC_train >= 1e-4
    GC_EC_train_0 = np.where(mask, GC_EC_train, np.nan)
    CAL_EC_train_0 = np.where(mask, CAL_EC_train, np.nan)
    RD_EC_train_0 = calculate_residual_with_nan(GC_EC_train_0, CAL_EC_train_0)
    print('GC原始值范围:')
    print(np.nanmin(GC_EC_train))
    print(np.nanmax(GC_EC_train))
    print('去除0之后的值范围:')
    print(np.nanmin(GC_EC_train_0))
    print(np.nanmax(GC_EC_train_0))

    # 统计正值和负值的数量
    positive_count = np.sum(RD_EC_train_0 > 0)
    negative_count = np.sum(RD_EC_train_0 < 0)
    zero_count = np.sum(RD_EC_train_0 == 0)
    positive_ratio = (positive_count/(positive_count+negative_count)) * 100
    negative_ratio = (negative_count/(positive_count+negative_count)) * 100
    print('GC-CAL')
    print(f"正值数量: {positive_count}")
    print(f"负值数量: {negative_count}")
    print(f"零值数量: {zero_count}")
    print(f'正值占比: {positive_ratio} %' )
    print(f'负值占比: {negative_ratio} %' )
    
    # 统计 GC_EC_train_0 比 CAL_EC_train_0 大的情况
    gc_larger_mask = GC_EC_train_0 > CAL_EC_train_0
    gc_larger_count = np.sum(gc_larger_mask)

    # 计算占比
    total_count = positive_count+negative_count
    gc_larger_ratio = gc_larger_count / total_count * 100

    # 在这些大的里面，统计 CAL_EC_train_0 为 0 的情况
    cal_zero_in_larger_mask = gc_larger_mask & (CAL_EC_train_0 == 0)
    cal_zero_in_larger_count = np.sum(cal_zero_in_larger_mask)

    # 计算在大的情况中 CAL_EC_train_0 为 0 的占比
    cal_zero_in_larger_ratio = cal_zero_in_larger_count / gc_larger_count * 100 if gc_larger_count > 0 else 0

    print("=== 统计结果 ===")
    print(f"数组总数据点数: {total_count}")
    print(f"GC_EC_train_0 > CAL_EC_train_0 的数量: {gc_larger_count}")
    print(f"GC_EC_train_0 > CAL_EC_train_0 的占比: {gc_larger_ratio:.2f}%")
    print(f"在 GC_EC_train_0 大的情况中，CAL_EC_train_0 为 0 的数量: {cal_zero_in_larger_count}")
    print(f"在 GC_EC_train_0 大的情况中，CAL_EC_train_0 为 0 的占比: {cal_zero_in_larger_ratio:.2f}%")
    ###############################################################################################

    YEAR2 = [2018]
    CAL_EC_val, GC_EC_val, RD_EC_val, year_val, mon_val, day_val, hour_val = get_EC_data(YEAR2, EC_path)
    print(np.unique(mon_val),np.unique(day_val),np.unique(hour_val))

    OUTPUT_PATH = '/data2/jjxiong/TF_GC_outputdata/exp100_cv/'
    f = nc.Dataset(OUTPUT_PATH + 'exp100_cv_input_ec_Data' + '.nc', 'w', format='NETCDF4')
    f.createDimension('sample_train', CAL_EC_train.shape[0])
    f.createDimension('al', CAL_EC_train.shape[1])
    f.createDimension('sample_val', CAL_EC_val.shape[0])

    CAL_EC_train_var = f.createVariable('CAL_EC_train', 'f4', ('sample_train','al'))
    GC_EC_train_var = f.createVariable('GC_EC_train', 'f4', ('sample_train','al'))
    CAL_EC_val_var = f.createVariable('CAL_EC_val', 'f4', ('sample_val','al'))
    GC_EC_val_var = f.createVariable('GC_EC_val', 'f4', ('sample_val','al'))
    year_train_var = f.createVariable('year_train', 'f4', ('sample_train'))
    mon_train_var = f.createVariable('mon_train', 'f4', ('sample_train'))
    day_train_var = f.createVariable('day_train', 'f4', ('sample_train'))
    hour_train_var = f.createVariable('hour_train', 'f4', ('sample_train'))
    year_val_var = f.createVariable('year_val', 'f4', ('sample_val'))
    mon_val_var = f.createVariable('mon_val', 'f4', ('sample_val'))
    day_val_var = f.createVariable('day_val', 'f4', ('sample_val'))
    hour_val_var = f.createVariable('hour_val', 'f4', ('sample_val'))

    CAL_EC_train_var[:] = CAL_EC_train.astype(np.float32)
    GC_EC_train_var[:] = GC_EC_train.astype(np.float32)
    CAL_EC_val_var[:] = CAL_EC_val.astype(np.float32)
    GC_EC_val_var[:] = GC_EC_val.astype(np.float32)
    year_train_var [:] = year_train.astype(np.float32)
    mon_train_var [:] = mon_train.astype(np.float32)
    day_train_var [:] = day_train.astype(np.float32)
    hour_train_var [:] = hour_train.astype(np.float32)
    year_val_var [:] = year_val.astype(np.float32)
    mon_val_var [:] = mon_val.astype(np.float32)
    day_val_var [:] = day_val.astype(np.float32)
    hour_val_var [:] = hour_val.astype(np.float32)

    f.close()
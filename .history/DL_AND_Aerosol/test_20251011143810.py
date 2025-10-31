# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/9/28
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ------------------------------------

def read_GC_data(input_path,year,mon,day,t):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(input_path + f'resample-GC-{c[0]}{c[1]}{c[2]}-{t}.nc', 'r')
    ec = f['EC'][:]

    return ec

def read_CALIOP_data(CALIOP_PATH,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}.nc', 'r')
    ec_cal = f['EC'][:]
    lon = f['lon'][:]
    lat = f['lat'][:]
    al = f['al'][:]

    return lon,lat,ec_cal,al

def year_all_daily(year,t,input_path,CALIOP_PATH):
    start_date = datetime(year, 1, 1)
    end_date = datetime(year, 12, 31)
    delta = timedelta(days=1)

    all_daily_gc = []
    all_daily_cal = []
    
    date = start_date

    while date <= end_date:
        try:
            # ⚡ 先同时尝试读取两个数据
            ec_gc = read_GC_data(input_path, date.year, date.month, date.day, t)
            lon, lat, ec_cal, al = read_CALIOP_data(CALIOP_PATH, date.year, date.month, date.day)

            # 如果成功，才做后续处理
            ec_gc = np.transpose(ec_gc, (2, 1, 0))   # (33,31,24)

            # 空间平均 → 廓线 (24,)
            daily_gc = np.nanmean(ec_gc, axis=(0,1))#ec_gc[12:21,10:21,:]
            daily_cal = np.nanmean(ec_cal, axis=(0,1))#ec_cal[12:21,10:21,:]

            # 只有当 CALIOP 有有效数据时才保存
            if not np.all(np.isnan(daily_cal)):
                all_daily_gc.append(daily_gc)
                all_daily_cal.append(daily_cal)

        except FileNotFoundError:
            print(f"文件缺失: {date}")
            # ⚠️ 如果缺文件，就直接跳过，不会读取 GC
        except Exception as e:
            print(f"错误: {date}, {e}")

        date += delta

    # 转为数组 (nday, 24)
    all_daily_gc = np.array(all_daily_gc)
    all_daily_cal = np.array(all_daily_cal)

    all_daily_gc[all_daily_gc > 1] = np.nan
    all_daily_cal[all_daily_cal > 1] = np.nan

    return all_daily_gc, all_daily_cal, al
# ------------------------------------

# @ project     :Resample_GEOS-Chem
# @ Author      :JJXiong
# @ EndTime     :2025/9/29
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import profile_CALIOP_GC

# ------------------------------------

input_path = '/data2/jjxiong/GC/xiaodong-2019/'
CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
year = 2019
t = 'N'

#lon,lat,ec_cal = profile_CALIOP_GC.read_CALIOP_data(CALIOP_PATH,year,1,1,t)

start_date = datetime(year, 1, 1)
end_date = datetime(year, 12, 31)
delta = timedelta(days=1)
all_daily_cal = []
date = start_date

while date <= end_date:
    try:
        lon, lat, ec_cal, al = profile_CALIOP_GC.read_CALIOP_data(CALIOP_PATH, date.year, date.month, date.day, t)
        # 如果成功，才做后续处理
        ec_gc = np.transpose(ec_gc, (2, 1, 0))   # (33,31,24)
        # 空间平均 → 廓线 (24,)
        daily_gc = np.nanmean(ec_gc, axis=(0,1))#ec_gc[12:21,10:21,:]
        daily_cal = np.nanmean(ec_cal, axis=(0,1))#ec_cal[12:21,10:21,:]
        # 只有当 CALIOP 有有效数据时才保存
        if not np.all(np.isnan(daily_cal)):
            all_daily_cal.append(daily_cal)
    except FileNotFoundError:
        print(f"文件缺失: {date}")
        # ⚠️ 如果缺文件，就直接跳过，不会读取 GC
    except Exception as e:
        print(f"错误: {date}, {e}")

    date += delta

all_daily_cal = np.array(all_daily_cal)
all_daily_cal[all_daily_cal > 1] = np.nan
mean_cal = np.nanmean(all_daily_cal, axis=0)

q_low = 0.5
q_high = 0.9
q_low_cal = np.nanquantile(all_daily_cal, q_low, axis=0)
q_high_cal = np.nanquantile(all_daily_cal, q_high, axis=0)


plt.figure(figsize=(6,8))
plt.plot(mean_cal, al, color="blue", label="CALIOP Mean")
plt.fill_betweenx(al, q_low_cal, q_high_cal, color="blue", alpha=0.2, label=f"CALIOP {int(q_low*100)}%-{int(q_high*100)}% range")

plt.xlabel("EC")
plt.ylabel("Altitude (km)")
plt.title(f"Annual Mean EC Profiles with {int(q_low*100)}%-{int(q_high*100)}% Range (per layer)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
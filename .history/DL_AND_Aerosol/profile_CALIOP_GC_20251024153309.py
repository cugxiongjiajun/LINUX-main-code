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

def read_CALIOP_data(CALIOP_PATH,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'TF-GC-inputdata-EC-{c[0]}{c[1]}{c[2]}.nc', 'r')
    ec_cal = f['EC_cal'][:][:,:,:,:]#(时间、经度、维度、高度)
    ec_gc = f['EC_gc'][:][:,:,:,:]#(时间、经度、维度、高度)
    ec_residual = f['EC_residual'][:][:,:,:,:]#(时间、经度、维度、高度)
    lon = f['lon'][:]
    lat = f['lat'][:]
    al = f['al'][:]

    return lon,lat,np.nanmean(ec_cal,axis = 0),np.nanmean(ec_gc,axis = 0),np.nanmean(ec_residual,axis = 0),al

def year_all_daily(year,CALIOP_PATH):
    start_date = datetime(year, 1, 1)
    end_date = datetime(year, 12, 31)
    delta = timedelta(days=1)

    all_daily_gc = []
    all_daily_cal = []
    
    date = start_date

    while date <= end_date:
        try:
            # ⚡ 先同时尝试读取两个数据
            lon, lat, ec_cal,ec_gc,ec_residual, al = read_CALIOP_data(CALIOP_PATH, date.year, date.month, date.day)

           

            # 空间平均 → 廓线 (24,)   #调整经纬度
            daily_gc = np.nanmean(ec_gc,axis=(0,1))#ec_gc[12:21,10:21,:]#axis=(0,1)
            daily_cal = np.nanmean(ec_cal,axis=(0,1))#ec_cal[12:21,10:21,:]#axis=(0,1)

      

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

def plot_profiles(all_daily_gc, all_daily_cal, al, q_low=0.5, q_high=0.9):
    """
    all_daily_gc, all_daily_cal: (nday, nlev)
    al: (nlev,) 高度
    q_low, q_high: 分位数范围 (0~1)
    """

    # 年平均廓线
    mean_gc = np.nanmean(all_daily_gc, axis=0)
    mean_cal = np.nanmean(all_daily_cal, axis=0)

    # 每层的分位数
    q_low_gc = np.nanquantile(all_daily_gc, q_low, axis=0)
    q_high_gc = np.nanquantile(all_daily_gc, q_high, axis=0)
    q_low_cal = np.nanquantile(all_daily_cal, q_low, axis=0)
    q_high_cal = np.nanquantile(all_daily_cal, q_high, axis=0)

    # 画图
    plt.figure(figsize=(6,8))

    # GC
    plt.plot(mean_gc, al, color="red", label="GC Mean")
    plt.fill_betweenx(al, q_low_gc, q_high_gc, color="red", alpha=0.2, label=f"GC {int(q_low*100)}%-{int(q_high*100)}% range")

    # CALIOP
    plt.plot(mean_cal, al, color="blue", label="CALIOP Mean")
    plt.fill_betweenx(al, q_low_cal, q_high_cal, color="blue", alpha=0.2, label=f"CALIOP {int(q_low*100)}%-{int(q_high*100)}% range")

    plt.xlabel("EC")
    plt.ylabel("Altitude (km)")
    plt.title(f"Annual Mean EC Profiles with {int(q_low*100)}%-{int(q_high*100)}% Range (per layer)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def delta_plot_profiles(all_daily_gc, all_daily_cal, al, q_low=0.5, q_high=0.9):
    """
    all_daily_gc, all_daily_cal: (nday, nlev)
    al: (nlev,) 高度
    q_low, q_high: 分位数范围 (0~1)
    """

    delta = all_daily_gc - all_daily_cal

    # 年平均廓线
    mean_delta = np.nanmean(delta, axis=0)
    

    # 每层的分位数
    q_low_delta = np.nanquantile(delta, q_low, axis=0)
    q_high_delta = np.nanquantile(delta, q_high, axis=0)

    # 画图
    plt.figure(figsize=(6,8))

    
    # CALIOP
    plt.plot(mean_delta, al, color="blue", label="GC - CAL")
    plt.fill_betweenx(al, q_low_delta, q_high_delta, color="blue", alpha=0.2, label=f"CALIOP {int(q_low*100)}%-{int(q_high*100)}% range")

    plt.xlabel("EC")
    plt.ylabel("Altitude (km)")
    plt.title(f"Annual Mean EC Profiles with {int(q_low*100)}%-{int(q_high*100)}% Range (per layer)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def analyze_target_distribution(targets, mask):
    """分析目标值的分布特征"""
    # 提取有效数据
    valid_targets = targets[mask.bool()]
    
    # 计算统计量
    mean_val = valid_targets.mean().item()
    std_val = valid_targets.std().item()
    median_val = valid_targets.median().item()
    
    print(f"数据统计:")
    print(f"  均值: {mean_val:.4f}")
    print(f"  标准差: {std_val:.4f}") 
    print(f"  中位数: {median_val:.4f}")
    print(f"  95%分位数: {torch.quantile(valid_targets, 0.95):.4f}")
    
    # 可视化分布
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(valid_targets.cpu().numpy(), bins=50, alpha=0.7)
    plt.axvline(mean_val, color='r', linestyle='--', label=f'均值: {mean_val:.3f}')
    plt.axvline(mean_val + std_val, color='orange', linestyle='--', label=f'+1σ: {mean_val+std_val:.3f}')
    plt.axvline(mean_val - std_val, color='orange', linestyle='--', label=f'-1σ: {mean_val-std_val:.3f}')
    plt.legend()
    plt.title('目标值分布')
    
    plt.subplot(1, 2, 2)
    # 箱线图查看异常值
    plt.boxplot(valid_targets.cpu().numpy())
    plt.title('目标值箱线图')
    plt.show()
    
    return std_val

if __name__=="__main__":
    CALIOP_PATH = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC/'
    year = 2019
    #mon = 1
    #day = 1
    t = '*'
    #lon,lat,ec_cal,al=read_CALIOP_data(CALIOP_PATH,year,mon,day)
    #print(al.shape,ec_cal.shape)

    all_daily_gc, all_daily_cal, al = year_all_daily(year,CALIOP_PATH)
    # 绘图
    plot_profiles(all_daily_gc, all_daily_cal, al)
    #delta_plot_profiles(all_daily_gc, all_daily_cal, al)




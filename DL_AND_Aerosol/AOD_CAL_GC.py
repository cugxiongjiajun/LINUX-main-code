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

def get_v_grid():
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
    return np.array(EDG[::-1]),np.array(CEN[::-1])

def read_GC_data(input_path,year,mon,day,t):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(input_path + f'resample-GC-{c[0]}{c[1]}{c[2]}-{t}.nc', 'r')
    ec = f['EC'][:][1:24,:,:]
    return ec

def read_CALIOP_data(CALIOP_PATH,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}.nc', 'r')
    ec_cal = f['EC'][:][12:,:,:,1:24]
    lon = f['lon'][:]
    lat = f['lat'][:]
    al = f['al'][1:24]

    return lon,lat,np.nanmean(ec_cal,axis = 0),al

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
            #daily_gc = np.nanmean(ec_gc,axis=(0,1))#ec_gc[12:21,10:21,:]#axis=(0,1)
            #daily_cal = np.nanmean(ec_cal,axis=(0,1))#ec_cal[12:21,10:21,:]#axis=(0,1)

            #AOD
            daily_gc = ec_gc
            daily_cal = ec_cal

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

if __name__=="__main__":
    input_path = '/data2/jjxiong/GC/xiaodong-2019/'
    CALIOP_PATH = '/data2/jjxiong/CAL_L2_AP_4.51_70_150_0_60_resample/'
    year = 2019
    #mon = 1
    #day = 1
    t = 'N'

    #all_daily_gc, all_daily_cal, al = year_all_daily(year,t,input_path,CALIOP_PATH)
    ## 绘图
    #plot_profiles(all_daily_gc, all_daily_cal, al)

    #lon,lat,ec,al = read_CALIOP_data(CALIOP_PATH,year,mon,day)

    ################################################AOD#########################################
    all_daily_gc, all_daily_cal, al = year_all_daily(year,t,input_path,CALIOP_PATH)
    lon,lat,_,_ = read_CALIOP_data(CALIOP_PATH,year,1,1)
    # 转为数组 (nday, 24)
    all_daily_gc = np.array(all_daily_gc)
    all_daily_cal = np.array(all_daily_cal)

    al_box_edg,_ = get_v_grid()
    al_box = np.diff(al_box_edg)

    print(all_daily_gc.shape)

    #求AOD
    AOD_gc = np.nansum(np.nanmean(all_daily_gc,axis=0)*al_box[1:24][np.newaxis, np.newaxis, :],axis = 2)
    AOD_cal = np.nansum(np.nanmean(all_daily_cal,axis=0)*al_box[1:24][np.newaxis, np.newaxis, :],axis = 2)
    print(lon.shape, lat.shape, all_daily_gc.shape)
    

    # 统一色棒范围
    vmin = min(np.nanmin(AOD_gc), np.nanmin(AOD_cal))
    vmax = max(np.nanmax(AOD_gc), np.nanmax(AOD_cal))

    fig, axes = plt.subplots(1, 2, figsize=(16,6), subplot_kw={'projection': ccrs.PlateCarree()})

    
    # 左图：GC
    mesh0 = axes[0].pcolormesh(lon, lat, AOD_gc, shading='auto', cmap='rainbow', vmin=vmin, vmax=vmax)
    axes[0].add_feature(cfeature.COASTLINE)
    axes[0].add_feature(cfeature.BORDERS, linestyle=':')
    axes[0].add_feature(cfeature.LAND, facecolor='lightgray', zorder=0)
    axes[0].gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
    axes[0].set_title("AOD GC")

    # 右图：CALIOP
    mesh1 = axes[1].pcolormesh(lon, lat, AOD_cal, shading='auto', cmap='rainbow', vmin=vmin, vmax=vmax)
    axes[1].add_feature(cfeature.COASTLINE)
    axes[1].add_feature(cfeature.BORDERS, linestyle=':')
    axes[1].add_feature(cfeature.LAND, facecolor='lightgray', zorder=0)
    axes[1].gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
    axes[1].set_title("AOD CALIOP")

    # 手动创建 colorbar 位置，避免与图重叠
    cbar_ax = fig.add_axes([0.25, 0.08, 0.5, 0.03])  # [left, bottom, width, height]
    cbar = fig.colorbar(mesh1, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('AOD')

    plt.tight_layout(rect=[0, 0.1, 1, 1])  # 保留底部空间给 colorbar
    plt.show()
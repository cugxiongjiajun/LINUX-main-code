# ------------------------------------

# @ project  :calipso_L2_mdelAGL_sample
# @ Author   :JJXiong
# @ Time     :2024/8/28
# @ Email    :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import glob
import numpy as np 
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pyhdf.SD import SD
from collections import defaultdict

# ------------------------------------

def read_calipso_l2_day(year,mon,day,t='*'):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    filelist = glob.glob(f"/data2/jjxiong/CAL_L2_AP_4.51_110_120_35_45/CAL_LID_L2_05kmAPro-Standard-V4-51.{c[0]}-{c[1]}-{c[2]}*{t}_Subset.hdf")
    lon=np.array([])
    lat=np.array([])
    time=np.array([])
    surface_altitude=np.array([])
    T=None
    EC=None
    ECU=None
    EQF=None
    AVD=None
    CAD=None
    CF=None
    IGBP=None
    for filename in filelist:
        data=SD(filename)
        lon=np.hstack((lon,np.array(data.select("Longitude").get())[:,1]))
        lat = np.hstack((lat, np.array(data.select("Latitude").get())[:,1]))
        time = np.hstack((time, np.array(data.select("Profile_Time").get())[:,1]))
        surface_altitude=np.hstack((surface_altitude, np.array(data.select("Surface_Elevation_Statistics").get())[:,2]))

        if CF is None:
            CF=np.array(data.select("Cloud_Layer_Fraction").get())
        else:
            CF = np.vstack((CF, np.array(data.select("Cloud_Layer_Fraction").get())))
        if EC is None:
            EC=np.array(data.select("Extinction_Coefficient_532").get())
        else:
            EC = np.vstack((EC, np.array(data.select("Extinction_Coefficient_532").get())))
        if ECU is None:
            ECU=np.array(data.select("Extinction_Coefficient_Uncertainty_532").get())
        else:
            ECU = np.vstack((ECU, np.array(data.select("Extinction_Coefficient_Uncertainty_532").get())))
        if EQF is None:
            EQF=np.array(data.select("Extinction_QC_Flag_532").get()[:,:,0])
        else:
            EQF = np.vstack((EQF, np.array(data.select("Extinction_QC_Flag_532").get()[:,:,0])))
        if AVD is None:
             AVD=np.array(data.select("Atmospheric_Volume_Description").get()[:,:,0])
        else:
             AVD = np.vstack((AVD, np.array(data.select("Atmospheric_Volume_Description").get()[:,:,0])))
        if CAD is None:
            CAD=np.array(data.select("CAD_Score").get()[:,:,0])
        else:
            CAD = np.vstack((CAD, np.array(data.select("CAD_Score").get()[:,:,0])))
        if T is None:
            T=np.array(data.select("Temperature").get())
        else:
            T = np.vstack((T, np.array(data.select("Temperature").get())))
        if IGBP is None:
            IGBP=np.array(data.select("IGBP_Surface_Type").get())
        else:
            IGBP=np.vstack((IGBP,np.array(data.select("IGBP_Surface_Type").get())))
    
    return lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP

def get_bin(n):
    sbin = str(bin(n))[2:]
    res = sbin.zfill(16)
    return res

def quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude,range1=[114,119,36,41]):
    out_dict={}
    new_EC=np.zeros(EC.shape)
    sat_point=EC.shape[0]
    sat_level=EC.shape[1]
    for x in range(sat_point):
        if IGBP[x]==17:
            continue
        if lon[x]<range1[0]:
            continue
        if lon[x]>range1[1]:
            continue
        if lat[x]<range1[2]:
            continue
        if lat[x]>range1[3]:
            continue
        CF_QC=0
        ECU_QC=0

        for y in range(190,sat_level):
            avd=get_bin(AVD[x,y])
            elevation=sat_altitude[y]-surface_altitude[x]
            if CF_QC==1:
                continue
            if CF[x,y]>28:
                CF_QC=1
                continue
            if ECU_QC==1:
                continue
            if ECU[x,y]==99.9:
                ECU_QC=1
                continue
            if avd[-3:]=='011':
                if (avd[-12:-9]!='010') and (avd[-12:-9]!='011') and ((avd[-12:-9]!='101')) and ((avd[-12:-9]!='111'))and ((avd[-12:-9]!='110')):
                    EC[x,y]=0
                if (CAD[x,y]<-100) or (CAD[x,y]>-20):
                    continue
                if (EQF[x,y]!=0) and (EQF[x,y]!=1) and (EQF[x,y]!=18) and (EQF[x,y]!=16):
                    continue
                #if (avd[-12:-9]!='010') and (avd[-12:-9]!='110') and (avd[-12:-9]!='101') :
                #    EC[x,y]=0
                if y == sat_level - 1:
                    avd_t = get_bin(AVD[x, y - 1])
                    if sat_altitude[y] > 4 and (
                    (avd_t[-3:] == "010" and T[x, y - 1] and (avd_t[-7:-5] == "11" or avd_t[-7:-5] == "01"))):
                        continue
                    if ((avd_t[-3:] == "010" and (
                            avd_t[-12:-9] == "001" or avd_t[-12:-9] == "101" or avd_t[-12:-9] == "111"))):
                        continue
                avd_t = get_bin(AVD[x, y - 1])
                avd_b = get_bin(AVD[x, y + 1])
                if sat_altitude[y] > 4.0 and ((avd_t[-3:] == "010" and T[x, y - 1] and (
                        avd_t[-7:-5] == "11" or avd_t[-7:-5] == "01")) or (avd_b[-3:] == "010" and T[
                    x, y + 1] and (avd_b[-7:-5] == "11" or avd_b[-7:-5] == "01"))):
                    continue
                if ((avd_t[-3:] == "010" and (
                        avd_t[-12:-9] == "001" or avd_t[-12:-9] == "101" or avd_t[-12:-9] == "111")) or (
                                                  avd_b[-3:] == "010" and (
                                                  avd_b[-12:-9] == "001" or avd_b[-12:-9] == "101" or avd_b[
                                                                                                      -12:-9] == "111"))):
                    continue
                
                avd_l = get_bin(AVD[x - 1, y])
                avd_r = get_bin(AVD[x + 1, y])
                if avd[-16:-13]=='101':
                    if (avd_l[-3:]!='011') and (avd_r[-3:]!='011'):
                        continue     

            elif avd[-3:]=='001':
                if elevation>=0.25:
                    EC[x,y]=0
                else:
                    continue
            else:
                continue
            #清洁
            #if (avd[-12:-9]!='001') and (avd[-12:-9]!='100') :
            #    continue
            #灰尘
            #if  (avd[-12:-9]!='010') and (avd[-12:-9]!='111') :
            #    continue
            #污染与高烟
            #if (avd[-12:-9]!='011') and (avd[-12:-9]!='101') and (avd[-12:-9]!='110') :
            #    continue
            #高烟
            #if (avd[-12:-9]!='110') :
            #    continue
            #污染烟
            #if (avd[-12:-9]!='011') :
            #    continue
            #污染灰尘
            #if (avd[-12:-9]!='101') :
            #    continue
                
            if EC[x,y]>2:
                continue
            if EC[x,y]<0:
                continue
            if elevation<0.18:
                continue

            new_EC[x,y]+=EC[x,y]
            out_dict[elevation]=new_EC[x,y]
     
    return out_dict

def get_mon_data(year,mon):
    if mon in [1,3,5,7,8,10,12]:
        daynum=31
    elif mon in [4,6,9,11]:
        daynum=30
    else:
        if (year%4==0 & year%100!=0) | (year % 400==0):
            daynum=29
        else:
            daynum=28
    
    mon_EC_list=[]
    EC_dict={}
    for day in range(1,daynum+1):
        try:
            lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year,mon,day)
            mon_EC_list.append(quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude))
        except:
            continue
    
    num_list=len(mon_EC_list)
    counts={}
    for i in range(num_list):
        day_dict=mon_EC_list[i]
        for key,value in day_dict.items():
            if key in EC_dict:
                EC_dict[key]+=value
                counts[key]+=1
            else:
                EC_dict[key]=value
                counts[key]=1
    for key in EC_dict:
        EC_dict[key]/=counts[key]
    
    return EC_dict

def get_AGL_default():
    AGL_default=[0.014,0.042,0.070,0.099,0.129,0.161,0.196,0.235,\
                 0.277,0.325,0.377,0.436,0.501,0.573,0.654,0.744,\
                 0.843,0.954,1.077,1.213,1.364,1.531,1.716,1.921,\
                 2.147,2.396,2.670,2.972,3.303,3.665,4.062,4.495,\
                 4.966,5.479,6.035,6.632,7.268,7.934,8.619,9.306,\
                 9.974,10.606,11.187,11.716]
    AGL_default=np.array(AGL_default)
    return AGL_default

def resample_CAL_L2(dict,AGL):
    new_dict = {}
    for key in dict.keys():
        # 计算当前键与数组中每个值的绝对差
        distances = np.abs(AGL - key)
        
        # 找到最小的距离及其对应的值
        closest_value = AGL[np.argmin(distances)]
        
        # 用找到的最近的值替换字典中的键
        new_dict[closest_value] = dict[key]

    sum_dict = defaultdict(float)
    count_dict = defaultdict(int)

    for key, value in new_dict.items():
        sum_dict[key] += value  # 累加值
        count_dict[key] += 1

    average_dict = {key: sum_dict[key] / count_dict[key] for key in sum_dict}

    return average_dict

#在范围+-0.03km内的平均值
def resample_CAL_L2_1(dict,AGL):
    new_dict = {}
    
    for agl_key in AGL:
        # 找到在agl_key加减0.03范围内的原字典键
        close_keys = [key for key in dict.keys() if agl_key - 0.06 <= key <= agl_key + 0.06]
        
        if close_keys:
            # 计算这些键对应值的平均值
            avg_value = np.mean([dict[key] for key in close_keys])
            new_dict[agl_key] = avg_value

    return new_dict

def data_processing(result):
    x=[]
    y=sorted(result.keys())
    #print(y)
    for i in y:
        value=result[i]
        x.append(value)
    x=np.array(x)
    y=np.array(y)
    #print(x.shape,y.shape)
    '''window_size=450
    print(window_size)
    xs_mean=[]
    ys_mean=[]
    for i in range(0,len(x),window_size):
        x_mean=np.mean(x[i:i+window_size])
        xs_mean.append(x_mean)
        y_mean=np.mean(y[i:i+window_size])
        ys_mean.append(y_mean)
    
    if len(x)%window_size!=0:
        last_x_mean=np.mean(x[-(len(x)%window_size):])
        xs_mean[-1]=last_x_mean
        last_y_mean=np.mean(y[-(len(y)%window_size):])
        ys_mean[-1]=last_y_mean
    xs_mean=np.array(xs_mean)
    ys_mean=np.array(ys_mean)
    print(xs_mean.shape,ys_mean.shape)'''

    from scipy.signal import savgol_filter
    #xs_mean=savgol_filter(xs_mean,window_length=11,polyorder=2)

    return x,y


if __name__=="__main__":
    
    #lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP = read_calipso_l2_day(2012,7,5)
    sat_altitude=np.array(pd.read_csv("/home/jjxiong/code/CALIPSO/calipso_l2_altitude.csv")["altitude"])
    #data=quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude)
    #print(EC.shape,sat_altitude.shape,sat_altitude,len(data))

    AGL = get_AGL_default()
    data=get_mon_data(2017,7)
    data=resample_CAL_L2_1(data,AGL)
    x,y = data_processing(data)

    fig=plt.figure(figsize=(4,6))
    plt.plot(x,y)
    plt.axis([0,1,0,6])
    plt.xlabel("EC")
    plt.ylabel("Elevation[km]")
    plt.show()


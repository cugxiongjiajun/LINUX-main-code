# ------------------------------------

# @ project  :calipso_L2_AP_4.51_season
# @ Author   :JJXiong
# @ Time     :2024/1/16-19 —— 2024/8/27
# @ Email    :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import glob
import numpy as np 
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pyhdf.SD import SD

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
    jjxiong = 0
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
            jjxiong += 1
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
    
    print(EC.shape)
    return lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP

def get_bin(n):
    sbin = str(bin(n))[2:]
    res = sbin.zfill(16)
    return res

def quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude,range1=[114,119,36,41]):#[116,117,39,40] #[114,119,36,41] #[38,39,115,116]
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

def get_days_data(year,mon,start_day,end_day):
    days_EC_list=[]
    EC_dict={}
    for day in range(start_day,end_day+1):
        try:
            lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year,mon,day)
            days_EC_list.append(quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude))
        except:
            continue
    
    num_list=len(days_EC_list)
    counts={}
    for i in range(num_list):
        day_dict=days_EC_list[i]
        for key,value in day_dict.items():
            if key in EC_dict:
                EC_dict[key]+=value
                counts[key]+=1
            else:
                EC_dict[key]=value
                counts[key]=1
    for key in EC_dict:
        EC_dict[key]/=counts[key]

    start=0.18
    step=0.06
    result={}
    num_keys=int((max(EC_dict.keys())-(start-step/2))/step)+1
    #print(num_keys)
    for i in range(num_keys):
        key=round(start+(step)/2+i*step,2)
        values=[EC_dict[k] for k in EC_dict if abs(k-key)<step/2]
        if len(values) == 0:
            continue
        avg=sum(values)/len(values)
        result[key]=avg

    return result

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
    

    #print(len(EC_dict))

    start=0.18
    step=0.06
    result={}
    num_keys=int((max(EC_dict.keys())-(start-step/2))/step)+1
    #print(num_keys)
    for i in range(num_keys):
        key=round(start+(step)/2+i*step,2)
        values=[EC_dict[k] for k in EC_dict if abs(k-key)<step/2]
        if len(values) == 0:
            continue
        avg=sum(values)/len(values)
        result[key]=avg


    return result

def get_sea_data(year,sea,t='*'):
    EC_dict={}
    mon_EC_list=[]
    if sea==1:
        for mon in [3,4,5]:
            if mon in [1,3,5,7,8,10,12]:
                daynum=31
            elif mon in [4,6,9,11]:
                daynum=30
            else:
                if (year%4==0 & year%100!=0) | (year % 400==0):
                    daynum=29
                else:
                    daynum=28
            for day in range(1,daynum+1):
                try:
                    lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year,mon,day,t=t)
                    mon_EC_list.append(quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude))
                except:
                    continue
    if sea==2:
        for mon in [6,7,8]:
            if mon in [1,3,5,7,8,10,12]:
                daynum=31
            elif mon in [4,6,9,11]:
                daynum=30
            else:
                if (year%4==0 & year%100!=0) | (year % 400==0):
                    daynum=29
                else:
                    daynum=28
            for day in range(1,daynum+1):
                try:
                    lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year,mon,day,t=t)
                    mon_EC_list.append(quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude))
                except:
                    continue
    if sea==3:
        for mon in [9,10,11]:
            if mon in [1,3,5,7,8,10,12]:
                daynum=31
            elif mon in [4,6,9,11]:
                daynum=30
            else:
                if (year%4==0 & year%100!=0) | (year % 400==0):
                    daynum=29
                else:
                    daynum=28
            for day in range(1,daynum+1):
                try:
                    lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year,mon,day,t=t)
                    mon_EC_list.append(quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude))
                except:
                    continue
    if sea==4:
        for mon in [1,2]:
            if mon in [1,3,5,7,8,10,12]:
                daynum=31
            elif mon in [4,6,9,11]:
                daynum=30
            else:
                if (year%4==0 & year%100!=0) | (year % 400==0):
                    daynum=29
                else:
                    daynum=28
            for day in range(1,daynum+1):
                try:
                    lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year,mon,day,t=t)
                    mon_EC_list.append(quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude))
                except:
                    continue
        for day in range(1,32):
            try:
                lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year-1,12,day,t=t)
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

    start=0.18
    step=0.06
    result={}
    num_keys=int((max(EC_dict.keys())-(start-step/2))/step)+1
    #print(num_keys)
    for i in range(num_keys):
        key=round(start+(step)/2+i*step,2)
        values=[EC_dict[k] for k in EC_dict if abs(k-key)<step/2]
        if len(values) == 0:
            continue
        avg=sum(values)/len(values)
        result[key]=avg
    
    return result

def get_year_data(year,t='*'):
    EC_dict={}
    mon_EC_list=[]
    for mon in range(1,12):
        if mon in [1,3,5,7,8,10,12]:
            daynum=31
        elif mon in [4,6,9,11]:
            daynum=30
        else:
            if (year%4==0 & year%100!=0) | (year % 400==0):
                daynum=29
            else:
                daynum=28
        for day in range(1,daynum+1):
            try:
                lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year,mon,day,t=t)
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

    mon_EC_list12=[]
    for day in range(1,32):
        try:
            lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year-1,12,day,t=t)
            mon_EC_list12.append(quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude))
        except:
            continue
    num_list12=len(mon_EC_list12)
    for i in range(num_list12):
        day_dict=mon_EC_list12[i]
        for key,value in day_dict.items():
            if key in EC_dict:
                EC_dict[key]+=value
                counts[key]+=1
            else:
                EC_dict[key]=value
                counts[key]=1

    for key in EC_dict:
        EC_dict[key]/=counts[key] 

    #print(len(EC_dict))

    start=0.18
    step=0.06
    result={}
    num_keys=int((max(EC_dict.keys())-(start-step/2))/step)+1
    #print(num_keys)
    for i in range(num_keys):
        key=round(start+(step)/2+i*step,2)
        values=[EC_dict[k] for k in EC_dict if abs(k-key)<step/2]
        if len(values) == 0:
            continue
        avg=sum(values)/len(values)
        result[key]=avg
    
    return result

def get_test_data():
    EC_dict={}
    mon_EC_list=[]
    for year in [2011,2012,2013,2014,2015]:
        for mon in [6,7,8]:
            if mon in [1,3,5,7,8,10,12]:
                daynum=31
            elif mon in [4,6,9,11]:
                daynum=30
            else:
                if (year%4==0 & year%100!=0) | (year % 400==0):
                    daynum=29
                else:
                    daynum=28
            for day in range(1,daynum+1):
                try:
                    lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year,mon,day,t='D')
                    mon_EC_list.append(quality_control(lon,lat,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP,sat_altitude))
                except:
                    continue

    
    num_list=len(mon_EC_list)
    #print(num_list)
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

    start=0.18
    step=0.06
    result={}
    num_keys=int((max(EC_dict.keys())-(start-step/2))/step)+1
    #print(num_keys)
    for i in range(num_keys):
        key=round(start+(step)/2+i*step,2)
        values=[EC_dict[k] for k in EC_dict if abs(k-key)<step/2]
        if len(values) == 0:
            continue
        avg=sum(values)/len(values)
        result[key]=avg
    
    return result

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
    #(224, 399) (224, 399) (224, 399) (224, 399) (224, 399) (224, 399) (224, 399) (224, 1)
    #print(type(CF),type(EC),type(ECU),type(EQF),type(AVD),type(CAD),type(T),type(IGBP))
    sat_altitude=np.array(pd.read_csv("/home/jjxiong/code/CALIPSO/calipso_l2_altitude.csv")["altitude"])
    #print(sat_altitude.shape)#(399,)
    datatype=int(input('请输入要获取的数据类型：\n月数据请输入1;\n季节数据请输入2;\n年数据请输入3;\n其他时间数据请输入4;\n测试数据请输入5;\n某年季节对比图请输入6;\n季节对比图请输入7;\n2007-2022年平均请输入8;\n2007-2022年季节平均请输入9;\n2007-2022年月平均请输入10;\n输出月CSV文件请输入11;\n输出季CSV文件请输入12;\n输出月对比廓线请输入13;\n某年月对比请输入14;\n2007-2022AOD年变化请输入15;\n季节昼夜数据请输入16;\n总年昼夜数据请输入17;\n政策期间多年平均数据请输入18;\n天数据请输入19;\n夜晚CSV多年多季节数据请输入20;\n白天CSV多年多季节数据请输入21;\n2007-2022AOD月变化请输入15;\n'))

    if datatype==1:
        year=int(input('请输入需要的年份\n'))
        mon=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        result=get_mon_data(year,mon)
        x,y = data_processing(result)
    
    if datatype==2:
        year=int(input('请输入需要的年份\n'))
        sea=int(input('请输入季节(1,2,3,4分别代表春夏秋冬)'))
        result=get_sea_data(year,sea)
        x,y = data_processing(result)

    if datatype==3:
        year=int(input('请输入需要的年份\n'))
        result=get_year_data(year)
        x,y = data_processing(result)
    #print(mon_EC_list)
    #print(mon_EC_dict)
    #print(CF.shape,EC.shape,ECU.shape,EQF.shape,AVD.shape,CAD.shape,T.shape,IGBP.shape)
    
    if datatype==4:
        year=int(input('请输入需要的年份\n'))
        mon=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        start_day=int(input('请输入开始天(例:输入1代表1号)\n'))
        end_day=int(input('请输入结束天(例:输入5代表5号)\n'))
        result=get_days_data(year,mon,start_day,end_day)
        x,y = data_processing(result)

    if datatype==5:
        result=get_test_data()
        x,y = data_processing(result)

    
    if datatype==1 or datatype==2 or datatype==3 or datatype==4 or datatype==5:
        fig=plt.figure(figsize=(4,6))
        plt.plot(x,y)
        plt.axis([0,1,0,6])
        plt.xlabel("EC")
        plt.ylabel("Elevation[km]")
        if datatype==1:
            plt.title(f'{year}-{mon}-(114,119,36,41)')
        elif datatype==2:
            plt.title(f'{year}-sea-{sea}-(114,119,36,41)')
        elif datatype==3:
            plt.title(f'{year}-(114,119,36,41)')
        elif datatype==4:
            plt.title(f'{year}-{mon}-({start_day}-{end_day})(114,119,36,41)')
        elif datatype==5:
            plt.title('test')
        plt.show()
    
    if datatype==6:
        year=int(input('请输入需要的年份(2007-2022),输入提示例:2019\n'))
        result_spring=get_sea_data(year,1)
        x_spring,y_spring = data_processing(result_spring)
        result_summer=get_sea_data(year,2)
        x_summer,y_summer = data_processing(result_summer)
        result_autumn=get_sea_data(year,3)
        x_autumn,y_autumn = data_processing(result_autumn)
        result_winter=get_sea_data(year,4)
        x_winter,y_winter = data_processing(result_winter)
        

        fig=plt.figure(figsize=(4,6))
        #plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x_spring,y_spring,label='spring')
        plt.plot(x_summer,y_summer,label='summer')
        plt.plot(x_autumn,y_autumn,label='autumn')
        plt.plot(x_winter,y_winter,label='winter')
        plt.axis([0,1,0,6])
        plt.xlabel("EC_yearMean")
        plt.ylabel("Elevation[km]")
        plt.title(f'{year} Seasonal average')
        plt.legend()
        plt.show()

    if datatype==7:
        season=int(input('请输入需要的季节,输入提示例:\n1春\n2夏\n3秋\n4冬\n'))
        result_2007=get_sea_data(2007,season)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_sea_data(2008,season)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_sea_data(2009,season)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_sea_data(2010,season)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_sea_data(2011,season)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_sea_data(2012,season)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_sea_data(2013,season)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_sea_data(2014,season)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_sea_data(2015,season)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_sea_data(2016,season)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_sea_data(2017,season)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_sea_data(2018,season)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_sea_data(2019,season)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_sea_data(2020,season)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_sea_data(2021,season)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_sea_data(2022,season)
        x_2022,y_2022 = data_processing(result_2022)
        
        

        fig=plt.figure(figsize=(4,6))
        #plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x_2007,y_2007,label='2007')
        plt.plot(x_2008,y_2008,label='2008')
        plt.plot(x_2009,y_2009,label='2009')
        plt.plot(x_2010,y_2010,label='2010')
        plt.plot(x_2011,y_2011,label='2011')
        plt.plot(x_2012,y_2012,label='2012')
        plt.plot(x_2013,y_2013,label='2013')
        plt.plot(x_2014,y_2014,label='2014')
        plt.plot(x_2015,y_2015,label='2015')
        plt.plot(x_2016,y_2016,label='2016')
        plt.plot(x_2017,y_2017,label='2017')
        plt.plot(x_2018,y_2018,label='2018')
        plt.plot(x_2019,y_2019,label='2019')
        plt.plot(x_2020,y_2020,label='2020')
        plt.plot(x_2021,y_2021,label='2021')
        plt.plot(x_2022,y_2022,label='2022')
        plt.axis([0,1,0,6])
        plt.xlabel("EC_yearMean")
        plt.ylabel("Elevation[km]")
        plt.title(f'Seasonal average')
        plt.legend()
        plt.show()
    
    if datatype==8:
        result_2007=get_year_data(2007)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_year_data(2008)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_year_data(2009)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_year_data(2010)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_year_data(2011)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_year_data(2012)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_year_data(2013)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_year_data(2014)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_year_data(2015)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_year_data(2016)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_year_data(2017)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_year_data(2018)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_year_data(2019)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_year_data(2020)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_year_data(2021)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_year_data(2022)
        x_2022,y_2022 = data_processing(result_2022)

        fig=plt.figure(figsize=(4,6))
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x_2007, y_2007,color='red', label='2007-2012')
        plt.plot(x_2008, y_2008,color='red')
        plt.plot(x_2009, y_2009,color='red')
        plt.plot(x_2010, y_2010,color='red')
        plt.plot(x_2011, y_2011,color='red')
        plt.plot(x_2012, y_2012,color='red')
        plt.plot(x_2013, y_2013,color='orange', label='2013-2016(APPCAP)')
        plt.plot(x_2014, y_2014,color='orange')
        plt.plot(x_2015, y_2015,color='orange')
        plt.plot(x_2016, y_2016,color='orange')
        plt.plot(x_2017, y_2017,color='blue', label='2017-2019(3YAP)')
        plt.plot(x_2018, y_2018,color='blue')
        plt.plot(x_2019, y_2019,color='blue')
        plt.plot(x_2020, y_2020,color='green', label='2020-2022(COVID-19)')
        plt.plot(x_2021, y_2021,color='green')
        plt.plot(x_2022, y_2022,color='green')
        plt.axis([0,0.8,0,6])
        plt.xlabel("EC_yearMean")
        plt.ylabel("Elevation[km]")
        plt.title('2007-2022 Annual Mean (L2)')
        plt.legend()
        plt.savefig('/home/jjxiong/year.png')
        plt.show()
    
    if datatype==9:
        season=1
        result_2007=get_sea_data(2007,season)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_sea_data(2008,season)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_sea_data(2009,season)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_sea_data(2010,season)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_sea_data(2011,season)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_sea_data(2012,season)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_sea_data(2013,season)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_sea_data(2014,season)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_sea_data(2015,season)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_sea_data(2016,season)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_sea_data(2017,season)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_sea_data(2018,season)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_sea_data(2019,season)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_sea_data(2020,season)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_sea_data(2021,season)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_sea_data(2022,season)
        x_2022,y_2022 = data_processing(result_2022)
        x1 = (x_2007+x_2008+x_2009+x_2010+x_2011+x_2012+x_2013+x_2014+x_2015+x_2016+x_2017+x_2018+x_2019+x_2020+x_2021+x_2022)/16
        y1 = (y_2007+y_2008+y_2009+y_2010+y_2011+y_2012+y_2013+y_2014+y_2015+y_2016+y_2017+y_2018+y_2019+y_2020+y_2021+y_2022)/16

        season2=2
        result_2007=get_sea_data(2007,season2)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_sea_data(2008,season2)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_sea_data(2009,season2)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_sea_data(2010,season2)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_sea_data(2011,season2)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_sea_data(2012,season2)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_sea_data(2013,season2)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_sea_data(2014,season2)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_sea_data(2015,season2)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_sea_data(2016,season2)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_sea_data(2017,season2)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_sea_data(2018,season2)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_sea_data(2019,season2)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_sea_data(2020,season2)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_sea_data(2021,season2)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_sea_data(2022,season2)
        x_2022,y_2022 = data_processing(result_2022)
        x2 = (x_2007+x_2008+x_2009+x_2010+x_2011+x_2012+x_2013+x_2014+x_2015+x_2016+x_2017+x_2018+x_2019+x_2020+x_2021+x_2022)/16
        y2 = (y_2007+y_2008+y_2009+y_2010+y_2011+y_2012+y_2013+y_2014+y_2015+y_2016+y_2017+y_2018+y_2019+y_2020+y_2021+y_2022)/16

        season3=3
        result_2007=get_sea_data(2007,season3)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_sea_data(2008,season3)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_sea_data(2009,season3)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_sea_data(2010,season3)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_sea_data(2011,season3)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_sea_data(2012,season3)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_sea_data(2013,season3)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_sea_data(2014,season3)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_sea_data(2015,season3)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_sea_data(2016,season3)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_sea_data(2017,season3)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_sea_data(2018,season3)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_sea_data(2019,season3)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_sea_data(2020,season3)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_sea_data(2021,season3)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_sea_data(2022,season3)
        x_2022,y_2022 = data_processing(result_2022)
        x3 = (x_2007+x_2008+x_2009+x_2010+x_2011+x_2012+x_2013+x_2014+x_2015+x_2016+x_2017+x_2018+x_2019+x_2020+x_2021+x_2022)/16
        y3 = (y_2007+y_2008+y_2009+y_2010+y_2011+y_2012+y_2013+y_2014+y_2015+y_2016+y_2017+y_2018+y_2019+y_2020+y_2021+y_2022)/16

        season4=4
        result_2007=get_sea_data(2007,season4)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_sea_data(2008,season4)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_sea_data(2009,season4)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_sea_data(2010,season4)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_sea_data(2011,season4)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_sea_data(2012,season4)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_sea_data(2013,season4)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_sea_data(2014,season4)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_sea_data(2015,season4)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_sea_data(2016,season4)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_sea_data(2017,season4)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_sea_data(2018,season4)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_sea_data(2019,season4)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_sea_data(2020,season4)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_sea_data(2021,season4)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_sea_data(2022,season4)
        x_2022,y_2022 = data_processing(result_2022)
        x4 = (x_2007+x_2008+x_2009+x_2010+x_2011+x_2012+x_2013+x_2014+x_2015+x_2016+x_2017+x_2018+x_2019+x_2020+x_2021+x_2022)/16
        y4 = (y_2007+y_2008+y_2009+y_2010+y_2011+y_2012+y_2013+y_2014+y_2015+y_2016+y_2017+y_2018+y_2019+y_2020+y_2021+y_2022)/16

        

        fig=plt.figure(figsize=(4,6))
        #plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x1,y1, label='spring')
        plt.plot(x2,y2, label='summer')
        plt.plot(x3,y3, label='autumn')
        plt.plot(x4,y4, label='winter')
        plt.axis([0,0.8,0,6])
        plt.xlabel("EC_yearMean")
        plt.ylabel("Elevation[km]")
        plt.title(f'Seasonal average(2007-2022)')
        plt.legend()
        plt.show()
        plt.savefig('/home/jjxiong/seasonal_average.png')

    if datatype==10:
        mon=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        result_2007=get_mon_data(2007,mon)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_mon_data(2008,mon)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_mon_data(2009,mon)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_mon_data(2010,mon)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_mon_data(2011,mon)
        x_2011,y_2011 = data_processing(result_2011)
        result_2011=get_mon_data(2011,mon)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_mon_data(2012,mon)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_mon_data(2013,mon)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_mon_data(2014,mon)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_mon_data(2015,mon)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_mon_data(2016,mon)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_mon_data(2017,mon)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_mon_data(2018,mon)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_mon_data(2019,mon)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_mon_data(2020,mon)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_mon_data(2021,mon)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_mon_data(2022,mon)
        x_2022,y_2022 = data_processing(result_2022)
        x = (x_2007+x_2008+x_2009+x_2010+x_2011+x_2012+x_2013+x_2014+x_2015+x_2016+x_2017+x_2018+x_2019+x_2020+x_2021+x_2022)/16
        y = (y_2007+y_2008+y_2009+y_2010+y_2011+y_2012+y_2013+y_2014+y_2015+y_2016+y_2017+y_2018+y_2019+y_2020+y_2021+y_2022)/16
        
        
        

        fig=plt.figure(figsize=(4,6))
        #plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x,y,label='January')
        plt.axis([0,1,0,6])
        plt.xlabel("EC_yearMean")
        plt.ylabel("Elevation[km]")
        plt.title(f'monthly average(2007-2022)')
        plt.legend()
        plt.show()
        plt.savefig('/home/jjxiong/monthly_average_1.png')

    if datatype==11:
        year=int(input('请输入需要的年份\n'))
        mon=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        result=get_mon_data(year,mon)
        x,y = data_processing(result)

        df = pd.DataFrame({'X': x, 'Y': y})
        df.to_csv(f'/home/jjxiong/{year}-{mon}.csv', index=False)

    if datatype==12:
        #year=int(input('请输入需要的年份\n'))
        #sea=int(input('请输入季节(1,2,3,4分别代表春夏秋冬)\n'))
        for year in [2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022]:
            for sea in [1,2,3,4]:
                result=get_sea_data(year,sea)
                x,y = data_processing(result)

                df = pd.DataFrame({'X': x, 'Y': y})
                df.T.to_csv(f'/home/jjxiong/{year}-{sea}.csv', index=False, header=False)
    
    if datatype==13:
        mon1=int(input('请输入需要的第一个月份(例:输入1代表一月)\n'))
        mon2=int(input('请输入需要的第二个月份(例:输入1代表一月)\n'))
        mon3=int(input('请输入需要的第三个月份(例:输入1代表一月)\n'))


        result_2007=get_mon_data(2007,mon1)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_mon_data(2008,mon1)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_mon_data(2009,mon1)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_mon_data(2010,mon1)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_mon_data(2011,mon1)
        x_2011,y_2011 = data_processing(result_2011)
        result_2011=get_mon_data(2011,mon1)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_mon_data(2012,mon1)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_mon_data(2013,mon1)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_mon_data(2014,mon1)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_mon_data(2015,mon1)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_mon_data(2016,mon1)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_mon_data(2017,mon1)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_mon_data(2018,mon1)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_mon_data(2019,mon1)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_mon_data(2020,mon1)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_mon_data(2021,mon1)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_mon_data(2022,mon1)
        x_2022,y_2022 = data_processing(result_2022)
        x1 = (x_2007+x_2008+x_2009+x_2010+x_2011+x_2012+x_2013+x_2014+x_2015+x_2016+x_2017+x_2018+x_2019+x_2020+x_2021+x_2022)/16
        y1 = (y_2007+y_2008+y_2009+y_2010+y_2011+y_2012+y_2013+y_2014+y_2015+y_2016+y_2017+y_2018+y_2019+y_2020+y_2021+y_2022)/16

        result_2007=get_mon_data(2007,mon2)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_mon_data(2008,mon2)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_mon_data(2009,mon2)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_mon_data(2010,mon2)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_mon_data(2011,mon2)
        x_2011,y_2011 = data_processing(result_2011)
        result_2011=get_mon_data(2011,mon2)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_mon_data(2012,mon2)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_mon_data(2013,mon2)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_mon_data(2014,mon2)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_mon_data(2015,mon2)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_mon_data(2016,mon2)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_mon_data(2017,mon2)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_mon_data(2018,mon2)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_mon_data(2019,mon2)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_mon_data(2020,mon2)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_mon_data(2021,mon2)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_mon_data(2022,mon2)
        x_2022,y_2022 = data_processing(result_2022)
        x2 = (x_2007+x_2008+x_2009+x_2010+x_2011+x_2012+x_2013+x_2014+x_2015+x_2016+x_2017+x_2018+x_2019+x_2020+x_2021+x_2022)/16
        y2 = (y_2007+y_2008+y_2009+y_2010+y_2011+y_2012+y_2013+y_2014+y_2015+y_2016+y_2017+y_2018+y_2019+y_2020+y_2021+y_2022)/16

        result_2007=get_mon_data(2007,mon3)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_mon_data(2008,mon3)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_mon_data(2009,mon3)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_mon_data(2010,mon3)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_mon_data(2011,mon3)
        x_2011,y_2011 = data_processing(result_2011)
        result_2011=get_mon_data(2011,mon3)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_mon_data(2012,mon3)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_mon_data(2013,mon3)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_mon_data(2014,mon3)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_mon_data(2015,mon3)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_mon_data(2016,mon3)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_mon_data(2017,mon3)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_mon_data(2018,mon3)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_mon_data(2019,mon3)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_mon_data(2020,mon3)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_mon_data(2021,mon3)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_mon_data(2022,mon3)
        x_2022,y_2022 = data_processing(result_2022)
        x3 = (x_2007+x_2008+x_2009+x_2010+x_2011+x_2012+x_2013+x_2014+x_2015+x_2016+x_2017+x_2018+x_2019+x_2020+x_2021+x_2022)/16
        y3 = (y_2007+y_2008+y_2009+y_2010+y_2011+y_2012+y_2013+y_2014+y_2015+y_2016+y_2017+y_2018+y_2019+y_2020+y_2021+y_2022)/16

        fig=plt.figure(figsize=(4,6))
        #plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x1,y1, label='June')
        plt.plot(x2,y2, label='July')
        plt.plot(x3,y3, label='August')
        plt.axis([0,0.8,0,6])
        plt.xlabel("EC_yearMean")
        plt.ylabel("Elevation[km]")
        plt.title(f'Monthly average(2007-2022)')
        plt.legend()
        plt.show()
        plt.savefig('/home/jjxiong/Monthly_average_summer.png')

    if datatype == 14:
        year=int(input('请输入需要的年份\n'))
        mon1=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        mon2=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        mon3=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        result=get_mon_data(year,mon1)
        x1,y1 = data_processing(result)
        result=get_mon_data(year,mon2)
        x2,y2 = data_processing(result)
        result=get_mon_data(year,mon3)
        x3,y3 = data_processing(result)

        fig=plt.figure(figsize=(4,6))
        #plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x1,y1, label='June')
        plt.plot(x2,y2, label='July')
        plt.plot(x3,y3, label='August')
        plt.axis([0,0.8,0,6])
        plt.xlabel("EC_Mean")
        plt.ylabel("Elevation[km]")
        plt.title(f'Monthly average({year})')
        plt.legend()
        plt.show()
        plt.savefig('/home/jjxiong/Monthly_average_summer_2017.png')
        
    if datatype==15:
        result_2007=get_year_data(2007)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_year_data(2008)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_year_data(2009)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_year_data(2010)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_year_data(2011)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_year_data(2012)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_year_data(2013)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_year_data(2014)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_year_data(2015)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_year_data(2016)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_year_data(2017)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_year_data(2018)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_year_data(2019)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_year_data(2020)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_year_data(2021)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_year_data(2022)
        x_2022,y_2022 = data_processing(result_2022)

        AOD_2007 = np.sum(x_2007*0.06)
        AOD_2008 = np.sum(x_2008*0.06)
        AOD_2009 = np.sum(x_2009*0.06)
        AOD_2010 = np.sum(x_2010*0.06)
        AOD_2011 = np.sum(x_2011*0.06)
        AOD_2012 = np.sum(x_2012*0.06)
        AOD_2013 = np.sum(x_2013*0.06)
        AOD_2014 = np.sum(x_2014*0.06)
        AOD_2015 = np.sum(x_2015*0.06)
        AOD_2016 = np.sum(x_2016*0.06)
        AOD_2017 = np.sum(x_2017*0.06)
        AOD_2018 = np.sum(x_2018*0.06)
        AOD_2019 = np.sum(x_2019*0.06)
        AOD_2020 = np.sum(x_2020*0.06)
        AOD_2021 = np.sum(x_2021*0.06)
        AOD_2022 = np.sum(x_2022*0.06)

        x_year = [2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022]
        y_AOD = [AOD_2007,AOD_2008,AOD_2009,AOD_2010,AOD_2011,AOD_2012,AOD_2013,AOD_2014,AOD_2015,AOD_2016,AOD_2017,AOD_2018,AOD_2019,AOD_2020,AOD_2021,AOD_2022]
        #print(y_AOD)
        
        fig=plt.figure(figsize=(6,4))
        #plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x_year,y_AOD,marker='o')
        #plt.axis([0,1,0,6])
        plt.xlabel("year")
        plt.ylabel("AOD")
        plt.title(f'2007-2022 AOD')
        #plt.legend()
        plt.show()
        plt.savefig('/home/jjxiong/AOD_2007-2022.png')

    if datatype ==16 :
        sea=int(input('请输入需要的季节(1、2、3、4)\n'))
        result_D_2007=get_sea_data(2007,sea,t='D')
        x_D_2007,y_D_2007 = data_processing(result_D_2007)
        result_D_2008=get_sea_data(2008,sea,t='D')
        x_D_2008,y_D_2008 = data_processing(result_D_2008)
        result_D_2009=get_sea_data(2009,sea,t='D')
        x_D_2009,y_D_2009 = data_processing(result_D_2009)
        result_D_2010=get_sea_data(2010,sea,t='D')
        x_D_2010,y_D_2010 = data_processing(result_D_2010)
        result_D_2011=get_sea_data(2011,sea,t='D')
        x_D_2011,y_D_2011 = data_processing(result_D_2011)
        result_D_2012=get_sea_data(2012,sea,t='D')
        x_D_2012,y_D_2012 = data_processing(result_D_2012)
        result_D_2013=get_sea_data(2013,sea,t='D')
        x_D_2013,y_D_2013 = data_processing(result_D_2013)
        result_D_2014=get_sea_data(2014,sea,t='D')
        x_D_2014,y_D_2014 = data_processing(result_D_2014)
        result_D_2015=get_sea_data(2015,sea,t='D')
        x_D_2015,y_D_2015 = data_processing(result_D_2015)
        result_D_2016=get_sea_data(2016,sea,t='D')
        x_D_2016,y_D_2016 = data_processing(result_D_2016)
        result_D_2017=get_sea_data(2017,sea,t='D')
        x_D_2017,y_D_2017 = data_processing(result_D_2017)
        result_D_2018=get_sea_data(2018,sea,t='D')
        x_D_2018,y_D_2018 = data_processing(result_D_2018)
        result_D_2019=get_sea_data(2019,sea,t='D')
        x_D_2019,y_D_2019 = data_processing(result_D_2019)
        result_D_2020=get_sea_data(2020,sea,t='D')
        x_D_2020,y_D_2020 = data_processing(result_D_2020)
        result_D_2021=get_sea_data(2021,sea,t='D')
        x_D_2021,y_D_2021 = data_processing(result_D_2021)
        result_D_2022=get_sea_data(2022,sea,t='D')
        x_D_2022,y_D_2022 = data_processing(result_D_2022)
#
        result_N_2007=get_sea_data(2007,sea,t='N')
        x_N_2007,y_N_2007 = data_processing(result_N_2007)
        result_N_2008=get_sea_data(2008,sea,t='N')
        x_N_2008,y_N_2008 = data_processing(result_N_2008)
        result_N_2009=get_sea_data(2009,sea,t='N')
        x_N_2009,y_N_2009 = data_processing(result_N_2009)
        result_N_2010=get_sea_data(2010,sea,t='N')
        x_N_2010,y_N_2010 = data_processing(result_N_2010)
        result_N_2011=get_sea_data(2011,sea,t='N')
        x_N_2011,y_N_2011 = data_processing(result_N_2011)
        result_N_2012=get_sea_data(2012,sea,t='N')
        x_N_2012,y_N_2012 = data_processing(result_N_2012)
        result_N_2013=get_sea_data(2013,sea,t='N')
        x_N_2013,y_N_2013 = data_processing(result_N_2013)
        result_N_2014=get_sea_data(2014,sea,t='N')
        x_N_2014,y_N_2014 = data_processing(result_N_2014)
        result_N_2015=get_sea_data(2015,sea,t='N')
        x_N_2015,y_N_2015 = data_processing(result_N_2015)
        result_N_2016=get_sea_data(2016,sea,t='N')
        x_N_2016,y_N_2016 = data_processing(result_N_2016)
        result_N_2017=get_sea_data(2017,sea,t='N')
        x_N_2017,y_N_2017 = data_processing(result_N_2017)
        result_N_2018=get_sea_data(2018,sea,t='N')
        x_N_2018,y_N_2018 = data_processing(result_N_2018)
        result_N_2019=get_sea_data(2019,sea,t='N')
        x_N_2019,y_N_2019 = data_processing(result_N_2019)
        result_N_2020=get_sea_data(2020,sea,t='N')
        x_N_2020,y_N_2020 = data_processing(result_N_2020)
        result_N_2021=get_sea_data(2021,sea,t='N')
        x_N_2021,y_N_2021 = data_processing(result_N_2021)
        result_N_2022=get_sea_data(2022,sea,t='N')
        x_N_2022,y_N_2022 = data_processing(result_N_2022)
#
        x_D = (x_D_2007+x_D_2008+x_D_2009+x_D_2010+x_D_2011+x_D_2012+x_D_2013+x_D_2014+x_D_2015+x_D_2016+x_D_2017+x_D_2018+x_D_2019+x_D_2020+x_D_2021+x_D_2022)/16
        x_N = (x_N_2007+x_N_2008+x_N_2009+x_N_2010+x_N_2011+x_N_2012+x_N_2013+x_N_2014+x_N_2015+x_N_2016+x_N_2017+x_N_2018+x_N_2019+x_N_2020+x_N_2021+x_N_2022)/16
        y_D = (y_D_2007+y_D_2008+y_D_2009+y_D_2010+y_D_2011+y_D_2012+y_D_2013+y_D_2014+y_D_2015+y_D_2016+y_D_2017+y_D_2018+y_D_2019+y_D_2020+y_D_2021+y_D_2022)/16
        y_N = (y_N_2007+y_N_2008+y_N_2009+y_N_2010+y_N_2011+y_N_2012+y_N_2013+y_N_2014+y_N_2015+y_N_2016+y_N_2017+y_N_2018+y_N_2019+y_N_2020+y_N_2021+y_N_2022)/16
#       

        #result_D_2017=get_sea_data(2017,2,t='D')
        #x_D_2017,y_D_2017 = data_processing(result_D_2017)
        #result_N_2017=get_sea_data(2017,2,t='N')
        #x_N_2017,y_N_2017 = data_processing(result_N_2017)

        fig=plt.figure(figsize=(4,6))
        #plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x_D,y_D, label='Daytime')
        plt.plot(x_N,y_N, label='Nighttime')
        plt.axis([0,0.8,0,6])
        plt.xlabel("EC_Mean")
        plt.ylabel("Elevation[km]")
        plt.title(f'')
        plt.legend()
        plt.show()
        plt.savefig(f'/home/jjxiong/2017_2022_{sea}_DN.png')

        '''df = pd.DataFrame({'X_D': x_D, 'Y_D': y_D})
        df.to_csv(f'/home/jjxiong/D_{sea}.csv', index=False)
        df1 = pd.DataFrame({'X_N': x_N, 'Y_N': y_N})
        df1.to_csv(f'/home/jjxiong/N_{sea}.csv', index=False)'''

    if datatype ==17 :
        #result_D_2007=get_year_data(2007,t='D')
        #x_D_2007,y_D_2007 = data_processing(result_D_2007)
        #result_D_2008=get_year_data(2008,t='D')
        #x_D_2008,y_D_2008 = data_processing(result_D_2008)
        #result_D_2009=get_year_data(2009,t='D')
        #x_D_2009,y_D_2009 = data_processing(result_D_2009)
        #result_D_2010=get_year_data(2010,t='D')
        #x_D_2010,y_D_2010 = data_processing(result_D_2010)
        #result_D_2011=get_year_data(2011,t='D')
        #x_D_2011,y_D_2011 = data_processing(result_D_2011)
        #result_D_2012=get_year_data(2012,t='D')
        #x_D_2012,y_D_2012 = data_processing(result_D_2012)
        #result_D_2013=get_year_data(2013,t='D')
        #x_D_2013,y_D_2013 = data_processing(result_D_2013)
        #result_D_2014=get_year_data(2014,t='D')
        #x_D_2014,y_D_2014 = data_processing(result_D_2014)
        #result_D_2015=get_year_data(2015,t='D')
        #x_D_2015,y_D_2015 = data_processing(result_D_2015)
        #result_D_2016=get_year_data(2016,t='D')
        #x_D_2016,y_D_2016 = data_processing(result_D_2016)
        #result_D_2017=get_year_data(2017,t='D')
        #x_D_2017,y_D_2017 = data_processing(result_D_2017)
        #result_D_2018=get_year_data(2018,t='D')
        #x_D_2018,y_D_2018 = data_processing(result_D_2018)
        result_D_2019=get_year_data(2019,t='D')
        x_D_2019,y_D_2019 = data_processing(result_D_2019)
        #result_D_2020=get_year_data(2020,t='D')
        #x_D_2020,y_D_2020 = data_processing(result_D_2020)
        #result_D_2021=get_year_data(2021,t='D')
        #x_D_2021,y_D_2021 = data_processing(result_D_2021)
        #result_D_2022=get_year_data(2022,t='D')
        #x_D_2022,y_D_2022 = data_processing(result_D_2022)
##
        #result_N_2007=get_year_data(2007,t='N')
        #x_N_2007,y_N_2007 = data_processing(result_N_2007)
        #result_N_2008=get_year_data(2008,t='N')
        #x_N_2008,y_N_2008 = data_processing(result_N_2008)
        #result_N_2009=get_year_data(2009,t='N')
        #x_N_2009,y_N_2009 = data_processing(result_N_2009)
        #result_N_2010=get_year_data(2010,t='N')
        #x_N_2010,y_N_2010 = data_processing(result_N_2010)
        #result_N_2011=get_year_data(2011,t='N')
        #x_N_2011,y_N_2011 = data_processing(result_N_2011)
        #result_N_2012=get_year_data(2012,t='N')
        #x_N_2012,y_N_2012 = data_processing(result_N_2012)
        #result_N_2013=get_year_data(2013,t='N')
        #x_N_2013,y_N_2013 = data_processing(result_N_2013)
        #result_N_2014=get_year_data(2014,t='N')
        #x_N_2014,y_N_2014 = data_processing(result_N_2014)
        #result_N_2015=get_year_data(2015,t='N')
        #x_N_2015,y_N_2015 = data_processing(result_N_2015)
        #result_N_2016=get_year_data(2016,t='N')
        #x_N_2016,y_N_2016 = data_processing(result_N_2016)
        #result_N_2017=get_year_data(2017,t='N')
        #x_N_2017,y_N_2017 = data_processing(result_N_2017)
        #result_N_2018=get_year_data(2018,t='N')
        #x_N_2018,y_N_2018 = data_processing(result_N_2018)
        result_N_2019=get_year_data(2019,t='N')
        x_N_2019,y_N_2019 = data_processing(result_N_2019)
        #result_N_2020=get_year_data(2020,t='N')
        #x_N_2020,y_N_2020 = data_processing(result_N_2020)
        #result_N_2021=get_year_data(2021,t='N')
        #x_N_2021,y_N_2021 = data_processing(result_N_2021)
        #result_N_2022=get_year_data(2022,t='N')
        #x_N_2022,y_N_2022 = data_processing(result_N_2022)
##
        #x_D = (x_D_2007+x_D_2008+x_D_2009+x_D_2010+x_D_2011+x_D_2012+x_D_2013+x_D_2014+x_D_2015+x_D_2016+x_D_2017+x_D_2018+x_D_2019+x_D_2020+x_D_2021+x_D_2022)/16
        #x_N = (x_N_2007+x_N_2008+x_N_2009+x_N_2010+x_N_2011+x_N_2012+x_N_2013+x_N_2014+x_N_2015+x_N_2016+x_N_2017+x_N_2018+x_N_2019+x_N_2020+x_N_2021+x_N_2022)/16
        #y_D = (y_D_2007+y_D_2008+y_D_2009+y_D_2010+y_D_2011+y_D_2012+y_D_2013+y_D_2014+y_D_2015+y_D_2016+y_D_2017+y_D_2018+y_D_2019+y_D_2020+y_D_2021+y_D_2022)/16
        #y_N = (y_N_2007+y_N_2008+y_N_2009+y_N_2010+y_N_2011+y_N_2012+y_N_2013+y_N_2014+y_N_2015+y_N_2016+y_N_2017+y_N_2018+y_N_2019+y_N_2020+y_N_2021+y_N_2022)/16
#       

        #result_D_2017=get_sea_data(2017,2,t='D')
        #x_D_2017,y_D_2017 = data_processing(result_D_2017)
        #result_N_2017=get_sea_data(2017,2,t='N')
        #x_N_2017,y_N_2017 = data_processing(result_N_2017)

        fig=plt.figure(figsize=(4,6))
        #plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x_D_2019,y_D_2019, label='Daytime')
        plt.plot(x_N_2019,y_N_2019, label='Nighttime')
        plt.axis([0,0.8,0,6])
        plt.xlabel("EC_Mean")
        plt.ylabel("Elevation[km]")
        plt.title(f'2019')
        plt.legend()
        plt.show()
        plt.savefig('/home/jjxiong/2017_DN.png')

        '''df = pd.DataFrame({'X_D': x_D, 'Y_D': y_D})
        df.to_csv(f'/home/jjxiong/D.csv', index=False)
        df1 = pd.DataFrame({'X_N': x_N, 'Y_N': y_N})
        df1.to_csv(f'/home/jjxiong/N.csv', index=False)'''

    if datatype==18:
        result_2007=get_year_data(2007)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_year_data(2008)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_year_data(2009)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_year_data(2010)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_year_data(2011)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_year_data(2012)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_year_data(2013)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_year_data(2014)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_year_data(2015)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_year_data(2016)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_year_data(2017)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_year_data(2018)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_year_data(2019)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_year_data(2020)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_year_data(2021)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_year_data(2022)
        x_2022,y_2022 = data_processing(result_2022)

        x_2007_2012 = np.nanmean([x_2007,x_2008,x_2009,x_2010,x_2011,x_2012], axis=0)
        x_2013_2016 = np.nanmean([x_2013,x_2014,x_2015,x_2016], axis=0)
        x_2017_2019 = np.nanmean([x_2017,x_2018,x_2019], axis=0)
        x_2020_2022 = np.nanmean([x_2020,x_2021,x_2022], axis=0)

        y_2007_2012 = np.nanmean([y_2007,y_2008,y_2009,y_2010,y_2011,y_2012], axis=0)
        y_2013_2016 = np.nanmean([y_2013,y_2014,y_2015,y_2016], axis=0)
        y_2017_2019 = np.nanmean([y_2017,y_2018,y_2019], axis=0)
        y_2020_2022 = np.nanmean([y_2020,y_2021,y_2022], axis=0)

        fig=plt.figure(figsize=(4,6))
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x_2007_2012, y_2007_2012,color='red', label='2007-2012')
        plt.plot(x_2013_2016, y_2013_2016,color='orange', label='2013-2016(APPCAP)')
        plt.plot(x_2017_2019, y_2017_2019,color='blue', label='2017-2019(3YAP)')
        plt.plot(x_2020_2022, y_2020_2022,color='green', label='2020-2022(COVID-19)')
        plt.axis([0,0.8,0,6])
        plt.xlabel("EC_yearMean")
        plt.ylabel("Elevation[km]")
        plt.title('2007-2022 Multi-year Mean (L2)')
        plt.legend()
        plt.savefig('/home/jjxiong/Multi_year.png')
        plt.show()
    
    if datatype==19:
        year=int(input('请输入需要的年份\n'))
        mon=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        start_day=int(input('请输入开始天(例:输入1代表1号)\n'))
        end_day=int(input('请输入结束天(例:输入5代表5号)\n'))
        result=get_days_data(year,mon,start_day,end_day)
        x,y = data_processing(result)
        fig=plt.figure(figsize=(4,6))
        plt.plot(x,y)
        plt.axis([0,1,0,3])
        plt.xlabel("EC")
        plt.ylabel("Elevation[km]")   
        plt.title(f'{year}-{mon}_{start_day}-{end_day}')
        plt.show()
    
    if datatype==20:
        #year=int(input('请输入需要的年份\n'))
        #sea=int(input('请输入季节(1,2,3,4分别代表春夏秋冬)\n'))
        for year in [2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022]:
            for sea in [1,2,3,4]:
                result=get_sea_data(year,sea,t='N')
                x,y = data_processing(result)

                df = pd.DataFrame({'X': x, 'Y': y})
                df.T.to_csv(f'/home/jjxiong/{year}-{sea}-N.csv', index=False, header=False)
    
    if datatype==21:
        #year=int(input('请输入需要的年份\n'))
        #sea=int(input('请输入季节(1,2,3,4分别代表春夏秋冬)\n'))
        for year in [2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022]:
            for sea in [1,2,3,4]:
                result=get_sea_data(year,sea,t='D')
                x,y = data_processing(result)

                df = pd.DataFrame({'X': x, 'Y': y})
                df.T.to_csv(f'/home/jjxiong/{year}-{sea}-D.csv', index=False, header=False)

    if datatype==22:
        for year in np.arange(2007, 2021, 1):
            for mon in np.arange(1,13,1):
                result=get_mon_data(year,mon)
                x,y = data_processing(result)

        result_2007=get_year_data(2007)
        x_2007,y_2007 = data_processing(result_2007)
        result_2008=get_year_data(2008)
        x_2008,y_2008 = data_processing(result_2008)
        result_2009=get_year_data(2009)
        x_2009,y_2009 = data_processing(result_2009)
        result_2010=get_year_data(2010)
        x_2010,y_2010 = data_processing(result_2010)
        result_2011=get_year_data(2011)
        x_2011,y_2011 = data_processing(result_2011)
        result_2012=get_year_data(2012)
        x_2012,y_2012 = data_processing(result_2012)
        result_2013=get_year_data(2013)
        x_2013,y_2013 = data_processing(result_2013)
        result_2014=get_year_data(2014)
        x_2014,y_2014 = data_processing(result_2014)
        result_2015=get_year_data(2015)
        x_2015,y_2015 = data_processing(result_2015)
        result_2016=get_year_data(2016)
        x_2016,y_2016 = data_processing(result_2016)
        result_2017=get_year_data(2017)
        x_2017,y_2017 = data_processing(result_2017)
        result_2018=get_year_data(2018)
        x_2018,y_2018 = data_processing(result_2018)
        result_2019=get_year_data(2019)
        x_2019,y_2019 = data_processing(result_2019)
        result_2020=get_year_data(2020)
        x_2020,y_2020 = data_processing(result_2020)
        result_2021=get_year_data(2021)
        x_2021,y_2021 = data_processing(result_2021)
        result_2022=get_year_data(2022)
        x_2022,y_2022 = data_processing(result_2022)

        AOD_2007 = np.sum(x_2007*0.06)
        AOD_2008 = np.sum(x_2008*0.06)
        AOD_2009 = np.sum(x_2009*0.06)
        AOD_2010 = np.sum(x_2010*0.06)
        AOD_2011 = np.sum(x_2011*0.06)
        AOD_2012 = np.sum(x_2012*0.06)
        AOD_2013 = np.sum(x_2013*0.06)
        AOD_2014 = np.sum(x_2014*0.06)
        AOD_2015 = np.sum(x_2015*0.06)
        AOD_2016 = np.sum(x_2016*0.06)
        AOD_2017 = np.sum(x_2017*0.06)
        AOD_2018 = np.sum(x_2018*0.06)
        AOD_2019 = np.sum(x_2019*0.06)
        AOD_2020 = np.sum(x_2020*0.06)
        AOD_2021 = np.sum(x_2021*0.06)
        AOD_2022 = np.sum(x_2022*0.06)

        x_year = [2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022]
        y_AOD = [AOD_2007,AOD_2008,AOD_2009,AOD_2010,AOD_2011,AOD_2012,AOD_2013,AOD_2014,AOD_2015,AOD_2016,AOD_2017,AOD_2018,AOD_2019,AOD_2020,AOD_2021,AOD_2022]
        #print(y_AOD)
        
        fig=plt.figure(figsize=(6,4))
        #plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.plot(x_year,y_AOD,marker='o')
        #plt.axis([0,1,0,6])
        plt.xlabel("year")
        plt.ylabel("AOD")
        plt.title(f'2007-2022 AOD')
        #plt.legend()
        plt.show()
        plt.savefig('/home/jjxiong/AOD_2007-2022.png')
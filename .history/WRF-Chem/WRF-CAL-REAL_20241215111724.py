# ------------------------------------

# @ project  :WRF-CAL-AP
# @ Author   :JJXiong
# @ Time     :2024/8/25
# @ Email    :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import glob
import numpy as np 
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pyhdf.SD import SD
from wrf import getvar,to_np,ALL_TIMES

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
    

    


    return EC_dict

def get_sea_data(year,sea):
    EC_dict={}
    mon_EC_list=[]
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

def get_year_data(year):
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

    mon_EC_list12=[]
    for day in range(1,32):
        try:
            lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year-1,12,day)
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

    print(len(EC_dict))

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

def resample_CAL_L2_1(dict,AGL):
    new_dict = {}
    
    for agl_key in AGL:
        # 找到在agl_key加减0.03范围内的原字典键
        close_keys = [key for key in dict.keys() if agl_key - 0.03 <= key <= agl_key + 0.03]
        
        if close_keys:
            # 计算这些键对应值的平均值
            avg_value = np.mean([dict[key] for key in close_keys])
            new_dict[agl_key] = avg_value

    return new_dict

def get_AGL_default():
    AGL_default=[0.014,0.042,0.070,0.099,0.129,0.161,0.196,0.235,\
                 0.277,0.325,0.377,0.436,0.501,0.573,0.654,0.744,\
                 0.843,0.954,1.077,1.213,1.364,1.531,1.716,1.921,\
                 2.147,2.396,2.670,2.972,3.303,3.665,4.062,4.495,\
                 4.966,5.479,6.035,6.632,7.268,7.934,8.619,9.306,\
                 9.974,10.606,11.187,11.716]
    AGL_default=np.array(AGL_default)

    AGL_default2 = [0.34801391,0.3755092, 0.40330541,0.43186525,0.46172529,0.49356741
                    ,0.52811664,0.56603712,0.60793263,0.65445459,0.7062335, 0.76391679
                    ,0.82817304,0.89969409,0.97934848,1.06800389,1.16656804,1.27615058
                    ,1.39785063,1.53292894,1.68279147,1.84889936,2.03286886,2.23639369
                    ,2.46134734,2.70977807,2.98379064,3.28564048,3.61785865,3.98304558
                    ,4.3838644, 4.82306576,5.30329466,5.82674313,6.39463425,7.00653505
                    ,7.65948439,8.34636593,9.05433273,9.76576519,10.45950031,11.11402512
                    ,11.71482468,12.25725651]

    return AGL_default

def read_WF_data(inpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inpath + filename , "r")
    EC550 = to_np(getvar(data,"EXTCOF55",timeidx=ALL_TIMES, method="cat"))
    height_agl = to_np(getvar(data, "height_agl"))
    lat = to_np(getvar(data, "lat"))
    lon = to_np(getvar(data, "lon")) 
    HGT = to_np(getvar(data,"HGT"))
    z = to_np(getvar(data,'z'))
    
    EC550 = np.nanmean(EC550,axis=0)
    #calculate GMP(离地位势高度)
    '''GMP = np.zeros(EC550.shape)
    for t in range(EC550.shape[0]):
            for i in range(EC550.shape[2]):
                for j in range(EC550.shape[3]):
                    GMP[t,((EC550.shape[1]) - 1),i,j] = (PH[t,(EC550-1).shape[1],i,j] + PHB[t,(EC550-1).shape[1],i,j]) / 9.81 - HGT[t,i,j]
    for t in range(EC550.shape[0]):
        for k in range((EC550.shape[1]-1)):
            for i in range(EC550.shape[2]):
                for j in range(EC550.shape[3]):
                    GMP[t,k,i,j] = (((PH[t,k,i,j] + PH[t,k+1,i,j]) / 2) + ((PHB[t,k,i,j] + PHB[t,k+1,i,j]) / 2)) / 9.81 - HGT[t,i,j]'''

    return EC550,height_agl/1000,lat,lon

def read_WF_data_2(inpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_00:00:00")
    data = nc.Dataset(inpath + filename , "r")
    EC550 = to_np(getvar(data,"EXTCOF55",timeidx=ALL_TIMES, method="cat"))
    height_agl = to_np(getvar(data, "height_agl"))
    lat = to_np(getvar(data, "lat"))
    lon = to_np(getvar(data, "lon")) 
    HGT = to_np(getvar(data,"HGT"))
    z = to_np(getvar(data,'z'))
    
    EC550 = np.nanmean(EC550,axis=0)
    #calculate GMP(离地位势高度)
    '''GMP = np.zeros(EC550.shape)
    for t in range(EC550.shape[0]):
            for i in range(EC550.shape[2]):
                for j in range(EC550.shape[3]):
                    GMP[t,((EC550.shape[1]) - 1),i,j] = (PH[t,(EC550-1).shape[1],i,j] + PHB[t,(EC550-1).shape[1],i,j]) / 9.81 - HGT[t,i,j]
    for t in range(EC550.shape[0]):
        for k in range((EC550.shape[1]-1)):
            for i in range(EC550.shape[2]):
                for j in range(EC550.shape[3]):
                    GMP[t,k,i,j] = (((PH[t,k,i,j] + PH[t,k+1,i,j]) / 2) + ((PHB[t,k,i,j] + PHB[t,k+1,i,j]) / 2)) / 9.81 - HGT[t,i,j]'''

    return EC550,height_agl/1000,lat,lon

def choose_LL_data(EC,lat,lon,range=(114,119,36,41)):
    lat[(lat < range[2]) & (lat > range[3])] = np.nan
    lon[(lon < range[0]) & (lon > range[1])] = np.nan
    nan_mask = np.isnan(lat) | np.isnan(lon)
    nan_mask_3d = np.repeat(nan_mask[np.newaxis,:,:],EC.shape[0],axis=0)
    #print(nan_mask_3d.shape,EC.shape)
    EC[nan_mask_3d] = np.nan

    return EC

def AGL_EC(AGL, EC):
    df = pd.DataFrame({
        'AGL': AGL.ravel(),
        'EC': EC.ravel()
    })

    # Remove NaN values
    df = df.dropna()

    # Group by AGL and calculate mean EC
    result = df.groupby('AGL').mean().to_dict()['EC']
    
    return result

def get_AGL_EC_2(EC):
    AGL_default=get_AGL_default()
    EC=np.nanmean(EC,axis=(1,2))

    return AGL_default,EC

def get_AL(AGL):
    pass

def get_AGL_EC(AGL_EC):
    start = 0.18
    step = 0.06
    edges = np.arange(start - step / 2, max(AGL_EC.keys()) + step / 2, step)
    
    # Prepare result array
    result = np.zeros(len(edges))
    counts = np.zeros(len(edges))
    
    AGL_keys = np.array(list(AGL_EC.keys()))
    EC_values = np.array(list(AGL_EC.values()))
    
    for i, edge in enumerate(edges):
        mask = (AGL_keys >= edge - step / 2) & (AGL_keys < edge + step / 2)
        if mask.any():
            result[i] = np.mean(EC_values[mask])
            counts[i] = np.sum(mask)
    
    # Remove entries with zero counts
    valid = counts > 0
    AGL = edges[valid]
    EC = result[valid]
    
    return EC, AGL

#def save_EC_AGL_day_figure(year,mon,day,input_path,output_path):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    EC,AGL,lat,lon=read_WF_data(input_path,year,mon,day)
    EC=choose_LL_data(EC,lat,lon)
    agl_ec=AGL_EC(AGL,EC)
    ec,agl=get_AGL_EC(agl_ec)
    #print(agl,len(ec),len(agl))

    plt.figure(figsize=(4,6))
    plt.plot(ec,agl)
    plt.axis([0,1,0,6])
    plt.xlabel("EC(km-1)")
    plt.ylabel("Altitude[km]")
    plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-EC')
    filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-EC.png'
    plt.savefig(output_path + filename)

def resample_WRFChem_1(dict,AGL):
    new_dict = {}
    
    for agl_key in AGL:
        # 找到在agl_key加减0.03范围内的原字典键
        close_keys = [key for key in dict.keys() if agl_key - 0.03 <= key <= agl_key + 0.03]
        
        if close_keys:
            # 计算这些键对应值的平均值
            avg_value = np.mean([dict[key] for key in close_keys])
            new_dict[agl_key] = avg_value

    return new_dict

def save_EC_AGL_day_figure(year,mon,day,input_path,output_path):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    EC,AGL,lat,lon=read_WF_data(input_path,year,mon,day)
    EC=choose_LL_data(EC,lat,lon)
    agl_ec=AGL_EC(AGL,EC)
    ec,agl=get_AGL_EC(agl_ec)



    plt.figure(figsize=(4,6))
    plt.plot(ec,agl)
    plt.axis([0,1,0,6])
    plt.xlabel("EC(km-1)")
    plt.ylabel("Altitude[km]")
    plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-EC')
    filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-EC.png'
    plt.savefig(output_path + filename)

def save_EC_AGL_mon_figure(year,mon,input_path,output_path):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    ec=[]
    for day in range(2,31):
        EC,AGL,lat,lon=read_WF_data(input_path,year,mon,day)
        EC=choose_LL_data(EC,lat,lon)
        agl_ec=AGL_EC(AGL,EC)
        ec_day,agl_day=get_AGL_EC(agl_ec)
        ec.append(ec_day)
    ec=np.stack(ec)
    ec=np.nanmean(ec,axis=0)
    agl=agl_day



    plt.figure(figsize=(4,6))
    plt.plot(ec,agl)
    plt.axis([0,1,0,6])
    plt.xlabel("EC(km-1)")
    plt.ylabel("Altitude[km]")
    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-EC')
    filename=f'{c[0]}-{c[1]}-WRF-Chem-EC.png'
    plt.savefig(output_path + filename)

def save_EC_AGL_day_figure_2(year,mon,day,input_path,output_path):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    EC,AGL,lat,lon=read_WF_data(input_path,year,mon,day)
    EC=choose_LL_data(EC,lat,lon)
    agl,ec=get_AGL_EC_2(EC)

    plt.figure(figsize=(4,6))
    plt.plot(ec,agl)
    plt.axis([0,1,0,6])
    plt.xlabel("EC(km-1)")
    plt.ylabel("Altitude[km]")
    plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-EC')
    filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-EC.png'
    plt.savefig(output_path + filename)

def save_EC_AGL_mon_figure_2(year,mon,input_path,output_path):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    ec=[]
    for day in range(2,31):
        EC,AGL,lat,lon=read_WF_data(input_path,year,mon,day)
        EC=choose_LL_data(EC,lat,lon)
        agl_day,ec_day=get_AGL_EC_2(EC)
        ec.append(ec_day)
    ec=np.stack(ec)
    ec=np.nanmean(ec,axis=0)
    #print(ec.shape)
    agl=agl_day

    

    plt.figure(figsize=(4,6))
    plt.plot(ec,agl)
    plt.axis([0,1,0,6])
    plt.xlabel("EC(km-1)")
    plt.ylabel("Altitude[km]")
    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-EC')
    filename=f'{c[0]}-{c[1]}-WRF-Chem-EC.png'
    plt.savefig(output_path + filename)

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
'''EXTCOF55\XLAT\XLONG'''

def WRF_section(year,mon,input_path):
    ec=[]
    for day in range(1,31):
        print(day)
        days_EC_list=[]
        EC_dict={}
        try:
            lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year,mon,day)
            print(EC[EC != -9999.0])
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
    
        data=resample_CAL_L2_1(EC_dict,agl)
        x_cal,y_cal = data_processing(data)

        if x_cal.shape != (0,):
            EC_day,AGL,lat,lon=read_WF_data(input_path,year,mon,day)
            EC_day=choose_LL_data(EC_day,lat,lon)
            ec.append(EC_day)
    ec=np.stack(ec)
    ec=np.nanmean(ec,axis=0)
    data = AGL_EC(AGL,ec)
    result = resample_WRFChem_1(data,agl)
    x_wrf,y_wrf = data_processing(result)

    return x_wrf,y_wrf

if __name__=="__main__":
    #(224, 399) (224, 399) (224, 399) (224, 399) (224, 399) (224, 399) (224, 399) (224, 1)
    #print(type(CF),type(EC),type(ECU),type(EQF),type(AVD),type(CAD),type(T),type(IGBP))
    sat_altitude=np.array(pd.read_csv("/home/jjxiong/code/CALIPSO/calipso_l2_altitude.csv")["altitude"])
    #print(sat_altitude.shape)#(399,)
    #datatype=int(input('请输入要获取的数据类型：\n月数据请输入1;\n季节数据请输入2;\n年数据请输入3;\n其他时间数据请输入4;\n测试数据请输入5;\n'))
    datatype = 1
    agl = get_AGL_default()

    if datatype==1:
        #year=int(input('请输入需要的年份\n'))
        #mon=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        year=2017
        mon=7
        result=get_mon_data(year,mon)
        data=resample_CAL_L2_1(result,agl)
        x_cal_re,y_cal_re = data_processing(data)
        #print(x_cal_re,y_cal_re)
        
    
    if datatype==2:
        year=int(input('请输入需要的年份\n'))
        sea=int(input('请输入季节(1,2,3,4分别代表春夏秋冬)'))
        result=get_sea_data(year,sea)
        data=resample_CAL_L2_1(result,agl)
        x_cal,y_cal = data_processing(data)
        print(x_cal,y_cal)

    if datatype==3:
        year=int(input('请输入需要的年份\n'))
        result=get_year_data(year)
    #print(mon_EC_list)
    #print(mon_EC_dict)
    #print(CF.shape,EC.shape,ECU.shape,EQF.shape,AVD.shape,CAD.shape,T.shape,IGBP.shape)
    
    if datatype==4:
        year=int(input('请输入需要的年份\n'))
        mon=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        start_day=int(input('请输入开始天(例:输入1代表1号)\n'))
        end_day=int(input('请输入结束天(例:输入5代表5号)\n'))
        result=get_days_data(year,mon,start_day,end_day)

    if datatype==5:
        result=get_test_data()

    #WRF-Chem
    year = 2017
    mon = 7
    #xs_mean=savgol_filter(xs_mean,window_length=11,polyorder=2)
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    
    ec=[]
    for day in range(1,31):
        print(day)
        days_EC_list=[]
        EC_dict={}
        try:
            lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP=read_calipso_l2_day(year,mon,day)
            print(EC[EC != -9999.0])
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
    
        data=resample_CAL_L2_1(EC_dict,agl)
        x_cal,y_cal = data_processing(data)

        if x_cal.shape != (0,):
            EC_day,AGL,lat,lon=read_WF_data(input_path,year,mon,day)
            EC_day=choose_LL_data(EC_day,lat,lon)
            ec.append(EC_day)
    ec=np.stack(ec)
    ec=np.nanmean(ec,axis=0)
    data = AGL_EC(AGL,ec)
    result = resample_WRFChem_1(data,agl)
    x_wrf,y_wrf = data_processing(result)



    input_path1="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    ec1=[]
    for day in range(1,31):
        EC_day1,AGL1,lat1,lon1=read_WF_data(input_path1,year,mon,day)
        EC_day1=choose_LL_data(EC_day1,lat1,lon1)
        ec1.append(EC_day1)
    ec1=np.stack(ec1)
    ec1=np.nanmean(ec1,axis=0)
    data1 = AGL_EC(AGL1,ec1)
    result1 = resample_WRFChem_1(data1,agl)
    x_wrf1,y_wrf1 = data_processing(result1)
            

    fig=plt.figure(figsize=(4,6))
    plt.plot(x_cal_re,y_cal_re,label='CALIOP')
    plt.plot(x_wrf,y_wrf,color='blue',label='CONTROL_SECTION')
    plt.plot(x_wrf1,y_wrf1,color='orange',label='CONTROL_ALL')
    #plt.plot(x_wrf2,y_wrf2,color='green',label='Z01')
    plt.axis([0,0.5,0,6])
    plt.xlabel("EC(km-1)")
    plt.ylabel("Elevation[km]")
    if datatype==1:
        #plt.title(f'{year}-{mon}-(114,119,36,41)')
        plt.title('')
    elif datatype==2:
        plt.title(f'{year}-sea-{sea}-(114,119,36,41)')
    elif datatype==3:
        plt.title(f'{year}-(114,119,36,41)')
    elif datatype==4:
        plt.title(f'{year}-{mon}-({start_day}-{end_day})(114,119,36,41)')
    elif datatype==5:
        plt.title('test')
    plt.legend()
    plt.show()
    #plt.savefig('/home/jjxiong/cal_wrf.png')
# ------------------------------------

# @ project     :WRF-Chem-EC
# @ Author      :JJXiong
# @ EndTime     :2024/4/3
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import glob
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
import pandas as pd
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


def read_WF_data(inpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inpath + filename, "r")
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

def get_mon_EC_dict(year,mon):
    if mon in [1,3,5,7,8,10,12]:
        daynum=31
    elif mon in [4,6,9,11]:
        daynum=30
    else:
        if (year%4==0 & year%100!=0) | (year % 400==0):
            daynum=29
        else:
            daynum=28
    sat_altitude=np.array(pd.read_csv("/home/jjxiong/code/CALIPSO/calipso_l2_altitude.csv")["altitude"])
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

def get_AGL_EC(AGL_EC,year,mon):

    EC_dict = get_mon_EC_dict(year,mon)

    start=0.18
    step=0.06
    result_CAL={}
    result_WRF={}
    num_keys=int((max(EC_dict.keys())-(start-step/2))/step)+1

    for i in range(num_keys):
        key=round(start+(step)/2+i*step,2)
        values=[EC_dict[k] for k in EC_dict if abs(k-key)<step/2]
        if len(values) == 0:
            continue
        avg=sum(values)/len(values)
        result_CAL[key]=avg
    
    for i in range(num_keys):
        key=round(start+i*step,2)
        values=[AGL_EC[k] for k in AGL_EC if abs(k-key)<step/2]
        if len(values) == 0:
            continue
        avg=sum(values)/len(values)
        result_WRF[key]=avg
    
    EC=[]
    AGL=sorted(result_WRF.keys())
    for i in AGL:
        value=result_WRF[i]
        EC.append(value)
    EC=np.array(EC)
    AGL=np.array(AGL)


    return result_CAL,EC,AGL

def data_processing(result):
    x=[]
    y=sorted(result.keys())
    #print(y)
    for i in y:
        value=result[i]
        x.append(value)
    x=np.array(x)
    y=np.array(y)
    print(x.shape,y.shape)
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

def save_EC_AGL_resample(year,mon,input_path_WRF,output_path):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    ec=[]
    for day in range(2,31):
        EC,AGL,lat,lon=read_WF_data(input_path_WRF,year,mon,day)
        EC=choose_LL_data(EC,lat,lon)
        agl_ec=AGL_EC(AGL,EC)
        result_CAL,ec_day,agl_day=get_AGL_EC(agl_ec,year,mon)
        ec.append(ec_day)
    ec=np.stack(ec)
    ec=np.nanmean(ec,axis=0)
    print(ec.shape,agl_day.shape)

    x_CAL,y_CAL = data_processing(result_CAL)

    plt.figure(figsize=(4,6))
    plt.plot(ec,agl_day)
    plt.plot(x_CAL,y_CAL)
    plt.axis([0,1,0,6])
    plt.xlabel("EC(km-1)")
    plt.ylabel("Elevation[km]")
    plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-EC')
    filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-EC.png'
    plt.show()
     

if __name__=="__main__":
    year=2012
    mon=7
    input_path_WRF="/data3/jjxiong/WRF-Chem/WRF-3.9/run-03/"
    output_path="/data2/jjxiong/WRF_postprocessing/WRF_resample/"
    save_EC_AGL_resample(year,mon,input_path_WRF,output_path)
# ------------------------------------

# @ project     :WRF-Chem-LANDUSE-EC
# @ Author      :JJXiong
# @ EndTime     :2025/5/29
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
import pandas as pd
from scipy.integrate import simps
from pathlib import Path
from scipy import stats

# ------------------------------------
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
    data = nc.Dataset(inpath + filename, "r")
    EC550 = to_np(getvar(data,"EXTCOF55",timeidx=ALL_TIMES, method="cat"))
    height_agl = to_np(getvar(data, "height_agl"))
    lat = to_np(getvar(data, "lat"))
    lon = to_np(getvar(data, "lon")) 
    HGT = to_np(getvar(data,"HGT"))
    z = to_np(getvar(data,'z'))
    LANDUSE = to_np(getvar(data,"LU_INDEX",timeidx=ALL_TIMES, method="cat"))#[13:24,:,:,:]
    EC550 = np.nanmean(EC550,axis=0)
    return EC550,height_agl/1000,lat,lon,LANDUSE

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

def landuse_ec(input_path,agl,year,mon):
    ec_urban=[]
    ec_water=[]
    ec_other=[]
    for day in range(1,31):
        EC_day,AGL,lat,lon,LANDUSE=read_WF_data(input_path,year,mon,day)
        EC_day=choose_LL_data(EC_day,lat,lon)
        LANDUSE = choose_LL_data(LANDUSE,lat,lon)[0,:,:]
         # 创建分类掩码
        mask_urban = (LANDUSE == 1)       # 城区掩码
        mask_water = (LANDUSE == 16)      # 水体掩码
        mask_other = ~(mask_urban | mask_water)  # 其他区域掩码
        # 将掩码扩展为与EC相同的维度
        mask_urban_3d = np.repeat(mask_urban[np.newaxis, :, :], 44, axis=0)
        mask_water_3d = np.repeat(mask_water[np.newaxis, :, :], 44, axis=0)
        mask_other_3d = np.repeat(mask_other[np.newaxis, :, :], 44, axis=0)
        # 应用掩码获取分类数据
        EC_urban = np.where(mask_urban_3d, EC_day, np.nan)   # 城区EC值
        EC_water = np.where(mask_water_3d, EC_day, np.nan)   # 水体EC值
        EC_other = np.where(mask_other_3d, EC_day, np.nan)   # 非城区EC值
        ec_urban.append(EC_urban)
        ec_water.append(EC_water)
        ec_other.append(EC_other)
    ec_urban=np.stack(ec_urban)
    ec_water=np.stack(ec_water)
    ec_other=np.stack(ec_other)
    ec_urban=np.nanmean(ec_urban,axis=0)
    ec_water=np.nanmean(ec_water,axis=0)
    ec_other=np.nanmean(ec_other,axis=0)
    data_urban = AGL_EC(AGL,ec_urban)
    data_water = AGL_EC(AGL,ec_water)
    data_other = AGL_EC(AGL,ec_other)
    result_urban = resample_WRFChem_1(data_urban,agl)
    result_water = resample_WRFChem_1(data_water,agl)
    result_other = resample_WRFChem_1(data_other,agl)
    x_urban,y_urban = data_processing(result_urban)
    x_water,y_water = data_processing(result_water)
    x_other,y_other = data_processing(result_other)

    return x_urban,y_urban,x_water,y_water,x_other,y_other


if __name__=="__main__":
    year=2017
    mon=7
    agl = get_AGL_default()

    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    x_urban,y_urban,x_water,y_water,x_other,y_other = landuse_ec(input_path,agl,year,mon)
    
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-37/"
    x1_urban,y1_urban,x1_water,y1_water,x1_other,y1_other = landuse_ec(input_path,agl,year,mon)

    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-44/"
    x2_urban,y2_urban,x2_water,y2_water,x2_other,y2_other = landuse_ec(input_path,agl,year,mon)



    fig=plt.figure(figsize=(4,6))
    #plt.plot(x_cal,y_cal,label='CALIOP',color='red')
    plt.plot(x_urban,y_urban,color='blue',label='CONTROL(FNL2017)')
    plt.plot(x_urban1,y_urban1,color='orange',label='FNL2012')
    plt.plot(x_urban2,y_urban2,color='green',label='FNL2020')
    plt.axis([0,0.5,0,6])
    plt.xlabel(r"EC [km$^{-1}$]", fontsize=11)
    plt.ylabel("Elevation [km]",fontsize=11)
    plt.title('')
    plt.legend()
    plt.show()





    


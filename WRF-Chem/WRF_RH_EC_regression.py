# ------------------------------------

# @ project     :WRF-Chem-RH-EC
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
from scipy.integrate import simpson


# ------------------------------------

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
    RH = to_np(getvar(data,"rh",timeidx=ALL_TIMES, method="cat"))#[13:24,:,:,:]

    return EC550,height_agl/1000,lat,lon,RH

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

def choose_LL_data(EC,lat,lon,range=(114,119,36,41)):
    lat[(lat < range[2]) & (lat > range[3])] = np.nan
    lon[(lon < range[0]) & (lon > range[1])] = np.nan
    nan_mask = np.isnan(lat) | np.isnan(lon)
    nan_mask_3d = np.repeat(nan_mask[np.newaxis,:,:],EC.shape[1],axis=0)
    nan_mask_4d = np.repeat(nan_mask_3d[np.newaxis,:,:,:],EC.shape[0],axis=0)
    #print(nan_mask_4d.shape)
    #print(nan_mask_3d.shape,EC.shape)
    EC[nan_mask_4d] = np.nan

    return EC

def RH_EC_1h(agl,input_path,year,mon):
    ec=[]
    rh=[]
    for day in range(2,31):
        EC,h,lat,lon,RH = read_WF_data(input_path,year,mon,day)
        EC = choose_LL_data(EC,lat,lon)[:,12:22,:,:]
        RH = choose_LL_data(RH,lat,lon)[:,12:22,:,:]
        EC = np.nanmean(EC,axis=(2,3))
        RH = np.nanmean(RH,axis=(2,3))
        EC_integrated = simpson(EC, x=agl, axis=1)
        RH_integrated = simpson(RH, x=agl, axis=1)

        for hour in range(0,24):
            ec.append(EC_integrated[hour])
            rh.append(RH_integrated[hour])
    return  np.array(ec), np.array(rh)

def RH_EC_area(agl,input_path,year,mon):
    ec=[]
    rh=[]
    for day in range(2,31):
        EC,h,lat,lon,RH = read_WF_data(input_path,year,mon,day)
        EC = choose_LL_data(EC,lat,lon)[:,12:22,:,:]
        RH = choose_LL_data(RH,lat,lon)[:,12:22,:,:]
        h =h[12:22,:,:]
        EC = np.nanmean(EC,axis=(0))
        RH = np.nanmean(RH,axis=(0))
        print(EC.shape,h.shape)
        EC_integrated = simpson(EC, x=h, axis=0)
        RH_integrated = simpson(RH, x=h, axis=0)
        #print(EC_integrated.shape)

        for lat in range(0,111):
            for lon in range(0,111):
                ec.append(EC_integrated[lat,lon])
                rh.append(RH_integrated[lat,lon])
    return  np.array(ec), np.array(rh)

def linear_regression_scipy(x, y):
    """
    使用SciPy进行简单线性回归
    参数:
        x: 自变量数组 (rh)
        y: 因变量数组 (ec)
    返回:
        字典包含: 斜率, 截距, R值, P值, 标准误, R平方
    """
    # 执行线性回归
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    
    # 计算R平方
    r_squared = r_value**2
    
    return {
        'slope': slope,
        'intercept': intercept,
        'r_value': r_value,
        'p_value': p_value,
        'std_err': std_err,
        'r_squared': r_squared
    }

if __name__=="__main__":
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    year=2017
    mon=7
    agl = get_AGL_default()[12:22]

    #EC,h,lat,lon,RH = read_WF_data(input_path,year,mon,3)
    ec,rh = RH_EC_1h(agl,input_path,year,mon)

    print(ec.shape,rh.shape)
    df = pd.DataFrame({'ec': ec, 'rh': rh})
    df.to_csv(f'/home/jjxiong/ec_rh_1h.csv', index=False)
    
    linear_regression_scipy(rh,ec)
    # 使用示例
    result = linear_regression_scipy(ec, rh)
    print(f"回归方程: rh = {result['slope']:.4f} * ec + {result['intercept']:.4f}")
    print(f"R平方: {result['r_squared']:.4f}, P值: {result['p_value']:.4g}")


    
    

        
        
        

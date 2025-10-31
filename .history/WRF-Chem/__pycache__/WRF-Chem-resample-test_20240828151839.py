# ------------------------------------

# @ project     :WRF-Chem-EC
# @ Author      :JJXiong
# @ EndTime     :2024/4/3
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
import pandas as pd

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
    
    print(EC550.shape)
    EC550 = np.nanmean(EC550,axis=0)
    print(EC550.shape)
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
    print(EC.shape)

    return EC

import numpy as np
from collections import defaultdict

def AGL_EC(AGL, EC):
    # 将AGL和EC展平为一维数组
    AGL_flat = AGL.flatten()
    EC_flat = EC.flatten()

    # 使用字典来累积每个键的值及其计数
    new_AGL_EC = defaultdict(float)
    counts = defaultdict(int)
    
    for key, value in zip(AGL_flat, EC_flat):
        if not np.isnan(value):
            new_AGL_EC[key] += value
            counts[key] += 1
    
    # 计算每个键的平均值
    for key in new_AGL_EC:
        new_AGL_EC[key] /= counts[key]
    
    return dict(new_AGL_EC)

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

def save_EC_AGL_resample(year,mon,day,input_path,output_path):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    EC,AGL,lat,lon=read_WF_data(input_path,year,mon,day)
    EC=choose_LL_data(EC,lat,lon)
    agl_ec=AGL_EC(AGL,EC)
    ec,agl=get_AGL_EC(agl_ec)
    print(ec.shape,agl.shape,lon.shape,lat.shape)

    plt.figure(figsize=(4,6))
    plt.plot(ec,agl)
    plt.axis([0,1,0,6])
    plt.xlabel("EC(km-1)")
    plt.ylabel("Altitude[km]")
    plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-EC')
    filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-EC.png'
    plt.show()
     

if __name__=="__main__":
    year=2012
    mon=7
    day=20
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-03/"
    output_path="/data2/jjxiong/WRF_postprocessing/WRF_resample/"
    save_EC_AGL_resample(year,mon,day,input_path,output_path)
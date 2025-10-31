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

def AGL_EC(AGL,EC):
    AGL_EC = {}
    for i in range(AGL.shape[0]):
        for j in range(AGL.shape[1]):
            for k in range(AGL.shape[2]):
                key = AGL[i, j, k]
                value = EC[i, j, k]
                if np.isnan(value):
                    continue
                AGL_EC[key] = value
    new_AGL_EC = {}
    counts = {}
    for key,value in AGL_EC.items():
        if key in new_AGL_EC:
            new_AGL_EC[key] += value
            counts[key] += 1
        else:
            new_AGL_EC[key] = value
            counts[key] = 1
    for key in new_AGL_EC:
        new_AGL_EC[key] /= counts[key]

    
    return new_AGL_EC

def get_AGL_EC(AGL_EC):
    start=0.18
    step=0.06
    result={}
    num_keys=int((max(AGL_EC.keys())-(start-step/2))/step)+1
    for i in range(num_keys):
        key=round(start+(step)/2+i*step,2)
        values=[AGL_EC[k] for k in AGL_EC if abs(k-key)<step/2]
        if len(values) == 0:
            continue
        avg=sum(values)/len(values)
        result[key]=avg

    EC=[]
    AGL=sorted(result.keys())
    for i in AGL:
        value=result[i]
        EC.append(value)
    EC=np.array(EC)
    AGL=np.array(AGL)

    return EC,AGL

def save_EC_AGL_resample(year,mon,day,input_path,output_path):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    EC,AGL,lat,lon=read_WF_data(input_path,year,mon,day)
    EC=choose_LL_data(EC,lat,lon)
    agl_ec=AGL_EC(AGL,EC)
    ec,agl=get_AGL_EC(agl_ec)
    print(ec.shape)

    filename = f"WRF_Chem_resample_{year}_{mon}_{day}.nc"
    newfile = nc.Dataset(filename, 'w', format='NETCDF4')
    newfile.createDimension('longitude', size=lon.shape[0])
    newfile.createDimension('latitude', size=lat.shape[0])
    newfile.createDimension('level_model', size=ec[0])
     

if __name__=="__main__":
    year=2012
    mon=7
    day=2
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    output_path="/data2/jjxiong/WRF_postprocessing/WRF_resample/"
    save_EC_AGL_resample(year,mon,day,input_path,output_path)
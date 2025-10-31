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
import Nio
from wrf import getvar,to_np,ALL_TIMES


# ------------------------------------

def get_AGL_default():
    AGL_default=[0.014,0.042,0.070,0.099,0.129,0.161,0.196,0.235,\
                 0.277,0.325,0.377,0.436,0.501,0.573,0.654,0.744,\
                 0.843,0.954,1.077,1.213,1.364,1.531,1.716,1.921,\
                 2.147,2.396,2.670,2.972,3.303,3.665,4.062,4.495,\
                 4.966,5.479,6.035,6.632,7.268,7.934,8.619,9.306,\
                 9.974,10.606,11.187,11.716]
    AGL_default=np.array(AGL_default)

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

def get_AGL_EC_2(EC):
    AGL_default=get_AGL_default()
    EC=np.nanmean(EC,axis=(1,2))

    return AGL_default,EC

def get_AL(AGL):
    pass

def get_AGL_EC(AGL_EC):

    start=0.18
    step=0.06
    result={}
    num_keys=int((max(AGL_EC.keys())-(start-step/2))/step)+1
    for i in range(num_keys):
        key=round(start+i*step,2)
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

def get_mon_2(year,mon,input_path,output_path):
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

    return agl,ec


'''EXTCOF55\XLAT\XLONG'''

if __name__=="__main__":
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-03/"
    output_path="/data2/jjxiong/figure/WRF-Chem/resample/run03/"
    year=2012
    mon=7

    #天数据
    #for day in range(1,31):
    #    save_EC_AGL_day_figure_2(year,mon,day,input_path,output_path_day)
    #    print(f"{year}-{mon}-{day}-saved")

    #月数据
    #save_EC_AGL_mon_figure_2(year,mon,input_path,output_path_day)
    
    #月数据
    #save_EC_AGL_mon_figure_2(year,mon,input_path,output_path)

    #天数据
    #save_EC_AGL_day_figure(year,mon,1,input_path,output_path_day)

    #EC,AGL,lat,lon,hgt,z=read_WF_data(input_path,year,mon,1)
    #AGL=np.nanmean(AGL,axis=(1,2))
    #print(np.round(AGL,decimals=3))
    #print(AGL[:,50,50],hgt[50,50],z[:,50,50])

    #对比
    input_path_run03 = "/data3/jjxiong/WRF-Chem/WRF-3.9/run-03/"
    input_path_run04 = '/data3/jjxiong/WRF-Chem/WRF-3.9/run-04/'
    output_path_comparison = '/data2/jjxiong/figure/WRF-Chem/comparison'

    agl , ec03 = get_mon_2(year,mon,input_path_run03)
    agl , ec04 = get_mon_2(year,mon,input_path_run04)

    import CAL_L2_AP as CAL

    result = CAL.get_mon_data(year,mon)
    x=[]
    y=sorted(result.keys())
    #print(y)
    for i in y:
        value=result[i]
        x.append(value)
    x=np.array(x)
    y=np.array(y)

    plt.figure(figsize=(4,6))
    plt.plot(ec03,agl,'g',label='YSU')
    plt.plot(ec04,agl,'r',label='MYNN2')
    plt.plot(x,y,'b',label='CAL')
    plt.title('WRF-Chem_PBL_comparison_201207')
    plt.axis([0,1,0,6])
    plt.xlabel("EC_month_Mean")
    plt.ylabel("Altitude[km]")
    plt.legend()
    filename='WRF-Chem_PBL_comparison_201207'
    plt.savefig(output_path_comparison + filename)

    


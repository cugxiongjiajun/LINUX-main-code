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
from scipy.integrate import simps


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

def resample_WRFChem_1(dict,AGL):
    new_dict = {}
    
    for agl_key in AGL:
        # 找到在agl_key加减0.03范围内的原字典键
        close_keys = [key for key in dict.keys() if agl_key - 0.06 <= key <= agl_key + 0.06]
        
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

if __name__=="__main__":
    for runs in ['run-33','run-35','run-36','run-37','run-38','run-39','run-40','run-42','run-43','run-44']:
        input_path=f"/data3/jjxiong/WRF-Chem/WRF-3.9/{runs}/"
        output_path="/data2/jjxiong/figure/WRF-Chem/resample_level/run32_AGL/"
        year=2017
        mon=7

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

        #天数据
        #for day in range(1,31):
        #    save_EC_AGL_day_figure_2(year,mon,day,input_path,output_path_day)
        #    print(f"{year}-{mon}-{day}-saved")

        #月数据
        #save_EC_AGL_mon_figure_2(year,mon,input_path,output_path_day)

        #月数据
        #save_EC_AGL_mon_figure(year,mon,input_path,output_path)

        #天数据
        #save_EC_AGL_day_figure(year,mon,1,input_path,output_path_day)

        #EC,AGL,lat,lon,hgt,z=read_WF_data(input_path,year,mon,1)
        #AGL=np.nanmean(AGL,axis=(1,2))
        #print(np.round(AGL,decimals=3))
        #print(AGL[:,50,50],hgt[50,50],z[:,50,50])
        '''ec=[]
        agl = get_AGL_default()
        for day in range(1,31):
            EC_day,AGL,lat,lon=read_WF_data(input_path,year,mon,day)
            EC_day=choose_LL_data(EC_day,lat,lon)
            ec.append(EC_day)
        print("ec",len(ec))
        ec=np.stack(ec)
        print(ec.shape)
        ec=np.nanmean(ec,axis=0)
        print(ec.shape)
        data = AGL_EC(AGL,ec)
        result = resample_WRFChem_1(data,agl)
        x,y = data_processing(result)

        d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
        b = str(d)
        c = b.split('-')'''

        #plt.figure(figsize=(4,6))
        #plt.plot(x,y)
        #plt.axis([0,1,0,6])
        #plt.xlabel("EC(km-1)")
        #plt.ylabel("Altitude[km]")
        #plt.title(f'{c[0]}-{c[1]}-WRF-Chem-EC')
        #filename=f'{c[0]}-{c[1]}-WRF-Chem-EC.png'
        ##plt.savefig(output_path + filename)
        #plt.show()

        df = pd.DataFrame({'X': x, 'Y': y})
        df.to_csv(f'/home/jjxiong/{runs}.csv', index=False)

    #print(y[:12])
    #area1 = simps(x[:12], y[:12])
    #print(area1)
#
    #print(y[12:22])
    #area2 = simps(x[12:22], y[12:22])
    #print(area2)
#
#
    #print(y[22:24])
    #area3 = simps(x[22:24], y[22:24])
    #print(area3)
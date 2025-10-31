# ------------------------------------

# @ project     :T and RH
# @ Author      :JJXiong
# @ EndTime     :2024/10/21
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
import pandas as pd
from WRF_Chem import get_AGL_default,choose_LL_data,resample_WRFChem_1,data_processing,AGL_EC
from scipy.integrate import simps

# ------------------------------------

def read_WF_data(inpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inpath + filename, "r")
    lat = to_np(getvar(data, "lat"))
    lon = to_np(getvar(data, "lon"))
    T = to_np(getvar(data,"tk")) - 273.15
    RH = to_np(getvar(data,"rh"))
    #WIND_W = to_np(getvar(data,"CLDFRA2"))
    #WIND_W = to_np(getvar(data,"wa"))
    #WIND_W = to_np(getvar(data,"tv")) -273.15 - T
    #WIND_W = to_np(getvar(data,"tk")) - 273.15
    #WIND_W = to_np(getvar(data,"rh",timeidx=ALL_TIMES, method="cat"))[13:24,:,:,:]
    WIND_W = to_np(getvar(data,"tk",timeidx=ALL_TIMES, method="cat"))[13:24,:,:,:]- 273.15#[13:24,:,:,:]
    print(WIND_W.shape)
    height_agl = to_np(getvar(data, "height_agl"))
    

    return lat,lon,T,RH,height_agl/1000,np.nanmean(WIND_W,axis=0)

if __name__=="__main__":
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    input_path2="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33-review2/"
    input_path3="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33-review3/"
    year=2017
    mon=7

    T = []
    RH = []
    WIND_W1 = []
    WIND_W2 = []
    WIND_W3 = []
    agl = get_AGL_default()
    for day in range(2,31):
        lat,lon,T_day,RH_day,AGL,WIND_W1_day = read_WF_data(input_path,year,mon,day)
        lat,lon,T_day,RH_day,AGL,WIND_W2_day = read_WF_data(input_path2,year,mon,day)
        lat,lon,T_day,RH_day,AGL,WIND_W3_day = read_WF_data(input_path3,year,mon,day)
        T_day=choose_LL_data(T_day,lat,lon)
        T.append(T_day)
        RH_day=choose_LL_data(RH_day,lat,lon)
        RH.append(RH_day)
        WIND_W1_day=choose_LL_data(WIND_W1_day,lat,lon)
        WIND_W1.append(WIND_W1_day)
        WIND_W2_day=choose_LL_data(WIND_W2_day,lat,lon)
        WIND_W2.append(WIND_W2_day)
        WIND_W3_day=choose_LL_data(WIND_W3_day,lat,lon)
        WIND_W3.append(WIND_W3_day)
    T = np.stack(T)
    RH = np.stack(RH)
    WIND_W1 = np.stack(WIND_W1)
    WIND_W2 = np.stack(WIND_W2)
    WIND_W3 = np.stack(WIND_W3)
    T = np.nanmean(T,axis=0)
    RH = np.nanmean(RH,axis=0)
    WIND_W1 = np.nanmean(WIND_W1,axis=0)
    WIND_W2 = np.nanmean(WIND_W2,axis=0)
    WIND_W3 = np.nanmean(WIND_W3,axis=0)
    DATA_T = AGL_EC(AGL,T)
    DATA_RH = AGL_EC(AGL,RH)
    print(AGL.shape,WIND_W1.shape)
    DATA_WIND_W1 = AGL_EC(AGL,WIND_W1)
    DATA_WIND_W2 = AGL_EC(AGL,WIND_W2)
    DATA_WIND_W3 = AGL_EC(AGL,WIND_W3)
    RESULT_T = resample_WRFChem_1(DATA_T,agl)
    RESULT_RH = resample_WRFChem_1(DATA_RH,agl)
    RESULT_WIND_W1 = resample_WRFChem_1(DATA_WIND_W1,agl)
    RESULT_WIND_W2 = resample_WRFChem_1(DATA_WIND_W2,agl)
    RESULT_WIND_W3 = resample_WRFChem_1(DATA_WIND_W3,agl)
    x_T,y_T = data_processing(RESULT_T)
    x_RH,y_RH = data_processing(RESULT_RH)
    x_WIND_W1,y_WIND_W1 = data_processing(RESULT_WIND_W1)
    x_WIND_W2,y_WIND_W2 = data_processing(RESULT_WIND_W2)
    x_WIND_W3,y_WIND_W3 = data_processing(RESULT_WIND_W3)

    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')

    #调试以下改变T and RH
    #print(np.sum(x_RH[:34])/34)
    #print(y_RH)
    #print(y_RH[:34])

    

    plt.figure(figsize=(4,6))
    plt.plot(x_WIND_W1,y_WIND_W1,color='blue',label = 'CONTROL(FNL2017)')
    plt.plot(x_WIND_W2,y_WIND_W2,color='orange',label = 'FNL2012')
    plt.plot(x_WIND_W3,y_WIND_W3,color='green',label = 'FNL2020')
    #plt.axis([18,29,0,2])
    #plt.axis([1,3,0,2])
    plt.axis([-20,30,0,6])
    #plt.axis([40,80,0,6])
    #plt.axis([-0.005,0.01,0,6])
    #plt.axis([0,0.1,0,6])
    #plt.xlabel("RH(%))")
    plt.xlabel("T [℃]",fontsize=11)
    plt.ylabel("Elevation [km]",fontsize=11)
    #plt.title(f'{c[0]}-{c[1]}-WRF-Chem-Potential Temperature')
    plt.title(f'T')
    #plt.title(f'T')
    filename=f'{c[0]}-{c[1]}-WRF-Chem-Dew Point Temperature.png'
    #plt.savefig(output_path + filename)
    plt.legend()
    plt.show()

    #保存为CSV
    #df = pd.DataFrame({'R': x_RH, 'H': y_RH})
    #df.to_csv(f'/home/jjxiong/RH-{runs}.csv', index=False)

    #求面积
    '''print(y_WIND_W3[:12])
    area1 = simps(x_WIND_W3[:12], y_WIND_W3[:12])
    print(area1)

    print(y_WIND_W3[12:22])
    area2 = simps(x_WIND_W3[12:22], y_WIND_W3[12:22])
    print(area2)


    print(y_WIND_W3[22:24])
    area3 = simps(x_WIND_W3[22:24], y_WIND_W3[22:24])
    print(area3)'''



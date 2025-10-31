# ------------------------------------

# @ project     :WRF-Chem-species-EC
# @ Author      :JJXiong
# @ EndTime     :2024/6/7
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
from scipy.integrate import simps
import os

# ------------------------------------

'''
PM2_5_DRY(ug m^-3);PM10(ug m^-3);

so2(ppmv);sulf(ppmv);no2(ppmv);no(ppmv);o3(ppmv);hno3(ppmv);
h2o2(ppmv);ald(ppmv);hcho(ppmv);op1(ppmv);op2(ppmv);ora1(ppmv);
ora2(ppmv);nh3(ppmv);n2o5(ppmv);no3(ppmv);pan(ppmv);eth(ppmv);
co(ppmv);ol2(ppmv);olt(ppmv);oli(ppmv);tol(ppmv);xyl(ppmv);hono(ppmv);
hno4(ppmv);ket(ppmv);mgly(ppmv);onit(ppmv);csl(ppmv);iso(ppmv);
ho(ppmv);ho2(ppmv);hcl(ppmv);ch3o2(ppmv);ethp(ppmv);ch3oh(ppmv);
c2h5oh(ppmv);par(ppmv);to2(ppmv);cro(ppmv);open(ppmv);op3(ppmv);
c2o3(ppmv);ro2(ppmv);ano2(ppmv);nap(ppmv);xo2(ppmv);xpar(ppmv);
isoprd(ppmv);isopp(ppmv);isopn(ppmv);isopo2(ppmv);

so4_a01(ug/kg-dryair);no3_a01(ug/kg-dryair);cl_a01(ug/kg-dryair);
nh4_a01(ug/kg-dryair);na_a01(ug/kg-dryair);oin_a01(ug/kg-dryair);
oc_a01(ug/kg-dryair);bc_a01(ug/kg-dryair);hysw_a01(ug/kg-dryair);
water_a01(ug/kg-dryair);num_a01(/kg-dryair);so4_a02(ug/kg-dryair);
no3_a02(ug/kg-dryair);cl_a02(ug/kg-dryair);nh4_a02(ug/kg-dryair);
na_a02(ug/kg-dryair);oin_a02(ug/kg-dryair);oc_a02(ug/kg-dryair);
bc_a02(ug/kg-dryair);hysw_a02(ug/kg-dryair);water_a02(ug/kg-dryair);
num_a02(/kg-dryair);so4_a03(ug/kg-dryair);no3_a03(ug/kg-dryair);
cl_a03(ug/kg-dryair);nh4_a03(ug/kg-dryair);na_a03(ug/kg-dryair);
oin_a03(ug/kg-dryair);oc_a03(ug/kg-dryair);bc_a03(ug/kg-dryair);
hysw_a03(ug/kg-dryair);water_a03(ug/kg-dryair);num_a03(/kg-dryair);
so4_a04(ug/kg-dryair);no3_a04(ug/kg-dryair);cl_a04(ug/kg-dryair);
nh4_a04(ug/kg-dryair);na_a04(ug/kg-dryair);oin_a04(ug/kg-dryair);
oc_a04(ug/kg-dryair);bc_a04(ug/kg-dryair);hysw_a04(ug/kg-dryair);
water_a04(ug/kg-dryair);num_a04(/kg-dryair);

so4_cw01(ug/kg-dryair);no3_cw01(ug/kg-dryair);cl_cw01(ug/kg-dryair);
nh4_cw01(ug/kg-dryair);na_cw01(ug/kg-dryair);oin_cw01(ug/kg-dryair);
oc_cw01(ug/kg-dryair);bc_cw01(ug/kg-dryair);num_cw01(/kg-dryair);
so4_cw02(ug/kg-dryair);no3_cw02(ug/kg-dryair);cl_cw02(ug/kg-dryair);
nh4_cw02(ug/kg-dryair);na_cw02(ug/kg-dryair);oin_cw02(ug/kg-dryair);
oc_cw02(ug/kg-dryair);bc_cw02(ug/kg-dryair);num_cw02(/kg-dryair);
so4_cw03(ug/kg-dryair);no3_cw03(ug/kg-dryair);cl_cw03(ug/kg-dryair);
nh4_cw03(ug/kg-dryair);na_cw03(ug/kg-dryair);oin_cw03(ug/kg-dryair);
oc_cw03(ug/kg-dryair);bc_cw03(ug/kg-dryair);num_cw03(/kg-dryair);
so4_cw04(ug/kg-dryair);no3_cw04(ug/kg-dryair);cl_cw04(ug/kg-dryair);
nh4_cw04(ug/kg-dryair);na_cw04(ug/kg-dryair);oin_cw04(ug/kg-dryair);
oc_cw04(ug/kg-dryair);bc_cw04(ug/kg-dryair);num_cw04(/kg-dryair);

PM2_5_DRY(ug m^-3);PM10(ug m^-3);
'''

def get_AGL_default():
    AGL_default=[0.014,0.042,0.070,0.099,0.129,0.161,0.196,0.235,\
                 0.277,0.325,0.377,0.436,0.501,0.573,0.654,0.744,\
                 0.843,0.954,1.077,1.213,1.364,1.531,1.716,1.921,\
                 2.147,2.396,2.670,2.972,3.303,3.665,4.062,4.495,\
                 4.966,5.479,6.035,6.632,7.268,7.934,8.619,9.306,\
                 9.974,10.606,11.187,11.716]
    AGL_default=np.array(AGL_default)

    return AGL_default

def read_WF_data(inputpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename = (f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inputpath + filename, "r")
    
    #Sulfate, aerosol, ug/kg-dryair
    so4_a01 = to_np(getvar(data,"so4_a01",timeidx=ALL_TIMES, method="cat"))
    so4_a02 = to_np(getvar(data,"so4_a02",timeidx=ALL_TIMES, method="cat"))
    so4_a03 = to_np(getvar(data,"so4_a03",timeidx=ALL_TIMES, method="cat"))
    so4_a04 = to_np(getvar(data,"so4_a04",timeidx=ALL_TIMES, method="cat"))
    so4_a = so4_a01 + so4_a02 + so4_a03 +so4_a04
    so4_a = np.nanmean(so4_a,axis=0)

    #Nitrate, aerosol, ug/kg-dryair
    no3_a01 = to_np(getvar(data,"no3_a01",timeidx=ALL_TIMES, method="cat"))
    no3_a02 = to_np(getvar(data,"no3_a02",timeidx=ALL_TIMES, method="cat"))
    no3_a03 = to_np(getvar(data,"no3_a03",timeidx=ALL_TIMES, method="cat"))
    no3_a04 = to_np(getvar(data,"no3_a04",timeidx=ALL_TIMES, method="cat"))
    no3_a = no3_a01 + no3_a02 + no3_a03 + no3_a04
    no3_a = np.nanmean(no3_a,axis=0)

    #Chloride, aerosol, ug/kg-dryair
    cl_a01 = to_np(getvar(data,"cl_a01",timeidx=ALL_TIMES, method="cat"))
    cl_a02 = to_np(getvar(data,"cl_a02",timeidx=ALL_TIMES, method="cat"))
    cl_a03 = to_np(getvar(data,"cl_a03",timeidx=ALL_TIMES, method="cat"))
    cl_a04 = to_np(getvar(data,"cl_a04",timeidx=ALL_TIMES, method="cat"))
    cl_a = cl_a01 + cl_a02 + cl_a03 + cl_a04
    cl_a = np.nanmean(cl_a,axis=0)

    #Ammonium, aerosol, ug/kg-dryair
    nh4_a01 = to_np(getvar(data,"nh4_a01",timeidx=ALL_TIMES, method="cat"))
    nh4_a02 = to_np(getvar(data,"nh4_a02",timeidx=ALL_TIMES, method="cat"))
    nh4_a03 = to_np(getvar(data,"nh4_a03",timeidx=ALL_TIMES, method="cat"))
    nh4_a04 = to_np(getvar(data,"nh4_a04",timeidx=ALL_TIMES, method="cat"))
    nh4_a = nh4_a01 + nh4_a02 + nh4_a03 + nh4_a04
    nh4_a = np.nanmean(nh4_a,axis=0)
    
    #Sodium, aerosol, ug/kg-dryair
    na_a01 = to_np(getvar(data,"na_a01",timeidx=ALL_TIMES, method="cat"))
    na_a02 = to_np(getvar(data,"na_a02",timeidx=ALL_TIMES, method="cat"))
    na_a03 = to_np(getvar(data,"na_a03",timeidx=ALL_TIMES, method="cat"))
    na_a04 = to_np(getvar(data,"na_a04",timeidx=ALL_TIMES, method="cat"))
    na_a = na_a01 + na_a02 + na_a03 + na_a04
    na_a = np.nanmean(na_a,axis=0)

    #Other inorganics, aerosol, ug/kg-dryair
    oin_a01 = to_np(getvar(data,"oin_a01",timeidx=ALL_TIMES, method="cat"))
    oin_a02 = to_np(getvar(data,"oin_a02",timeidx=ALL_TIMES, method="cat"))
    oin_a03 = to_np(getvar(data,"oin_a03",timeidx=ALL_TIMES, method="cat"))
    oin_a04 = to_np(getvar(data,"oin_a04",timeidx=ALL_TIMES, method="cat"))
    oin_a = oin_a01 + oin_a02 + oin_a03 + oin_a04
    oin_a = np.nanmean(oin_a,axis=0)

    #Organic carbon, aerosol, ug/kg-dryair
    oc_a01 = to_np(getvar(data,"oc_a01",timeidx=ALL_TIMES, method="cat"))
    oc_a02 = to_np(getvar(data,"oc_a02",timeidx=ALL_TIMES, method="cat"))
    oc_a03 = to_np(getvar(data,"oc_a03",timeidx=ALL_TIMES, method="cat"))
    oc_a04 = to_np(getvar(data,"oc_a04",timeidx=ALL_TIMES, method="cat"))
    oc_a = oc_a01 + oc_a02 +oc_a03 + oc_a04
    oc_a = np.nanmean(oc_a,axis=0)

    #Black carbon, aerosol, ug/kg-dryair
    bc_a01 = to_np(getvar(data,"bc_a01",timeidx=ALL_TIMES, method="cat"))
    bc_a02 = to_np(getvar(data,"bc_a02",timeidx=ALL_TIMES, method="cat"))
    bc_a03 = to_np(getvar(data,"bc_a03",timeidx=ALL_TIMES, method="cat"))
    bc_a04 = to_np(getvar(data,"bc_a04",timeidx=ALL_TIMES, method="cat"))
    bc_a = bc_a01 + bc_a02 + bc_a03 + bc_a04
    bc_a = np.nanmean(bc_a,axis=0)

    #Hysteresis water, aerosol, ug/kg-dryair
    hysw_a01 = to_np(getvar(data,"hysw_a01",timeidx=ALL_TIMES, method="cat"))
    hysw_a02 = to_np(getvar(data,"hysw_a02",timeidx=ALL_TIMES, method="cat"))
    hysw_a03 = to_np(getvar(data,"hysw_a03",timeidx=ALL_TIMES, method="cat"))
    hysw_a04 = to_np(getvar(data,"hysw_a04",timeidx=ALL_TIMES, method="cat"))
    hysw_a = hysw_a01 + hysw_a02 + hysw_a03 + hysw_a04
    hysw_a = np.nanmean(hysw_a,axis=0)

    #Water, aerosol, ug/kg-dryair
    water_a01 = to_np(getvar(data,"water_a01",timeidx=ALL_TIMES, method="cat"))
    water_a02 = to_np(getvar(data,"water_a02",timeidx=ALL_TIMES, method="cat"))
    water_a03 = to_np(getvar(data,"water_a03",timeidx=ALL_TIMES, method="cat"))
    water_a04 = to_np(getvar(data,"water_a04",timeidx=ALL_TIMES, method="cat"))
    water_a = water_a01 + water_a02 + water_a03 + water_a04
    water_a = np.nanmean(water_a,axis=0)

    #Number, aerosol, /kg-dryair
    num_a01 = to_np(getvar(data,"num_a01",timeidx=ALL_TIMES, method="cat"))
    num_a02 = to_np(getvar(data,"num_a02",timeidx=ALL_TIMES, method="cat"))
    num_a03 = to_np(getvar(data,"num_a03",timeidx=ALL_TIMES, method="cat"))
    num_a04 = to_np(getvar(data,"num_a04",timeidx=ALL_TIMES, method="cat"))
    num_a = num_a01 + num_a02 + num_a03 + num_a04
    num_a = np.nanmean(num_a,axis=0)

    #pm2.5, aerosol, ug m^-3
    pm25 = to_np(getvar(data,"PM2_5_DRY",timeidx=ALL_TIMES, method="cat"))
    pm25 = np.nanmean(pm25,axis=0)

    #pm10, aerosol, ug m^-3
    pm10 = to_np(getvar(data,"PM10",timeidx=ALL_TIMES, method="cat"))
    pm10 = np.nanmean(pm10,axis=0)    

    height_agl = to_np(getvar(data, "height_agl"))
    lat = to_np(getvar(data, "lat"))
    lon = to_np(getvar(data, "lon")) 

    return height_agl/1000,lat,lon,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10

def read_WF_data_bin(inputpath,year,mon,day,bins):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename = (f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inputpath + filename, "r")
    
    #Sulfate, aerosol, ug/kg-dryair
    so4_a = to_np(getvar(data,f"so4_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    so4_a = np.nanmean(so4_a,axis=0)

    #Nitrate, aerosol, ug/kg-dryair
    no3_a = to_np(getvar(data,f"no3_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    no3_a = np.nanmean(no3_a,axis=0)
    

    #Chloride, aerosol, ug/kg-dryair
    cl_a = to_np(getvar(data,f"cl_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    cl_a = np.nanmean(cl_a,axis=0)
    
    #Ammonium, aerosol, ug/kg-dryair
    nh4_a = to_np(getvar(data,f"nh4_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    nh4_a = np.nanmean(nh4_a,axis=0)
    
    #Sodium, aerosol, ug/kg-dryair
    na_a = to_np(getvar(data,f"na_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    na_a = np.nanmean(na_a,axis=0)
    

    #Other inorganics, aerosol, ug/kg-dryair
    oin_a = to_np(getvar(data,f"oin_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    oin_a = np.nanmean(oin_a,axis=0)
    

    #Organic carbon, aerosol, ug/kg-dryair
    oc_a = to_np(getvar(data,f"oc_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    oc_a = np.nanmean(oc_a,axis=0)
    

    #Black carbon, aerosol, ug/kg-dryair
    bc_a = to_np(getvar(data,f"bc_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    bc_a = np.nanmean(bc_a,axis=0)
    
    #Hysteresis water, aerosol, ug/kg-dryair
    hysw_a = to_np(getvar(data,f"hysw_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    hysw_a = np.nanmean(hysw_a,axis=0)
    
    #Water, aerosol, ug/kg-dryair
    water_a = to_np(getvar(data,f"water_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    water_a = np.nanmean(water_a,axis=0)
    

    #Number, aerosol, /kg-dryair
    num_a = to_np(getvar(data,f"num_a0{bins}",timeidx=ALL_TIMES, method="cat"))
    num_a = np.nanmean(num_a,axis=0)
    

    #pm2.5, aerosol, ug m^-3
    pm25 = to_np(getvar(data,f"PM2_5_DRY",timeidx=ALL_TIMES, method="cat"))
    pm25 = np.nanmean(pm25,axis=0)

    #pm10, aerosol, ug m^-3
    pm10 = to_np(getvar(data,f"PM10",timeidx=ALL_TIMES, method="cat"))
    pm10 = np.nanmean(pm10,axis=0)    

    height_agl = to_np(getvar(data, "height_agl"))
    lat = to_np(getvar(data, "lat"))
    lon = to_np(getvar(data, "lon")) 

    return height_agl/1000,lat,lon,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10

def choose_LL_data(lat,lon,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,pm25,pm10,num_a,range=(114,119,36,41)):
    lat[(lat < range[2]) & (lat > range[3])] = np.nan
    lon[(lon < range[0]) & (lon > range[1])] = np.nan
    nan_mask = np.isnan(lat) | np.isnan(lon)
    nan_mask_3d = np.repeat(nan_mask[np.newaxis,:,:],so4_a.shape[0],axis=0)
    no3_a[nan_mask_3d] = np.nan
    cl_a[nan_mask_3d] = np.nan
    nh4_a[nan_mask_3d] = np.nan
    na_a[nan_mask_3d] = np.nan
    oin_a[nan_mask_3d] = np.nan
    oc_a[nan_mask_3d] = np.nan
    bc_a[nan_mask_3d] = np.nan
    hysw_a[nan_mask_3d] = np.nan
    water_a[nan_mask_3d] = np.nan
    num_a[nan_mask_3d] = np.nan
    pm25[nan_mask_3d] = np.nan
    pm10[nan_mask_3d] = np.nan

    return so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10

def get_AGL_var_2(so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10):
    AGL_default=get_AGL_default()
    so4_a = np.nanmean(so4_a,axis=(1,2))
    no3_a = np.nanmean(no3_a,axis=(1,2))
    cl_a = np.nanmean(cl_a,axis=(1,2))
    nh4_a = np.nanmean(nh4_a,axis=(1,2))
    na_a = np.nanmean(na_a,axis=(1,2))
    oin_a = np.nanmean(oin_a,axis=(1,2))
    oc_a = np.nanmean(oc_a,axis=(1,2))
    bc_a = np.nanmean(bc_a,axis=(1,2))
    hysw_a = np.nanmean(hysw_a,axis=(1,2))
    water_a = np.nanmean(water_a,axis=(1,2))
    num_a = np.nanmean(num_a,axis=(1,2))
    pm25 = np.nanmean(pm25,axis=(1,2))
    pm10 = np.nanmean(pm10,axis=(1,2))

    return AGL_default,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10

def save_var_AGL_day_figure_2(year,mon,day,input_path,output_path,bins):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    AGL,lat,lon,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a \
    ,num_a,pm25,pm10 = read_WF_data_bin(input_path,2012,7,2,bins)
    so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a\
                   ,bc_a,hysw_a,water_a,num_a,pm25,pm10 = choose_LL_data(lat,lon,so4_a, \
                    no3_a,cl_a,nh4_a,na_a,oin_a,oc_a\
                   ,bc_a,hysw_a,water_a,num_a,pm25,pm10,range=(114,119,36,41))
    
    agl,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a, \
            bc_a,hysw_a,water_a,num_a,pm25,pm10 = get_AGL_var_2(so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a, \
            bc_a,hysw_a,water_a,num_a,pm25,pm10)
    
    for varname in ['so4_a','no3_a','cl_a','nh4_a','na_a','oin_a','oc_a','bc_a','hysw_a','water_a','num_a','pm25','pm10']:
        if varname == 'so4_a':
            plt.figure(figsize=(4,6))
            plt.plot(so4_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("so4_a(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)
        
        if varname == 'no3_a':
            plt.figure(figsize=(4,6))
            plt.plot(no3_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("no3_a(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)
        
        if varname == 'cl_a':
            plt.figure(figsize=(4,6))
            plt.plot(cl_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("cl_a(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'nh4_a':
            plt.figure(figsize=(4,6))
            plt.plot(nh4_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("nh4_a(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'na_a':
            plt.figure(figsize=(4,6))
            plt.plot(na_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("na_a(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'oin_a':
            plt.figure(figsize=(4,6))
            plt.plot(oin_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("oin_a(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'oc_a':
            plt.figure(figsize=(4,6))
            plt.plot(oc_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("oc_a(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'bc_a':
            plt.figure(figsize=(4,6))
            plt.plot(bc_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("bc_a(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'hysw_a':
            plt.figure(figsize=(4,6))
            plt.plot(hysw_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("hysw_a(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'water_a':
            plt.figure(figsize=(4,6))
            plt.plot(water_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("water_a(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)
        
        if varname == 'num_a':
            plt.figure(figsize=(4,6))
            plt.plot(num_a,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("num_a(/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'pm25':
            plt.figure(figsize=(4,6))
            plt.plot(pm25,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("pm25(ug m^-3)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'pm10':
            plt.figure(figsize=(4,6))
            plt.plot(pm10,agl)
            #plt.axis([0,1,0,6])
            plt.xlabel("pm10(ug m^-3)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-{c[2]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)


    
def save_var_AGL_mon_figure_2(year,mon,input_path,output_path,bins):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    so4_a_mon = []
    no3_a_mon = []
    cl_a_mon = []
    nh4_a_mon = []
    na_a_mon = []
    oin_a_mon = []
    oc_a_mon = []
    bc_a_mon = []
    hysw_a_mon = []
    water_a_mon = []
    num_a_mon = []
    pm25_mon = []
    pm10_mon = []
    for day in range(2,31):
        AGL,lat,lon,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10 = read_WF_data_bin(input_path,2012,7,day,bins)
        so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10 = choose_LL_data(lat,lon,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10,range=(114,119,36,41))
        agl,so4_a_day,no3_a_day,cl_a_day,nh4_a_day,na_a_day,oin_a_day,oc_a_day,bc_a_day,hysw_a_day,water_a_day,num_a_day,pm25_day,pm10_day = get_AGL_var_2(so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10)
        so4_a_mon.append(so4_a_day)
        no3_a_mon.append(no3_a_day)
        cl_a_mon.append(cl_a_day)
        nh4_a_mon.append(nh4_a_day)
        na_a_mon.append(na_a_day)
        oin_a_mon.append(oin_a_day)
        oc_a_mon.append(oc_a_day)
        bc_a_mon.append(bc_a_day)
        hysw_a_mon.append(hysw_a_day)
        water_a_mon.append(water_a_day)
        num_a_mon.append(num_a_day)
        pm25_mon.append(pm25_day)
        pm10_mon.append(pm10_day)
    
    print(so4_a_mon.shape)

    so4_a_mon = np.stack(so4_a_mon)
    no3_a_mon = np.stack(no3_a_mon)
    cl_a_mon = np.stack(cl_a_mon)
    nh4_a_mon = np.stack(nh4_a_mon)
    na_a_mon = np.stack(na_a_mon)
    oin_a_mon = np.stack(oin_a_mon)
    oc_a_mon = np.stack(oc_a_mon)
    bc_a_mon = np.stack(bc_a_mon)
    hysw_a_mon = np.stack(hysw_a_mon)
    water_a_mon = np.stack(water_a_mon)
    num_a_mon = np.stack(num_a_mon)
    pm25_mon = np.stack(pm25_mon)
    pm10_mon = np.stack(pm10_mon)

    so4_a_mon = np.nanmean(so4_a_mon,axis=0)
    no3_a_mon = np.nanmean(no3_a_mon,axis=0)
    cl_a_mon = np.nanmean(cl_a_mon,axis=0)
    nh4_a_mon = np.nanmean(nh4_a_mon,axis=0)
    na_a_mon = np.nanmean(na_a_mon,axis=0)
    oin_a_mon = np.nanmean(oin_a_mon,axis=0)
    oc_a_mon = np.nanmean(oc_a_mon,axis=0)
    bc_a_mon = np.nanmean(bc_a_mon,axis=0)
    hysw_a_mon = np.nanmean(hysw_a_mon,axis=0)
    water_a_mon = np.nanmean(water_a_mon,axis=0)
    num_a_mon = np.nanmean(num_a_mon,axis=0)
    pm25_mon = np.nanmean(pm25_mon,axis=0)
    pm10_mon = np.nanmean(pm10_mon,axis=0)

    for varname in ['so4_a_mon','no3_a_mon','cl_a_mon','nh4_a_mon','na_a_mon','oin_a_mon','oc_a_mon','bc_a_mon','hysw_a_mon','water_a_mon','num_a_mon','pm25_mon','pm10_mon']:
        if varname == 'so4_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(so4_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("so4_a_mon(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)
        
        if varname == 'no3_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(no3_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("no3_a_mon(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)
        
        if varname == 'cl_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(cl_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("cl_a_mon(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'nh4_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(nh4_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("nh4_a_mon(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'na_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(na_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("na_a_mon(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'oin_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(oin_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("oin_a_mon(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'oc_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(oc_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("oc_a_mon(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'bc_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(bc_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("bc_a_mon(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'hysw_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(hysw_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("hysw_a_mon(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)

        if varname == 'water_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(water_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("water_a_mon(ug/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)
        
        if varname == 'num_a_mon':
            plt.figure(figsize=(4,6))
            plt.plot(num_a_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("num_a_mon(/kg-dryair)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)
        
        if varname == 'pm25_mon':
            plt.figure(figsize=(4,6))
            plt.plot(pm25_mon,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("pm25_mon(ug m^-3)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)
        
        if varname == 'pm10':
            plt.figure(figsize=(4,6))
            plt.plot(pm10,agl)
            plt.axis([0,1,0,6])
            plt.xlabel("pm10(ug m^-3)")
            plt.ylabel("Altitude[km]")
            plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
            filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
            plt.savefig(output_path + filename)
    







if __name__=="__main__":
    #input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-35/"
    #input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/"
    for runs in ['run-33','run-35','run-36','run-37','run-38','run-39','run-40','run-42','run-43','run-44']:
        input_path=f"/data3/jjxiong/WRF-Chem/WRF-3.9/{runs}/"
        output_path="/data2/jjxiong/figure/WRF-Chem/species_bin/bin3/run37_Z01/"
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        year = 2017
        mon = 7
        #1(0.039–0.156,),2(0.156–0.625),3(0.625–2.5),4(2.5–10.0)
        print(runs)
        for bins in [1,2,3,4]:
            print(bins)
            '''AGL,lat,lon,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a = read_WF_data(input_path,2012,7,2)    
            print(so4_a.shape)
            so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a = choose_LL_data(lat,lon,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,range=(114,119,36,41))
            agl,so4_a_day,no3_a_day,cl_a_day,nh4_a_day,na_a_day,oin_a_day,oc_a_day,bc_a_day,hysw_a_day,water_a_day,num_a_day = get_AGL_var_2(so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a)
            print(so4_a_day.shape)'''

            #for day in range(2,31):
            #    save_var_AGL_day_figure_2(year,mon,day,input_path,output_path)

            #save_var_AGL_mon_figure_2 = (year,mon,input_path,output_path)
            d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
            b = str(d)
            c = b.split('-')
            so4_a_mon = []
            no3_a_mon = []
            cl_a_mon = []
            nh4_a_mon = []
            na_a_mon = []
            oin_a_mon = []
            oc_a_mon = []
            bc_a_mon = []
            hysw_a_mon = []
            water_a_mon = []
            num_a_mon = []
            pm25_mon = []
            pm10_mon = []
            for day in range(1,31):
                AGL,lat,lon,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10 = read_WF_data_bin(input_path,2017,7,day,bins)
                so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10 = choose_LL_data(lat,lon,so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10,range=(114,119,36,41))
                agl,so4_a_day,no3_a_day,cl_a_day,nh4_a_day,na_a_day,oin_a_day,oc_a_day,bc_a_day,hysw_a_day,water_a_day,num_a_day,pm25_day,pm10_day = get_AGL_var_2(so4_a,no3_a,cl_a,nh4_a,na_a,oin_a,oc_a,bc_a,hysw_a,water_a,num_a,pm25,pm10)
                so4_a_mon.append(so4_a_day)
                no3_a_mon.append(no3_a_day)
                cl_a_mon.append(cl_a_day)
                nh4_a_mon.append(nh4_a_day)
                na_a_mon.append(na_a_day)
                oin_a_mon.append(oin_a_day)
                oc_a_mon.append(oc_a_day)
                bc_a_mon.append(bc_a_day)
                hysw_a_mon.append(hysw_a_day)
                water_a_mon.append(water_a_day)
                num_a_mon.append(num_a_day)
                pm25_mon.append(pm25_day)
                pm10_mon.append(pm10_day)

            #print(so4_a_mon.shape)

            so4_a_mon = np.stack(so4_a_mon)
            no3_a_mon = np.stack(no3_a_mon)
            cl_a_mon = np.stack(cl_a_mon)
            nh4_a_mon = np.stack(nh4_a_mon)
            na_a_mon = np.stack(na_a_mon)
            oin_a_mon = np.stack(oin_a_mon)
            oc_a_mon = np.stack(oc_a_mon)
            bc_a_mon = np.stack(bc_a_mon)
            hysw_a_mon = np.stack(hysw_a_mon)
            water_a_mon = np.stack(water_a_mon)
            num_a_mon = np.stack(num_a_mon)
            pm25_mon = np.stack(pm25_mon)
            pm10_mon = np.stack(pm10_mon)

            so4_a_mon = np.nanmean(so4_a_mon,axis=0)
            no3_a_mon = np.nanmean(no3_a_mon,axis=0)
            cl_a_mon = np.nanmean(cl_a_mon,axis=0)
            nh4_a_mon = np.nanmean(nh4_a_mon,axis=0)
            na_a_mon = np.nanmean(na_a_mon,axis=0)
            oin_a_mon = np.nanmean(oin_a_mon,axis=0)
            oc_a_mon = np.nanmean(oc_a_mon,axis=0)
            bc_a_mon = np.nanmean(bc_a_mon,axis=0)
            hysw_a_mon = np.nanmean(hysw_a_mon,axis=0)
            water_a_mon = np.nanmean(water_a_mon,axis=0)
            num_a_mon = np.nanmean(num_a_mon,axis=0)
            pm25_mon = np.nanmean(pm25_mon,axis=0)
            pm10_mon = np.nanmean(pm10_mon,axis=0)

            #for varname in ['so4_a_mon','no3_a_mon','cl_a_mon','nh4_a_mon','na_a_mon','oin_a_mon','oc_a_mon','bc_a_mon','hysw_a_mon','water_a_mon','num_a_mon','pm25_mon','pm10_mon']:
            for varname in ['so4_a_mon','no3_a_mon','cl_a_mon','nh4_a_mon','na_a_mon','oin_a_mon','oc_a_mon','bc_a_mon','hysw_a_mon','water_a_mon','num_a_mon']:
                if varname == 'so4_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(so4_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("so4_a_mon(ug/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)
                    print('so4',agl[:12])
                    area_RH = simps(so4_a_mon[:12], agl[:12])
                    print(area_RH)
                    print(agl[12:22])
                    area_RH = simps(so4_a_mon[12:22], agl[12:22])
                    print(area_RH)
                    print(agl[22:30])
                    area_RH = simps(so4_a_mon[22:30], agl[22:30])
                    print(area_RH)
                    print(agl[29:35])
                    area_RH = simps(so4_a_mon[29:35], agl[29:35])
                    print(area_RH)

                if varname == 'no3_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(no3_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("no3_a_mon(ug/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)
                    print('no3',agl[:12])
                    area_RH = simps(no3_a_mon[:12], agl[:12])
                    print(area_RH)
                    print(agl[12:22])
                    area_RH = simps(no3_a_mon[12:22], agl[12:22])
                    print(area_RH)
                    print(agl[22:30])
                    area_RH = simps(no3_a_mon[22:30], agl[22:30])
                    print(area_RH)
                    print(agl[29:35])
                    area_RH = simps(no3_a_mon[29:35], agl[29:35])
                    print(area_RH)


                if varname == 'cl_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(cl_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("cl_a_mon(ug/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)

                if varname == 'nh4_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(nh4_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("nh4_a_mon(ug/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)

                    print('nh4',agl[:12])
                    area_RH = simps(nh4_a_mon[:12], agl[:12])
                    print(area_RH)
                    print(agl[12:22])
                    area_RH = simps(nh4_a_mon[12:22], agl[12:22])
                    print(area_RH)
                    print(agl[22:30])
                    area_RH = simps(nh4_a_mon[22:30], agl[22:30])
                    print(area_RH)
                    print(agl[29:35])
                    area_RH = simps(nh4_a_mon[29:35], agl[29:35])
                    print(area_RH)


                if varname == 'na_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(na_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("na_a_mon(ug/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)

                if varname == 'oin_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(oin_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("oin_a_mon(ug/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)

                    print('oin',agl[:12])
                    area_RH = simps(oin_a_mon[:12], agl[:12])
                    print(area_RH)
                    print(agl[12:22])
                    area_RH = simps(oin_a_mon[12:22], agl[12:22])
                    print(area_RH)
                    print(agl[22:30])
                    area_RH = simps(oin_a_mon[22:30], agl[22:30])
                    print(area_RH)
                    print(agl[29:35])
                    area_RH = simps(oin_a_mon[29:35], agl[29:35])
                    print(area_RH)


                if varname == 'oc_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(oc_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("oc_a_mon(ug/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)

                    print('oc',agl[:12])
                    area_RH = simps(oc_a_mon[:12], agl[:12])
                    print(area_RH)
                    print(agl[12:22])
                    area_RH = simps(oc_a_mon[12:22], agl[12:22])
                    print(area_RH)
                    print(agl[22:30])
                    area_RH = simps(oc_a_mon[22:30], agl[22:30])
                    print(area_RH)
                    print(agl[29:35])
                    area_RH = simps(oc_a_mon[29:35], agl[29:35])
                    print(area_RH)


                if varname == 'bc_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(bc_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("bc_a_mon(ug/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)

                    print('bc',agl[:12])
                    area_RH = simps(bc_a_mon[:12], agl[:12])
                    print(area_RH)
                    print(agl[12:22])
                    area_RH = simps(bc_a_mon[12:22], agl[12:22])
                    print(area_RH)
                    print(agl[22:30])
                    area_RH = simps(bc_a_mon[22:30], agl[22:30])
                    print(area_RH)
                    print(agl[29:35])
                    area_RH = simps(bc_a_mon[29:35], agl[29:35])
                    print(area_RH)


                if varname == 'hysw_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(hysw_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("hysw_a_mon(ug/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)

                if varname == 'water_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(water_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("water_a_mon(ug/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)

                if varname == 'num_a_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(num_a_mon,agl)
                    plt.axis([0,5,0,6])
                    plt.xlabel("num_a_mon(/kg-dryair)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)

                if varname == 'pm25_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(pm25_mon,agl)
                    #plt.axis([0,1,0,6])
                    plt.xlabel("pm25_mon(ug m^-3)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)

                if varname == 'pm10_mon':
                    plt.figure(figsize=(4,6))
                    plt.plot(pm10,agl)
                    #plt.axis([0,1,0,6])
                    plt.xlabel("pm10(ug m^-3)")
                    plt.ylabel("Altitude[km]")
                    plt.title(f'{c[0]}-{c[1]}-WRF-Chem-{varname}')
                    filename=f'{c[0]}-{c[1]}-WRF-Chem-{varname}.png'
                    plt.savefig(output_path + filename)
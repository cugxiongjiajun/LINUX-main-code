# ------------------------------------

# @ project     :GEOS-Chem_EC
# @ Author      :JJXiong
# @ StateTime   :2024/3/21
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import os
import shutil

# ------------------------------------

def get_day_EC_data(year,mon,day,filepath,speciesname):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    filename=filepath+f'resample-EC-{speciesname}-{c[0]}{c[1]}{c[2]}.nc'
    lon =np.array(nc.Dataset(filename, "r")["lon"][:])
    lat =np.array(nc.Dataset(filename, "r")["lat"][:])
    data=nc.Dataset(filename).variables[f"{speciesname}_EC"][:]
    data=np.array(data)
    data[data<0]=np.nan
    data[data>1.25]=np.nan
    data=np.nanmean(data,axis=0)

    #选取指定经纬度范围的数据
    #NCP(36,41)(114,119)
    lat_index=np.where((lat>=36)&(lat<=41))[0]
    lon_index=np.where((lon>=114)&(lon<=119))[0]
    DATA=np.empty((0,data.shape[0]))
    for i in lat_index:
        for j in lon_index:
            DATA=np.vstack((DATA,data[:,i,j]))
    DATA=np.nanmean(DATA,axis=0)
    return DATA

def get_mon_EC_data(year,mon,filepath,speciesname):
    data_mon=[]
    if mon in [1,3,5,7,8,10,12]:
        for day in range(1,32):
            data_mon.append(get_day_EC_data(year,mon,day,filepath,speciesname))
    elif mon in [2,4,6,9,11]:
        for day in range(1,31):
            data_mon.append(get_day_EC_data(year,mon,day,filepath,speciesname))
    data_mon=np.vstack(data_mon)
    data_mon=np.nanmean(data_mon,axis=0)
    return data_mon

def save_day_EC_AL_figure(year,mon,day,input_path,output_path,speciesname):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    EC_day=get_day_EC_data(year,mon,day,input_path,speciesname)
    AL=np.array(nc.Dataset(input_path+f'resample-EC-{speciesname}-{c[0]}{c[1]}{c[2]}.nc',"r").variables["al"][:])

    plt.figure(figsize=(4,6))
    plt.plot(EC_day,AL)
    plt.axis([0,1,0,6])
    plt.xlabel("EC(km-1)")
    plt.ylabel("Altitude[km]")
    plt.title(f'{c[0]}-{c[1]}-{c[2]}-GEOS-Chem-{speciesname}-EC')

    filename=f'{c[0]}-{c[1]}-{c[2]}-GEOS-Chem-{speciesname}-EC.png'
    plt.savefig(output_path + filename)

def save_mon_EC_AL_figure(year,mon,input_path,output_path,speciesname,day='1',):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    EC_mon=get_mon_EC_data(year,mon,input_path,speciesname)
    AL=np.array(nc.Dataset(input_path+f'resample-EC-{speciesname}-{c[0]}{c[1]}{c[2]}.nc',"r").variables["al"][:])

    plt.figure(figsize=(4,6))
    plt.plot(EC_mon,AL)
    plt.axis([0,1,0,6])
    plt.xlabel("EC(km-1)")
    plt.ylabel("Altitude[km]")
    plt.title(f'{c[0]}-{c[1]}-GEOS-Chem-{speciesname}-EC')

    filename=f'{c[0]}-{c[1]}-GEOS-Chem-{speciesname}-EC.png'
    plt.savefig(output_path + filename)

if __name__=="__main__":
    input_path="/data/jjxiong/output/01-default/PBL_unlocal_spin_up_resample_species/"
    output_path_day="/data2/jjxiong/figure/GEOS-Chem/01-default/PBL_unlocal_spin_up_species/day/"
    output_path_mon="/data2/jjxiong/figure/GEOS-Chem/01-default/PBL_unlocal_spin_up_species/mon/"
    year=2017
    mon=7

    if os.path.exists(output_path_day):
        shutil.rmtree(output_path_day)
    os.makedirs(output_path_day)
    if os.path.exists(output_path_mon):
        shutil.rmtree(output_path_mon)
    os.makedirs(output_path_mon)

    '''for speciesname in ['AODHyg532nm_SO4', 'AODHyg532nm_SALC', 'AODHyg532nm_SALA', \
            'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODDust']:
        for year in [2011,2014,2015,2016,2017]:
            for day in range(1,31):
                save_day_EC_AL_figure(year,mon,day,input_path,output_path_day,speciesname)
        for year in [2011,2014,2015,2016,2017]:
            save_mon_EC_AL_figure(year,7,input_path,output_path_mon,speciesname)'''
    for speciesname in ['AODHyg532nm_SO4', 'AODHyg532nm_SALC', 'AODHyg532nm_SALA', \
            'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODDust']:
        save_mon_EC_AL_figure(year,7,input_path,output_path_mon,speciesname)
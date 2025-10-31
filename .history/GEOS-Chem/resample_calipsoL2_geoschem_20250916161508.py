# @ Project  :over_sample_test1.py
# @ File     :resample_calipsoL2_geoschem
# @ Author   :JXD
# @ Time     :2022/8/30 16:32
# @ Email    :979507794@qq.com
from pyhdf.SD import SD

import resample_model_v
import numpy as np
import glob
from pyhdf.SD import SD
from netCDF4 import Dataset
from datetime import datetime
import sat_model_sample as sms
def read_model_day(year,mon,day,t):
    d = datetime.strptime(f"{year}-{mon}-{day}", "%Y-%m-%d").date()
    b = str(d)
    c = b.split('-')
    path="/data2/xiaodong/data_xiaodong/xiaodong/Geos-Chem-RunDir/2019_fullchem_merra2_225_47/OutputDir/"
    filename=f"GEOSChem.Aerosols.{c[0]}{c[1]}{c[2]}_0000z.nc4"
    filename_met = f"GEOSChem.StateMet.{c[0]}{c[1]}{c[2]}_0000z.nc4"
    data = []
    box_height=np.array(Dataset(path+filename_met,"r")["Met_BXHEIGHT"][:])
    surface_height=np.array(Dataset(path+filename_met,"r")["Met_PHIS"][0])
    shape=list(box_height.shape)
    shape[1]=shape[1]+1
    altitude=np.zeros(shape)
    altitude[:,0,:,:]=surface_height
    for i in range(1,48):
        altitude[:,i,:,:]=altitude[:,i-1,:,:]+box_height[:,i-1,:,:]
    var = ['AODHyg532nm_SO4', 'AODHyg532nm_SALC', 'AODHyg532nm_SALA', 'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODDust']
    for i in var:
        data.append(Dataset(path + filename, "r")[i][:])
    altitude=altitude/1000
    box_height=box_height/1000
    box_height=np.transpose(box_height,(0,2,3,1))
    data = np.nansum(np.stack(data), axis=0)
    data=np.transpose(data,(0,2,3,1))
    altitude=np.transpose(altitude,(0,2,3,1))
    data=data/box_height
    return data,altitude,box_height
def seconds_from_1993(date):
    import datetime
    start_time = "1993:01:01:00:00:00"
    end_time = date
    start_time1 = datetime.datetime.strptime(start_time, "%Y:%m:%d:%H:%M:%S")
    end_time1 = datetime.datetime.strptime(end_time, "%Y:%m:%d:%H:%M:%S")
    seconds = (end_time1 - start_time1).total_seconds()
    return seconds
def read_calipso_l2_day(year,mon,day,t):
    d = datetime.strptime(f"{year}-{mon}-{day}", "%Y-%m-%d").date()
    b = str(d)
    c = b.split('-')
    filelist = glob.glob(f"/data2/xiaodong/data_xiaodong/xiaodong/calipsofile/CAL_LID_L2_05kmAPro-Standard-V4-20.{c[0]}-{c[1]}-{c[2]}*{t}.hdf")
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
    #Extinction_Coefficient_Uncertainty_532  CAD_Score    Extinction_QC_Flag_532    Atmospheric_Volume_Description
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

    return lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T
def sat_model_sample_day(year,mon,day,t):
    path = "/data2/xiaodong/data_xiaodong/xiaodong/Geos-Chem-RunDir/2019_fullchem_merra2_225_47/OutputDir/"
    d = datetime.strptime(f"{year}-{mon}-{day}", "%Y-%m-%d").date()
    b = str(d)
    c = b.split('-')
    mod_coord_dict={"coord_format":"ses","mod_lat_start":-1,"mod_lat_end":61,"mod_lat_step":2,"mod_lon_start":68.75,"mod_lon_end":151.25,"mod_lon_step":2.5}
    t0 = int(seconds_from_1993(f"{c[0]}:{c[1]}:{c[2]}:00:00:00"))
    t1 = int(seconds_from_1993(f"{c[0]}:{c[1]}:{c[2]}:23:59:59"))
    mod_TAI93=np.array([i for i in range(t0,t1,3600)])
    #model_data,mod_altitude,bh=read_model_day(year,mon,day,t)
    model_data,mod_center,model_edg=resample_model_v.resample_geoschem(year,mon,day,path)
    model_data = np.transpose(model_data, (0, 2, 3, 1))
    mod_var_dict={"AOD1":model_data}

    non_nan_count = np.sum(~np.isnan(model_data))

    print(f"数组中非 NaN 值的个数: {non_nan_count}")
    print(f"数组总元素数: {model_data.size}")
    print(f"NaN 值的个数: {np.sum(np.isnan(model_data))}")

    if t==18:
        ts="N"
    else:
        ts="D"
    sat_lon,sat_lat,sat_time,ec,ecu,eqf,avd,cad,cf,surface_altitude,T=read_calipso_l2_day(year,mon,day,ts)
    sat_obs_dict={"ec_obs":ec}
    import pandas as pd
    sat_altitude = pd.read_csv("/home/jjxiong/code/GEOS-Chem/calipso_L2_aititude.csv")["aititude"]
    sat_altitude = np.array(sat_altitude)
    dict=sms.sat_model_sample(mod_coord_dict,mod_TAI93,cad,eqf,ecu,avd,model_edg,sat_altitude,mod_var_dict,sat_lat,sat_lon,sat_time,sat_obs_dict,cf,surface_altitude,T,mod_center,ts)
    return dict

if __name__=="__main__":
    year = 2019
    for time in [6,18]:
        if time==6:
            t="D"
        else:
            t="N"
        for mon in range(1,13):
            if mon in [1, 3, 5, 7, 8, 10,12]:
                daynum = 31
            elif mon in [4, 6, 9, 11]:
                daynum = 30
            else:
                if (year % 4 == 0 & year % 100 != 0) | (year % 400 == 0):
                    daynum = 29
                else:
                    daynum = 28
            for day in range(1,daynum+1):
                 try:
                    data=sat_model_sample_day(year,mon,day,time)
                    filename=f"sat_model_resample_{year}_{mon}_{day}_{t}.nc"

                    sms.save_sat_model_resample_new("/data2/jjxiong/GC/resample/"+filename,data)

                 except:
                     continue






















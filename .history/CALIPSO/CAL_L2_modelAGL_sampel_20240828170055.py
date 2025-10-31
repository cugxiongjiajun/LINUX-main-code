# ------------------------------------

# @ project  :calipso_L2_mdelAGL_sample
# @ Author   :JJXiong
# @ Time     :2024/8/28
# @ Email    :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import glob
import numpy as np 
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pyhdf.SD import SD

# ------------------------------------

def read_calipso_l2_day(year,mon,day,t='*'):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    filelist = glob.glob(f"/data2/jjxiong/CAL_L2_AP_4.51_110_120_35_45/CAL_LID_L2_05kmAPro-Standard-V4-51.{c[0]}-{c[1]}-{c[2]}*{t}_Subset.hdf")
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
    IGBP=None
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
        if IGBP is None:
            IGBP=np.array(data.select("IGBP_Surface_Type").get())
        else:
            IGBP=np.vstack((IGBP,np.array(data.select("IGBP_Surface_Type").get())))
    
    return lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP

if __name__=="__main__":
    lon,lat,time,EC,ECU,EQF,AVD,CAD,CF,surface_altitude,T,IGBP = read_calipso_l2_day(2012,7,2)
    print(EC.shape)
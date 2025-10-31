# @ Project  :over_sample_test1.py
# @ File     :resample_model_v
# @ Author   :JXD
# @ Time     :2023/3/8 14:01
# @ Email    :979507794@qq.com
from  netCDF4 import Dataset
import matplotlib.path as  mpath
from scipy import interpolate
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

def get_v_grid():
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt","r",encoding="gbk") as f:
        data=f.readlines()
    edg=data[::2]
    cen=data[1::2]
    EDG=[]
    CEN=[]
    for i in edg:
        i=i[35:41]
        EDG.append(float(i))
    for i in cen:
        i=i[35:41]
        CEN.append(float(i))
    return np.array(EDG[::-1]),np.array(CEN[::-1])
def get_mod_day_altitude(year,mon,day,path):
    path = path
    timen = f"{year}-{mon}-{day}"
    date = datetime.strptime(timen, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename = f"GEOSChem.StateMet.{c[0]}{c[1]}{c[2]}_0000z.nc4"
    data = Dataset(path + filename, "r")
    T=np.array(data["Met_T"])
    surface_height = np.array(data["Met_PHIS"][0])
    pressure = np.array(data["Met_PMID"])
    surface_pressure= np.array(data["Met_PSC2WET"])
    sur_t = np.array(data["Met_TS"])
    altitude=np.zeros_like(pressure)
    # sur_t=sur_t[:,None,:,:]
    # surface_pressure=surface_pressure[:,None,:,:]
    altitude[:,0,:,:]=(sur_t/0.0065)*(1-(pressure[:,0,:,:]/surface_pressure)**((0.0065*287)/9.80665))
    for i in range(1,47):
        tem=(T[:,i-1,:,:]/0.0065)*(1-(pressure[:,i,:,:]/pressure[:,i-1,:,:])**((0.0065*287)/9.80665))
        altitude[:,i,:,:]=altitude[:,i-1,:,:]+tem
    return np.array(altitude+surface_height)/1000
def read_Geoschem(year,mon,day,path):
    timen = f"{year}-{mon}-{day}"
    date = datetime.strptime(timen, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=f"GEOSChem.Aerosols.{c[0]}{c[1]}{c[2]}_0000z.nc4"
    filename_met=f"GEOSChem.StateMet.{c[0]}{c[1]}{c[2]}_0000z.nc4"
    var = ['AODHyg532nm_SO4', 'AODHyg532nm_SALC', 'AODHyg532nm_SALA', 'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODDust']
    data=[]
    for i in var:
        tem=np.array(Dataset(path + filename, "r")[i][:])
        data.append(tem)
    data = np.nansum(data, axis=0)
    bh = np.array(Dataset(path + filename_met, "r")["Met_BXHEIGHT"][:]) / 1000
    data=data / bh
    print(np.nansum(data))
    return data
def resample_geoschem(year,mon,day,path):
    al=get_mod_day_altitude(year,mon,day,path)
    aod=read_Geoschem(year,mon,day,path)
    new_e,newc=get_v_grid()
    new_aod=np.zeros_like(aod)
    count=np.zeros_like(aod)
    shape=aod.shape
    for time in range(24):
        for i in range(shape[2]):
            for j in range(shape[3]):
                for k in range(shape[1]):
                    tem_al=al[time,k,i,j]
                    if tem_al>30.0:
                        continue
                    flag=np.where(tem_al>new_e)
                    new_aod[time,flag[0][-1],i,j]+=aod[time,k,i,j]
                    count[time,flag[0][-1],i,j]+=1
    c=np.ma.masked_array(count,count==0)
    new_aod=new_aod/c
    #new_aod[new_aod==0]=np.nan
    new_aod[new_aod>1000]=np.nan
    path1="/data2/jjxiong/GC/jjxiong-resample-v/"
    filename = f"resample_v_model_{year}_{mon}_{day}.nc"
    save_model(path1+filename,new_aod,newc,new_e)
    return new_aod,newc,new_e

def save_model(filename, new_aod,newc,new_e):
    import netCDF4 as nc
    newfile = nc.Dataset(filename, 'w', format='NETCDF4')
    lon =np.array(Dataset("/data2/xiaodong/data_xiaodong/xiaodong/Geos-Chem-RunDir/2019_fullchem_merra2_225_47/OutputDir/GEOSChem.Aerosols.20190101_0000z.nc4", "r")[
              "lon"][:])
    lat =np.array(Dataset("/data2/xiaodong/data_xiaodong/xiaodong/Geos-Chem-RunDir/2019_fullchem_merra2_225_47/OutputDir/GEOSChem.Aerosols.20190101_0000z.nc4", "r")[
              "lat"][:])
    lon_shape=len(lon)
    lat_shape = len(lat)
    newfile.createDimension('longitude', size=lon_shape)
    newfile.createDimension('latitude', size=lat_shape)
    newfile.createDimension('level_model', size=47) 
    newfile.createDimension('edg_model', size=48)
    newfile.createDimension('time', size=24)
    lon = newfile.createVariable('longitude', 'f', dimensions='longitude')
    lat = newfile.createVariable('latitude', 'f', dimensions='latitude')
    EC_model = newfile.createVariable('EC_model', 'f', dimensions=("time",'level_model', 'latitude', 'longitude'))
    center=newfile.createVariable("al","f",dimensions=("level_model"))
    edg=newfile.createVariable("edg","f",dimensions=("edg_model"))
    edg[...]=new_e
    center[...]=newc
    EC_model[...]=new_aod
    newfile.close()


if __name__=="__main__":
    # a,b=get_mod_day_altitude(2019,9,1,"E:\\2019_fullchem_225_merra2_Fmix\\")
    # path = "E:\\2019_fullchem_225_merra2_Fmix\\"
    # read_Geoschem(2019, 1, 1)
    year = 2017
    mon = 1
    day = 1
    resample_geoschem(year,mon,day,"/data3/jjxiong/GEOS-OUTPUT/")
    #for mon in range(1,13):
    #    if mon in [1, 3, 5, 7, 8, 10,12]:
    #        daynum = 31
    #    elif mon in [4, 6, 9, 11]:
    #        daynum = 30
    #    else:
    #        if (year % 4 == 0 & year % 100 != 0) | (year % 400 == 0):
    #            daynum = 29
    #        else:
    #            daynum = 28
    #    for day in range(1,daynum+1):
    #         try:
    #            resample_geoschem(year,mon,day,"/data3/jjxiong/GEOS-OUTPUT/")
    #         except:
    #             continue

    
        
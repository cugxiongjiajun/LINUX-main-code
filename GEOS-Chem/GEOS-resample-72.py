# ------------------------------------

# @ project     :GEOS-Chem-resample-72
# @ Author      :JJXiong
# @ EndTime     :2024/3/24
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import Nio
import os
import shutil

# ------------------------------------

def get_v_grid():
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel72.txt","r",encoding="gbk") as f:
        lev_al = f.readlines()
    edg=lev_al[::2]
    cen=lev_al[1::2]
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
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename = f"GEOSChem.StateMet.{c[0]}{c[1]}{c[2]}_0000z.nc4"
    data = nc.Dataset(path + filename, "r")
    T=np.array(data["Met_T"])
    surface_height = np.array(data["Met_PHIS"][0]/9.81)
    pressure = np.array(data["Met_PMID"])
    surface_pressure= np.array(data["Met_PSC2WET"])
    sur_t = np.array(data["Met_TS"])
    altitude=np.zeros_like(pressure)
    altitude[:,0,:,:]=(sur_t/0.0060)*(1-(pressure[:,0,:,:]/surface_pressure)**((0.0060*287)/9.80665))
    for i in range(1,72):
        tem=(T[:,i-1,:,:]/0.0060)*(1-(pressure[:,i,:,:]/pressure[:,i-1,:,:])**((0.0060*287)/9.80665))
        altitude[:,i,:,:]=altitude[:,i-1,:,:]+tem
    return np.array(altitude+surface_height)/1000

def read_Geoschem_EC(year,mon,day,path):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=f"GEOSChem.Aerosols.{c[0]}{c[1]}{c[2]}_0000z.nc4"
    filename_met=f"GEOSChem.StateMet.{c[0]}{c[1]}{c[2]}_0000z.nc4"
    var = ['AODHyg532nm_SO4', 'AODHyg532nm_SALC', 'AODHyg532nm_SALA', \
            'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODDust']
    data= []
    for i in var:
        tem=np.array(nc.Dataset(path + filename, "r")[i][:])
        data.append(tem)
    data=np.nansum(data,axis=0)
    bh=np.array(nc.Dataset(path + filename_met, "r")["Met_BXHEIGHT"][:]) / 1000
    data=data / bh
    return data

def resample_geoschem(year,mon,day,path):
    al=get_mod_day_altitude(year,mon,day,path)
    EC=read_Geoschem_EC(year,mon,day,path)
    new_e,new_c=get_v_grid()
    new_EC=np.zeros_like(EC)
    count=np.zeros_like(EC)
    shape=EC.shape
    for time in range(24):
        for i in range(shape[2]):
            for j in range(shape[3]):
                for k in range(shape[1]):
                    tem_al=al[time,k,i,j]
                    if tem_al>30.0:
                        continue
                    flag=np.where(tem_al>new_e)
                    new_EC[time,flag[0][-1],i,j]+=EC[time,k,i,j]
                    count[time,flag[0][-1],i,j]+=1
    c=np.ma.masked_array(count,count==0)
    new_EC=new_EC/c
    new_EC[new_EC>1000]=np.nan
    return new_EC,new_c,new_e
                    
def save_model(input_filename,year,mon,day,out_filename):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    new_EC,new_c,new_e=resample_geoschem(year,mon,day,input_filename)
    newfile=Nio.open_file(out_filename+f'resample-EC-{c[0]}{c[1]}{c[2]}'+'.nc','c')
    newfile.title=f'GEOS-Chem-EC-{c[0]}{c[1]}{c[2]}'
    newfile.Contact='2361657963@qq.com'
    newfile.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lon=np.array(nc.Dataset(input_filename+f'GEOSChem.StateMet.{c[0]}{c[1]}{c[2]}_0000z.nc4' \
                            ,"r")["lon"][:])
    lat=np.array(nc.Dataset(input_filename+f'GEOSChem.StateMet.{c[0]}{c[1]}{c[2]}_0000z.nc4' \
                            ,"r")["lat"][:])
    lon_shape=len(lon)
    lat_shape=len(lat)

    newfile.create_dimension('lon',lon_shape)
    newfile.create_dimension('lat',lat_shape)
    newfile.create_dimension('level_model',72)
    newfile.create_dimension('edg_model',73)
    newfile.create_dimension('time',24)

    newfile.create_variable('lon','f',('lon',))
    newfile.create_variable('lat','f',('lat',))
    newfile.create_variable('EC','f',("time",'level_model', 'lat', 'lon',))
    newfile.create_variable("al","f",("level_model",))
    newfile.create_variable("edg","f",("edg_model",))

    newfile.variables['lon'].units = 'degrees_east'
    newfile.variables['lat'].units = 'degrees_north'
    newfile.variables['EC'].units = 'km-1'
    newfile.variables['al'].units = 'km'
    newfile.variables['edg'].units = 'km'

    newfile.variables['lon'].long_name = "Longitude"
    newfile.variables['lat'].long_name = "Latitude"
    newfile.variables['EC'].long_name = 'Extinction Coefficient'
    newfile.variables['al'].long_name = "Altitude"

    newfile.variables['lon'][:]=lon.astype(np.float32)
    newfile.variables['lat'][:]=lat.astype(np.float32)
    newfile.variables['edg'][:]=new_e.astype(np.float32)
    newfile.variables['al'][:]=new_c.astype(np.float32)
    newfile.variables['EC'][:]=new_EC.astype(np.float32)
    newfile.close()

# ------------------------------------

if __name__=="__main__":
    input_filename='/data/jjxiong/output/01-default/PBL_unlocal_spin_up/'
    out_filename='/data/jjxiong/output/01-default/PBL_unlocal_spin_up_resample/'
    mon=7

    '''if os.path.exists(out_filename):
        shutil.rmtree(out_filename)
    os.makedirs(out_filename)'''

    num=1
    for year in [2010,2011,2014,2015,2016,2017]:
        for day in range(1,32):
            print(num)
            num+=1
            save_model(input_filename,year,mon,day,out_filename)
    
    print('----------!!!resample completed!!!----------')




'''h=get_mod_day_altitude(2014,7,1,'/data/jjxiong/output/01-default/PBL_unlocal/')
EC=read_Geoschem_EC(2014,7,1,'/data/jjxiong/output/01-default/PBL_unlocal/')
print(EC[0,:,0,0])'''

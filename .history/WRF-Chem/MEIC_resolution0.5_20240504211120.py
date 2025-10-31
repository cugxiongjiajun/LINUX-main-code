# ------------------------------------

# @ project     :MEIC-0.5resolution
# @ Author      :JJXiong
# @ StateTime   :2024/5/4
# @ Email       :2361657963@qq.com

# ------------------------------------

import glob
import numpy as np
import Nio
import os
import shutil
import netCDF4 as nc
from datetime import datetime
from scipy import interpolate

# ------------------------------------

def save_MEIC_meshing_5(ent_dir,out_dir,year,mon):
    #清空输出路径
    if os.path.exists(out_dir):
        files = os.listdir(out_dir)
        if files:
            for file in files:
                file_path = os.path.join(out_dir, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            print("Files removed successfully from the directory:", out_dir)
        else:
            print("No files found in the directory:", out_dir)
    else:
        print("Directory does not exist.")

    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')

    f = Nio.open_file(out_dir+'/'+f'MEIC-{c[0]}-{c[1]}'+'.nc','c')

    f.title = f'MEIC {c[0]}-{c[1]} emissions data'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.Filename = f'MEIC-{c[0]}-{c[1]}.nc'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    resolution = 0.5
    lon_num = int(80/resolution)
    lat_num = int(50/resolution)

    f.create_dimension('lon',lon_num)
    f.create_dimension('lat',lat_num)
    f.create_dimension('time',None)

    

    lon = np.arange(70.125, 150, resolution, dtype=np.float32)
    lat = np.arange(10.125, 60, resolution, dtype=np.float32)
    #lon, lat = np.meshgrid(lon, lat)

    f.create_variable('lon','f',('lon',))
    f.create_variable('lat','f',('lat',))
    f.create_variable('time','f',('time',))

    f.variables['lon'].units = 'degrees_east'
    f.variables['lat'].units = 'degrees_north'
    f.variables['time'].units = f'days since {c[0]}-{c[1]}-01 00:00:00'

    f.variables['lon'].long_name = "Longitude"
    f.variables['lat'].long_name = "Latitude"
    f.variables['time'].long_name = "time"

    f.variables['lon'].axis = "X"
    f.variables['lat'].axis = "Y"
    f.variables['time'].axis = "T"

    f.variables['lon'][:] = lon
    f.variables['lat'][:] = lat
    f.variables['time'][:] = 0

    for i, j in zip(['*BC*', '*CO[!2]*', '*CO2*', '*NH3*', '*NOx*', '*[!V]OC*', '*PM2.5*', '*PMcoarse*', '*ALD*',
                    '*CSL*', '*ETH*', '*GLY*', '*HC3*', '*HC5*', '*HC8*', '*HCHO*',
                    '*ISO*', '*KET*', '*MACR*', '*MGLY*', '*MVK*', '*NR*', '*NVOL*',
                    '*OL2*', '*OLI*', '*OLT*', '*ORA1*', '*ORA2*', '*TOL*', '*XYL*', '*SO2*', '*VOC*', ],
                    ['BC', 'CO', 'CO2', 'NH3', 'NOx', 'OC', 'PM2.5','PM10', 'PMcoarse', 'ALD',
                    'CSL', 'ETH', 'GLY', 'HC3', 'HC5', 'HC8', 'HCHO',
                    'ISO', 'KET', 'MACR', 'MGLY', 'MVK', 'NR','NVOL',
                    'OL2', 'OLI', 'OLT', 'ORA1', 'ORA2', 'TOL', 'XYL', 'SO2', 'VOC', ]):
        # new:2016_1_agriculture_BC.nc
        # old:2016_01__agriculture__BC.nc
        try:
            fn_act = glob.glob(ent_dir+'/*_agr*_' +j+".nc" )[0]
            fn_idt = glob.glob(ent_dir+'/*_ind*_' +j+".nc" )[0]
            fn_pwr = glob.glob(ent_dir+'/*_pow*_' +j+".nc" )[0]
            fn_rdt = glob.glob(ent_dir+'/*_res*_' +j+".nc" )[0]
            fn_tpt = glob.glob(ent_dir+'/*_tra*_' +j+".nc" )[0]
        except:
            fn_act = glob.glob(ent_dir+"/*_agr*_PM25.nc" )[0]   # 新旧文件一个是pm2.5一个是pm25
            fn_idt = glob.glob(ent_dir+"/*_ind*_PM25.nc" )[0]
            fn_pwr = glob.glob(ent_dir+"/*_pow*_PM25.nc" )[0]
            fn_rdt = glob.glob(ent_dir+"/*_res*_PM25.nc" )[0]
            fn_tpt = glob.glob(ent_dir+"/*_tra*_PM25.nc" )[0]

        fn_act = np.array(fn_act)
        fn_idt = np.array(fn_idt)
        fn_pwr = np.array(fn_pwr)
        fn_rdt = np.array(fn_rdt)
        fn_tpt = np.array(fn_tpt)

        print(fn_act.shape())

        lon_indices = np.linspace(0 , lon[0] - 1 , lon_num)
        lat_indices = np.linspace(0 , lat[0] - 1,lat_num)
        interpolation_function_act = interpolate.interp2d(np.arange(fn_act.shape[1]), np.arange(fn_act.shape[0]), fn_act, kind='linear')
        interpolation_function_idt = interpolate.interp2d(np.arange(fn_idt.shape[1]), np.arange(fn_idt.shape[0]), fn_idt, kind='linear')
        interpolation_function_pwr = interpolate.interp2d(np.arange(fn_pwr.shape[1]), np.arange(fn_pwr.shape[0]), fn_pwr, kind='linear')
        interpolation_function_rdt = interpolate.interp2d(np.arange(fn_rdt.shape[1]), np.arange(fn_rdt.shape[0]), fn_rdt, kind='linear')
        interpolation_function_tpt = interpolate.interp2d(np.arange(fn_tpt.shape[1]), np.arange(fn_tpt.shape[0]), fn_tpt, kind='linear')
        
        fn_act = interpolation_function_act(lat_indices,lon_indices)
        fn_idt = interpolation_function_idt(lat_indices,lon_indices)
        fn_pwr = interpolation_function_pwr(lat_indices,lon_indices)
        fn_rdt = interpolation_function_rdt(lat_indices,lon_indices)
        fn_tpt = interpolation_function_tpt(lat_indices,lon_indices)

        f_act = Nio.open_file(fn_act)
        f_idt = Nio.open_file(fn_idt)
        f_pwr = Nio.open_file(fn_pwr)
        f_rdt = Nio.open_file(fn_rdt)
        f_tpt = Nio.open_file(fn_tpt)

        act = f_act.variables['z'][:].reshape((200, 320),)[::-1]
        act = np.where(act > 0.0, act*1, 0.0)
        idt = f_idt.variables['z'][:].reshape((200, 320),)[::-1]
        idt = np.where(idt > 0.0, idt*1, 0.0)
        pwr = f_pwr.variables['z'][:].reshape((200, 320),)[::-1]
        pwr = np.where(pwr > 0.0, pwr*1, 0.0)
        rdt = f_rdt.variables['z'][:].reshape((200, 320),)[::-1]
        rdt = np.where(rdt > 0.0, rdt*1, 0.0)
        tpt = f_tpt.variables['z'][:].reshape((200, 320),)[::-1]
        tpt = np.where(tpt > 0.0, tpt*1, 0.0)

        sum5 = act + idt + pwr + rdt + tpt
        
        

        f.create_variable(f'{j}','f',('lat','lon',))
        
        f.variables[f'{j}'].units = 'Mg/month'

        f.variables[f'{j}'].long_name = f"Total monthly {j} emissions of five department"

        f.variables[f'{j}'][:] = sum5

    f.close()
        
    print('----------!!!meshing success!!!----------')

        


if __name__=="__main__":
    for year in [2010,2011,2012,2013,2014,2015,2016,2017,2018]:
        for mon in range(1,13):
            d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
            b = str(d)
            c = b.split('-')
            if os.path.exists(f'/data/jjxiong/MEIC05/{c[0]}{c[1]}'):
                shutil.rmtree(f'/data/jjxiong/MEIC05/{c[0]}{c[1]}')
            os.makedirs(f'/data/jjxiong/MEIC05/{c[0]}{c[1]}')
            print(year,mon)
            MEIC=save_MEIC_meshing_5(f'/data3/jjxiong/MEIC/{c[0]}-RADM2/{c[1]}',f'/data/jjxiong/MEIC05/{c[0]}{c[1]}',year,mon)
            
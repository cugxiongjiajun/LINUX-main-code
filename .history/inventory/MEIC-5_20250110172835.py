# ------------------------------------

# @ project     :MEIC-meshing
# @ Author      :JJXiong
# @ StateTime   :2024/3/22
# @ Email       :2361657963@qq.com

# ------------------------------------

import glob
import numpy as np
import Nio
import os
import shutil
import netCDF4 as nc
from datetime import datetime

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

    f = Nio.open_file(out_dir+'/'+f'MEIC-{c[0]}-{c[1]}'+'tpt'+'.nc','c')

    f.title = f'MEIC {c[0]}-{c[1]} emissions data'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.Filename = f'MEIC-{c[0]}-{c[1]}.nc'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    f.create_dimension('lon',320)
    f.create_dimension('lat',200)
    f.create_dimension('time',None)

    lon = np.arange(70.125, 150, 0.25, dtype=np.float32)
    lat = np.arange(10.125, 60, 0.25, dtype=np.float32)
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

    for i, j in zip(['*BC*', '*CO[!2]*', '*CO2*', '*NH3*', '*NOx*', '*[!V]OC*', '*ALD*',
                    '*CSL*', '*ETH*', '*GLY*', '*HC3*', '*HC5*', '*HC8*', '*HCHO*',
                    '*ISO*', '*KET*', '*MACR*', '*MGLY*', '*MVK*', '*NR*', '*NVOL*',
                    '*OL2*', '*OLI*', '*OLT*', '*ORA1*', '*ORA2*', '*TOL*', '*XYL*', '*SO2*', '*VOC*','*PM25*','*PM10*', ],
                    ['BC', 'CO', 'CO2', 'NH3', 'NOx', 'OC', 'ALD',
                    'CSL', 'ETH', 'GLY', 'HC3', 'HC5', 'HC8', 'HCHO',
                    'ISO', 'KET', 'MACR', 'MGLY', 'MVK', 'NR','NVOL',
                    'OL2', 'OLI', 'OLT', 'ORA1', 'ORA2', 'TOL', 'XYL', 'SO2', 'VOC','PM25','PM10',  ]):
        # new:2016_1_agriculture_BC.nc
        # old:2016_01__agriculture__BC.nc
        try:
            # 获取文件路径
            fn_act = glob.glob(ent_dir+'/*_agr*_' + j + ".nc")
            fn_idt = glob.glob(ent_dir+'/*_ind*_' + j + ".nc")
            fn_pwr = glob.glob(ent_dir+'/*_pow*_' + j + ".nc")
            fn_rdt = glob.glob(ent_dir+'/*_res*_' + j + ".nc")
            fn_tpt = glob.glob(ent_dir+'/*_tra*_' + j + ".nc")

            # 如果返回的文件列表为空，手动抛出异常
            if not fn_act or not fn_idt or not fn_pwr or not fn_rdt or not fn_tpt:
                raise ValueError(f"Some files for {j} are missing or could not be found.")

            # 打开文件
            f_act = Nio.open_file(fn_act[0])
            f_idt = Nio.open_file(fn_idt[0])
            f_pwr = Nio.open_file(fn_pwr[0])
            f_rdt = Nio.open_file(fn_rdt[0])
            f_tpt = Nio.open_file(fn_tpt[0])

        except Exception as e:
            print(f"Error processing {j}: {e}")
            # 处理错误时给定默认文件名
            fn_act = glob.glob(ent_dir+"/*_agr*_PM25.nc")
            fn_idt = glob.glob(ent_dir+"/*_ind*_PM25.nc")
            fn_pwr = glob.glob(ent_dir+"/*_pow*_PM25.nc")
            fn_rdt = glob.glob(ent_dir+"/*_res*_PM25.nc")
            fn_tpt = glob.glob(ent_dir+"/*_tra*_PM25.nc")

            if fn_act:
                f_act = Nio.open_file(fn_act[0])
            else:
                print(f"Error: No matching file for fn_act with PM25.")

            if fn_idt:
                f_idt = Nio.open_file(fn_idt[0])
            else:
                print(f"Error: No matching file for fn_idt with PM25.")

            if fn_pwr:
                f_pwr = Nio.open_file(fn_pwr[0])
            else:
                print(f"Error: No matching file for fn_pwr with PM25.")

            if fn_rdt:
                f_rdt = Nio.open_file(fn_rdt[0])
            else:
                print(f"Error: No matching file for fn_rdt with PM25.")

            if fn_tpt:
                f_tpt = Nio.open_file(fn_tpt[0])
            else:
                print(f"Error: No matching file for fn_tpt with PM25.")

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
        
        f.create_variable(f'{j}','f',('time','lat','lon',))
        
        f.variables[f'{j}'].units = 'Mg/month'

        f.variables[f'{j}'].long_name = f"Total monthly {j} emissions of tpt department"

        f.variables[f'{j}'][:] = tpt

    f.close()
        
    print('----------!!!meshing success!!!----------')

        


if __name__=="__main__":
    for year in [2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020]:
        for mon in range(1,13):
            d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
            b = str(d)
            c = b.split('-')
            if os.path.exists(f'/data/jjxiong/MEIC/tpt_{c[0]}{c[1]}'):
                shutil.rmtree(f'/data/jjxiong/MEIC/tpt_{c[0]}{c[1]}')
            os.makedirs(f'/data/jjxiong/MEIC/tpt_{c[0]}{c[1]}')
            print(year,mon)
            MEIC=save_MEIC_meshing_5(f'/data3/jjxiong/MEIC/{c[0]}-RADM2/{c[1]}',f'/data/jjxiong/MEIC/tpt_{c[0]}{c[1]}',year,mon)
            
# ------------------------------------

# @ project     :WRF-Chem-EC
# @ Author      :JJXiong
# @ EndTime     :2024/8/25
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES


# ------------------------------------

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
    EC550 = np.nanmean(EC550,axis=0)

    PH = to_np(getvar(data, "PH"))
    PHB = to_np(getvar(data, "PHB"))
    HGT = to_np(getvar(data, "HGT"))
    print(height_agl.shape)

    # 初始化 GMP 数组，应该与 PH 和 PHB 的维度匹配
    GMP = np.zeros(PH.shape)  # 变为 (45, 111, 111)

    # 扩展 HGT 的维度以匹配 PH 和 PHB 的维度
    HGT_expanded = np.expand_dims(HGT, axis=0)  # 变为 (1, 111, 111)
    HGT_expanded = np.tile(HGT_expanded, (PH.shape[0], 1, 1))  # 变为 (45, 111, 111)

    # 计算 GMP 的最后一层
    GMP[-1, :, :] = (PH[-1, :, :] + PHB[-1, :, :]) / 9.81 - HGT_expanded[-1, :, :]

    # 计算 PH 和 PHB 的平均值
    PH_avg = (PH[:-1, :, :] + PH[1:, :, :]) / 2  # 变为 (44, 111, 111)
    PHB_avg = (PHB[:-1, :, :] + PHB[1:, :, :]) / 2  # 变为 (44, 111, 111)

    # 计算 GMP
    GMP[:-1, :, :] = (PH_avg + PHB_avg) / 9.81 - HGT_expanded[:-1, :, :]  # 变为 (44, 111, 111)

    print(HGT.shape, GMP.shape)
    return EC550,height_agl/1000,lat,lon,GMP


if __name__=="__main__":
    input_path="/data3/jjxiong/WRF-Chem/WRF-3.9/run-03/"
    output_path="/data2/jjxiong/figure/WRF-Chem/resample_level/run34/"
    year=2012
    mon=7
    agl_mon_mean = np.zeros(44)
    gmp_mon_mean = np.zeros(45)
    for day in range(2,31):
        ec,agl,lat,lon,GMP = read_WF_data(input_path,year,mon,day)
        for z in range(agl.shape[0]):
            agl_z = []
            for i in range(agl.shape[1]):
                for j in range(agl.shape[2]):
                    agl_z.append(agl[z,i,j])
            agl_z = np.mean(agl_z)
            agl_mon_mean[z] = agl_z
        for z in range(GMP.shape[0]):
            gmp_z = []
            for i in range(GMP.shape[1]):
                for j in range(GMP.shape[2]):
                    gmp_z.append(GMP[z,i,j])
            gmp_z = np.mean(agl_z)
            gmp_mon_mean[z] = agl_z
    
    
    print(agl_mon_mean,agl_mon_mean.shape,gmp_mon_mean,gmp_mon_mean)
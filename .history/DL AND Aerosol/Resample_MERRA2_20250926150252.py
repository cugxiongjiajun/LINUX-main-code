# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/9/24
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import glob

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
    return np.array(CEN[::-1])



def get_MERRA2_morelayer_var_day(PATH,year,mon,day):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    

    for kind in ["A3cld","A3dyn","A3mstC","A3mstE","I3"]:
        f = nc.Dataset(PATH +f"{c[0]}/" + f"{c[1]}/" + f'MERRA2.{c[0]}{c[1]}{c[2]}.{kind}.2x25.nc4', 'r')
        if kind == "A3cld":
            time = f["time"][:]
            lev = f["lev"][:]
            altitule = get_v_grid()
            lat = f["lat"][:]
            lon = f["lon"][:]
            CLOUD = f["CLOUD"][:]
            OPTDEPTH = f["OPTDEPTH"][:]
            QI = f["QI"][:]
            QL = f["QL"][:]
            TAUCLI = f["TAUCLI"][:]
            TAUCLW = f["TAUCLW"][:]
        if kind =="A3dyn":
            DTRAIN = f["DTRAIN"][:]
            OMEGA = f["OMEGA"][:]
            RH = f["RH"][:]
            U = f["U"][:]
            V = f["V"][:]
        if kind =="A3mstC":
            DQRCU = f["DQRCU"][:]
            DQRLSAN = f["DQRLSAN"][:]
            REEVAPCN = f["REEVAPCN"][:]
            REEVAPLS = f["REEVAPLS"][:]
        if kind =="A3mstE":
            CMFMC = f["CMFMC"][:]
            PFICU = f["PFICU"][:]
            PFILSAN = f["PFILSAN"][:]
            PFLCU = f["PFLCU"][:]
            PFLLSAN = f["PFLLSAN"][:]
        if kind =="I3":
            PV = f["PV"][:]
            QV = f["QV"][:]
            T = f["T"][:]
    
    return time,lat,lon,altitule,CLOUD,OPTDEPTH,QI,QL,TAUCLI,TAUCLW,DTRAIN,OMEGA,RH,U,V,DQRCU,DQRLSAN,REEVAPCN,REEVAPLS,CMFMC,PFICU,PFILSAN,PFLCU,PFLLSAN,PV,QV,T

def get_CALIOP_Hour(CALIOP_PATH,year,mon,day,t):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(CALIOP_PATH + f'resample-caliop-{c[0]}{c[1]}{c[2]}-{t}' + '.nc')
    CALIOP_Hour = f.variables["Hour"][:]
    




if __name__=="__main__":
    path = "/data/gcdata/ExtData/GEOS_2x2.5/MERRA2/"

    get_MERRA2_morelayer_var_day(path,2019,1,1)



    


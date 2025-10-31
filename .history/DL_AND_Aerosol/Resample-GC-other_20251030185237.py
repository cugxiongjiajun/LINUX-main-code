# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/10/30
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import glob
from scipy.spatial import cKDTree
import itertools

# ------------------------------------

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


def get_GC_var_day(PATH,year,mon,day,lat_range = (0, 60), lon_range= (70, 150)):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')

    var_mapping = {
        "AerosolMass": ["CLOUD", "OPTDEPTH", "QI", "QL", "TAUCLI", "TAUCLW"],
        "Aerosols": ["DTRAIN", "OMEGA", "RH", "U", "V"],
        "SpeciesConc": ["DQRCU", "DQRLSAN", "REEVAPCN", "REEVAPLS"],
        "StateMet": ["CMFMC", "PFICU", "PFILSAN", "PFLCU", "PFLLSAN"]
    }

    for kind in ['AerosolMass','Aerosols','SpeciesConc','StateMet']
    f = nc.Dataset(PATH + f'')
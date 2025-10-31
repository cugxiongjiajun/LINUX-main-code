# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/10/21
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

def get_MERRA2_singlelayer_var_day(PATH,year,mon,day,lat_range = (0, 60), lon_range= (70, 150)):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')

    for kind in ["A1","I3"]:
        f = nc.Dataset(PATH +f"{c[0]}/" + f"{c[1]}/" + f'MERRA2.{c[0]}{c[1]}{c[2]}.{kind}.2x25.nc4', 'r')
        if kind == "I3":
            time = f["time"][:]
            lat = f["lat"][:]
            lon = f["lon"][:]
            PS = f["PS"][:]
        if kind == "A1":
            ALBEDO = f["ALBEDO"][:]
            CLDTOT = f["CLDTOT"][:]
            EFLUX = f[""][:]
            EVAP = f[""][:]
            FRSEAICE = f[""][:]
            FRSNO = f[""][:]
            GRN = f[""][:]
            GWETROOT = f[""][:]
            GWETTOP = f[""][:]
            HFLUX = f[""][:]
            LAI = f[""][:]
            LWI = f[""][:]
            LWGNT = f[""][:]
            LWTUP = f[""][:]
            PARDF = f[""][:]
            PARDR = f[""][:]
            PBLH = f[""][:]
            PRECANV = f[""][:]
            PRECCON = f[""][:]
            PRECLSC = f[""][:]
            PRECSNO = f[""][:]
            PRECTOT = f[""][:]
            QV2M = f[""][:]
            SEAICE00 = f[""][:]
            SEAICE10 = f[""][:]
            SEAICE20 = f[""][:]
            SEAICE30 = f[""][:]
            SEAICE40 = f[""][:]
            SEAICE50 = f[""][:]
            SEAICE60 = f[""][:]
            SEAICE70 = f[""][:]
            SEAICE80 = f[""][:]
            SEAICE90 = f[""][:]
            SLP = f[""][:]
            SNODP = f[""][:]
            SNOMAS = f[""][:]
            SWGDN = f[""][:]
            TO3 = f[""][:]
            TROPPT = f[""][:]
            TS = f[""][:]
            T2M = f[""][:]
            U10M = f[""][:]
            USTAR = f[""][:]
            V10M = f[""][:]
            Z0M = f[""][:]
            T10M = f[""][:]
            Q850 = f[""][:]

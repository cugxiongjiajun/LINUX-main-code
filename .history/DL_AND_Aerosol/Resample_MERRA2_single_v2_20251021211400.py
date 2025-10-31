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
            EFLUX = f["EFLUX"][:]
            EVAP = f["EVAP"][:]
            FRSEAICE = f["FRSEAICE"][:]
            FRSNO = f["FRSNO"][:]
            GRN = f["GRN"][:]
            GWETROOT = f["GWETROOT"][:]
            GWETTOP = f["GWETTOP"][:]
            HFLUX = f["HFLUX"][:]
            LAI = f["LAI"][:]
            LWI = f["LWI"][:]
            LWGNT = f["LWGNT"][:]
            LWTUP = f["LWTUP"][:]
            PARDF = f["PARDF"][:]
            PARDR = f["PARDR"][:]
            PBLH = f["PBLH"][:]
            PRECANV = f["PRECANV"][:]
            PRECCON = f["PRECCON"][:]
            PRECLSC = f["PRECLSC"][:]
            PRECSNO = f["PRECSNO"][:]
            PRECTOT = f["PRECTOT"][:]
            QV2M = f["QV2M"][:]
            SEAICE00 = f["SEAICE00"][:]
            SEAICE10 = f["SEAICE10"][:]
            SEAICE20 = f["SEAICE20"][:]
            SEAICE30 = f["SEAICE30"][:]
            SEAICE40 = f["SEAICE40"][:]
            SEAICE50 = f["SEAICE50"][:]
            SEAICE60 = f["SEAICE60"][:]
            SEAICE70 = f["SEAICE70"][:]
            SEAICE80 = f["SEAICE80"][:]
            SEAICE90 = f["SEAICE90"][:]
            SLP = f["SLP"][:]
            SNODP = f["SNODP"][:]
            SNOMAS = f["SNOMAS"][:]
            SWGDN = f["SWGDN"][:]
            TO3 = f["TO3"][:]
            TROPPT = f["TROPPT"][:]
            TS = f["TS"][:]
            T2M = f["T2M"][:]
            U10M = f["U10M"][:]
            USTAR = f["USTAR"][:]
            V10M = f["V10M"][:]
            Z0M = f["Z0M"][:]
            T10M = f["T10M"][:]
            Q850 = f["Q850"][:]

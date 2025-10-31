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
            ALBEDO: (24, 91, 144) float32
            CLDTOT: (24, 91, 144) float32
            EFLUX: (24, 91, 144) float32
            EVAP: (24, 91, 144) float32
            FRSEAICE: (24, 91, 144) float32
            FRSNO: (24, 91, 144) float32
            GRN: (24, 91, 144) float32
            GWETROOT: (24, 91, 144) float32
            GWETTOP: (24, 91, 144) float32
            HFLUX: (24, 91, 144) float32
            LAI: (24, 91, 144) float32
            LWI: (24, 91, 144) float32
            LWGNT: (24, 91, 144) float32
            LWTUP: (24, 91, 144) float32
            PARDF: (24, 91, 144) float32
            PARDR: (24, 91, 144) float32
            PBLH: (24, 91, 144) float32
            PRECANV: (24, 91, 144) float32
            PRECCON: (24, 91, 144) float32
            PRECLSC: (24, 91, 144) float32
            PRECSNO: (24, 91, 144) float32
            PRECTOT: (24, 91, 144) float32
            QV2M: (24, 91, 144) float32
            SEAICE00: (24, 91, 144) float32
            SEAICE10: (24, 91, 144) float32
            SEAICE20: (24, 91, 144) float32
            SEAICE30: (24, 91, 144) float32
            SEAICE40: (24, 91, 144) float32
            SEAICE50: (24, 91, 144) float32
            SEAICE60: (24, 91, 144) float32
            SEAICE70: (24, 91, 144) float32
            SEAICE80: (24, 91, 144) float32
            SEAICE90: (24, 91, 144) float32
            SLP: (24, 91, 144) float32
            SNODP: (24, 91, 144) float32
            SNOMAS: (24, 91, 144) float32
            SWGDN: (24, 91, 144) float32
            TO3: (24, 91, 144) float32
            TROPPT: (24, 91, 144) float32
            TS: (24, 91, 144) float32
            T2M: (24, 91, 144) float32
            U10M: (24, 91, 144) float32
            USTAR: (24, 91, 144) float32
            V10M: (24, 91, 144) float32
            Z0M: (24, 91, 144) float32
            T10M: (24, 91, 144) float32
            Q850: (24, 91, 144) float32

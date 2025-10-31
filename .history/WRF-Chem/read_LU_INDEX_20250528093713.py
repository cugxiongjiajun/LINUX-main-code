import numpy as np
from netCDF4 import Dataset
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER
import shapely.geometry as sgeom
from copy import copy
from wrf import to_np, getvar,get_cartopy, cartopy_xlim, cartopy_ylim, latlon_coords
import warnings

def read_PBL_day(inputpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inputpath + filename, "r")
    pblh = to_np(getvar(data,"PBLH",timeidx=ALL_TIMES, method="cat"))#[13:24,:,:]
    swdown = to_np(getvar(data,"SWDOWN",timeidx=ALL_TIMES, method="cat"))#[13:24,:,:]
    hfx = to_np(getvar(data,"HFX",timeidx=ALL_TIMES, method="cat"))#[13:24,:,:]
    hgt = to_np(getvar(data,"HGT",timeidx=ALL_TIMES, method="cat"))
    t2 = to_np(getvar(data,"T2",timeidx=ALL_TIMES, method="cat")) - 273.15
    dry_de_v = to_np(getvar(data,"DRYDEPVEL",timeidx=ALL_TIMES, method="cat"))
    pblh = np.array(np.nanmean(pblh,axis=0))
    swdown = np.array(np.nanmean(swdown,axis=0))
    hfx = np.array(np.nanmean(hfx,axis=0))
    hgt = np.array(np.nanmean(hgt,axis=0))
    t2 = np.array(np.nanmean(t2,axis=0))
    dry_de_v = np.array(np.nanmean(dry_de_v,axis=0))

    return pblh,hgt,t2,dry_de_v,swdown,hfx
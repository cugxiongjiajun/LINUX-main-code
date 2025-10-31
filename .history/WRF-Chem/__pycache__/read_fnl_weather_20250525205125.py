import netCDF4 as nc
import glob
import numpy as np 
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pyhdf.SD import SD
from wrf import getvar,to_np,ALL_TIMES

data=nc.Dataset("/data3/jjxiong/WRF-Chem/WRF-3.9/run-33-review1/fnl_20120706_00_00.nc")

pwat = data.variables["pwat"][:]
print(pwat.shape)

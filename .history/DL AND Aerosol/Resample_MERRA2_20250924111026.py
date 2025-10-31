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

def read_MERRA2_morelayer(PATH,year,mon,day):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    kind = ["A3cld","A3dyn","A3mstC","A3mstE","I3"]
    filelist = glob.glob(PATH + f'')



if __name__=="__main__":
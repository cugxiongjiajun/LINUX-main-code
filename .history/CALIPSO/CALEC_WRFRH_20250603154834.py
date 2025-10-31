# ------------------------------------

# @ project  :calipso_L2_AP_4.51_season
# @ Author   :JJXiong
# @ Time     :2024/1/16-19 —— 2024/8/27
# @ Email    :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import glob
import numpy as np 
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pyhdf.SD import SD
from scipy.integrate import simpson

# ------------------------------------
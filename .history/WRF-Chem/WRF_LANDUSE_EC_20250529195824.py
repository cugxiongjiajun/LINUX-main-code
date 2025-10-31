# ------------------------------------

# @ project     :WRF-Chem-LANDUSE-EC
# @ Author      :JJXiong
# @ EndTime     :2025/5/29
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
import pandas as pd
from scipy.integrate import simps
from pathlib import Path
from scipy import stats

# ------------------------------------
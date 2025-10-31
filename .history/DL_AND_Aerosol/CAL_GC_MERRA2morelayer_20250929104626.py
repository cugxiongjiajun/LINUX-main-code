# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/9/29
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime, timedelta
import profile_CALIOP_GC

# -----------------------------------

EC_GC = profile_CALIOP_GC.read_GC_data()
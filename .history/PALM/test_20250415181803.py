# ------------------------------------

# @ project     :PALM-station-matching
# @ Author      :JJXiong
# @ EndTime     :2025/4/15
# @ Email       :2361657963@qq.com

# ------------------------------------

import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.cm import ScalarMappable
import pandas as pd

# ------------------------------------
time = np.arange(73)
no2_station = [88
,88
,92
,95
,99
,104
,107
,113
,117
,120
,126
,126
,127
,126
,79
,33
,27
,27
,41
,53
,64
,78
,89
,86
,81
,83
,65
,70
,75
,83
,90
,93
,82
,90
,88
,90
,92
,91
,69
,40
,32
,36
,37
,36
,47
,71
,80
,79
,70
,70
,72
,77
,84
,86
,86
,89
,91
,94
,87
,78
,83
,69
,63
,73
,75
,79
,79
,70
,64
,69
,73
,74
,72
]

plt.plot(time, no2_station)
plt.show()










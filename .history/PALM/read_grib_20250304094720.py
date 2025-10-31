# ------------------------------------

# @ project     :PALM-read-grib
# @ Author      :JJXiong
# @ EndTime     :2025/3/4
# @ Email       :2361657963@qq.com

# ------------------------------------

import xarray as xr

# ------------------------------------

ds = xr.open_dataset("/data2/jjxiong/PALM/data/wuhan_mete/20200704/postvar202007040000000.grib", engine="cfgrib")
print("Variables:", list(ds.data_vars))






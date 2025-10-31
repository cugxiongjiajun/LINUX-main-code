# ------------------------------------

# @ project     :PALM-read-grib
# @ Author      :JJXiong
# @ EndTime     :2025/3/4
# @ Email       :2361657963@qq.com

# ------------------------------------

import xarray as xr

# ------------------------------------

# 打开 GRIB2 文件
ds = xr.open_dataset('example.grib2', engine='cfgrib')

# 查看所有变量及其属性
for var in ds:
    print(f"变量名: {var}")
    print(f"描述: {ds[var].attrs.get('long_name', 'N/A')}")
    print(f"单位: {ds[var].attrs.get('units', 'N/A')}")
    print(f"GRIB信息: {ds[var].attrs}")
    print("-" * 50)






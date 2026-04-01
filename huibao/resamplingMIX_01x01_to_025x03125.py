import xarray as xr
import numpy as np
import xesmf as xe
import os

# ----------------------------
# 1. 读取原始数据
# ----------------------------
path = "/home/jjxiong/code/huibao/emi_nox_total.nc"
ds_raw = xr.open_dataset(path)

# 确保提取的是 2D 数组 (lat, lon)
if 'time' in ds_raw['emi_nox'].dims:
    emi_data = ds_raw['emi_nox'].isel(time=0)
else:
    emi_data = ds_raw['emi_nox']

# ----------------------------
# 2. 构造源网格 ds_in
# ----------------------------
# 使用 np.clip 防止纬度溢出 [-90, 90]
lat_min_b = np.clip(ds_raw.lat.min().item() - 0.05, -90, 90)
lat_max_b = np.clip(ds_raw.lat.max().item() + 0.05, -90, 90)
lon_min_b = ds_raw.lon.min().item() - 0.05
lon_max_b = ds_raw.lon.max().item() + 0.05

# 构建带有边界的输入网格
ds_in = xe.util.grid_2d(
    lon0_b=lon_min_b, lon1_b=lon_max_b, d_lon=0.1,
    lat0_b=lat_min_b, lat1_b=lat_max_b, d_lat=0.1
)

# 关键：将原始数值赋给 ds_in
# 如果运行到这里报错 ValueError，说明 min/max 计算的步数与原数据差了1行，
# 此时需检查 ds_raw.lat 的顺序是升序还是降序
ds_in['emi_nox'] = (('lat', 'lon'), emi_data.values)

# ----------------------------
# 3. 构造目标网格 ds_out (裁剪区域)
# ----------------------------
ds_out = xe.util.grid_2d(
    lon0_b=70.0, lon1_b=140.0, d_lon=0.3125, 
    lat0_b=15.0, lat1_b=55.0, d_lat=0.25
)

# ----------------------------
# 4. 重采样
# ----------------------------
# method='conservative' 保证质量守恒
regridder = xe.Regridder(ds_in, ds_out, method='conservative', periodic=False)
NOx_resampled = regridder(ds_in['emi_nox'])

# ----------------------------
# 5. 将 2D 坐标转换为 1D 坐标并保存
# ----------------------------
# xesmf 生成的 ds_out 坐标是 2D 的，我们需要提取 1D 向量以符合标准习惯
out_lat_1d = ds_out.lat.values[:, 0]
out_lon_1d = ds_out.lon.values[0, :]

# 重新封装为带有 1D 坐标的 Dataset
ds_final = xr.Dataset(
    data_vars={
        'NOx': (['lat', 'lon'], NOx_resampled.values)
    },
    coords={
        'lat': (['lat'], out_lat_1d),
        'lon': (['lon'], out_lon_1d)
    },
    attrs=ds_raw.attrs # 继承原始全局属性
)

# 设置变量属性
ds_final['NOx'].attrs = emi_data.attrs
ds_final['lat'].attrs = {'units': 'degrees_north', 'long_name': 'latitude'}
ds_final['lon'].attrs = {'units': 'degrees_east', 'long_name': 'longitude'}

# 保存文件
output_file = "/home/jjxiong/code/huibao/MIX-01-NOx-025x03125.nc"
ds_final.to_netcdf(output_file)

print("-" * 30)
print(f"转换成功！")
print(f"输出文件: {output_file}")
print(f"输出维度: lat={len(out_lat_1d)}, lon={len(out_lon_1d)}")
print(f"原始总量 (加权估计): {(emi_data.values).sum():.4e}")
print(f"结果总量 (加权估计): {(ds_final['NOx'].values).sum():.4e}")

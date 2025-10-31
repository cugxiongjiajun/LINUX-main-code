import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

# 读取NC文件
ds = xr.open_dataset('/data2/jjxiong/PALM/palm/current_version_new4/JOBS/wuhan_post_4/OUTPUT/wuhan_post_4_xy.000.nc')

# 选择时间和高度层
time_idx = 0  # 第一个时间步
zu_idx =  1   # 选择高度层，例如zu_3d的第一个层

# 提取u和v数据，处理缺失值
u_data = ds.u_xy.isel(time=time_idx, zu_3d=zu_idx).values
u_data[u_data == -999999] = np.nan  # 处理缺失值

v_data = ds.v_xy.isel(time=time_idx, zu_3d=zu_idx).values
v_data[v_data == -999999] = np.nan  # 处理缺失值

# 获取坐标数据
xu = ds.xu.values  # u的x坐标
x = ds.x.values    # 中心点x坐标
y = ds.y.values    # 中心点y坐标
yv = ds.yv.values  # v的y坐标

# 创建目标网格（中心点x和y）
X_new, Y_new = np.meshgrid(x, y)

# 插值u到中心点网格
Xu_orig, Yu_orig = np.meshgrid(xu, y)
points_u = np.column_stack((Xu_orig.ravel(), Yu_orig.ravel()))
u_interp = griddata(points_u, u_data.ravel(), (X_new, Y_new), method='linear')

# 插值v到中心点网格
Xv_orig, Yv_orig = np.meshgrid(x, yv)
points_v = np.column_stack((Xv_orig.ravel(), Yv_orig.ravel()))
v_interp = griddata(points_v, v_data.ravel(), (X_new, Y_new), method='linear')

plt.figure(figsize=(12, 8))
stride = 10  # 采样步长，避免过于密集

# 绘制风矢量
Q = plt.quiver(
    X_new[::stride, ::stride], 
    Y_new[::stride, ::stride], 
    u_interp[::stride, ::stride], 
    v_interp[::stride, ::stride],
    scale=50  # 调整箭头比例，根据需要修改
)

# 添加参考箭头
plt.quiverkey(Q, X=0.9, Y=1.05, U=10, label='10 m/s', labelpos='E')

# 标签和标题
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.title(f'Horizontal Wind Field at z={ds.zu_3d[zu_idx].values} m, Time={ds.time[time_idx].values} s')

plt.show()
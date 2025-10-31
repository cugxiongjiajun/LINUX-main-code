import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl

# ------------------------------------
# 设置 matplotlib 配置
mpl.rcParams["mathtext.fontset"] = 'cm'  # 数学文字字体
mpl.rcParams["font.size"] = 12   # 字体大小
mpl.rcParams["axes.linewidth"] = 1   # 轴线边框粗细

# 打开 NetCDF 文件
f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version/JOBS/chem_wuhan1_1hour2/INPUT/chem_wuhan1_1hour2_static')

# 获取 x, y, street_type 数据
x = f.variables["x"][:]
y = f.variables["y"][:]
street = f.variables["street_type"][:]

# 查看 street_type 的唯一值
print('Original street:', np.unique(street))

# 查看 street 数值的最大值和最小值，确认分类是否正确
print(f'Min street value: {street.min()}')
print(f'Max street value: {street.max()}')

# 按照新的条件分类 street_type
# 大于等于 11 为 3 (主要道路)
# 大于等于 7 且小于 11 为 2 (side 道路)
# 大于 0 且小于 7 为 1 (非机动车道)
street[(street >= 11)] = 3  # 主要道路
street[(street >= 7) & (street < 11)] = 2  # side 道路
street[(street > 0) & (street < 7)] = 1  # 非机动车道

# 查看分类后的唯一值
print('Classified street:', np.unique(street))

# ------------------------------------
# 绘制街区图
plt.figure(figsize=(10, 8))

# 使用不同的颜色绘制街区图
# 1 - 非机动车道，2 - side 道路，3 - 主要道路
cmap = mpl.colors.ListedColormap(['gray', 'blue', 'red'])  # 为每个类别指定颜色

# 检查 street 数组的形状是否与图像的维度匹配
print(f"Street data shape: {street.shape}")
print(f"X data range: {x.min()} to {x.max()}")
print(f"Y data range: {y.min()} to {y.max()}")

# 绘制 street_type 的图像
# 传入 x, y 坐标以及相应的 street 类型
im = plt.imshow(street, cmap=cmap, origin='lower', extent=[x.min(), x.max(), y.min(), y.max()])

# 添加颜色条，说明不同颜色代表的道路类型
cbar = plt.colorbar(im, ticks=[1, 2, 3])
cbar.set_label('Street Type')
cbar.set_ticks([1, 2, 3])
cbar.set_ticklabels(['Non-motorized Lane', 'Side Road', 'Main Road'])

# 设置标题和标签
plt.title('Street Types Visualization')
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')

# 显示图形
plt.show()

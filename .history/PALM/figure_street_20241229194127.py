# ------------------------------------

# @ project     :PALM-street
# @ Author      :JJXiong
# @ EndTime     :2024/12/29
# @ Email       :2361657963@qq.com

# ------------------------------------

import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.cm import ScalarMappable

# ------------------------------------

#mpl.rcParams["font.family"] = 'Arial'  #默认字体类型
mpl.rcParams["mathtext.fontset"] = 'cm' #数学文字字体
mpl.rcParams["font.size"] = 12   #字体大小
mpl.rcParams["axes.linewidth"] = 1   #轴线边框粗细（默认的太粗了）

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version/JOBS/chem_wuhan1_1hour2/INPUT/chem_wuhan1_1hour2_static')

x = f.variables["x"][:]
y = f.variables["y"][:]
street = f.variables["street_type"][:]

print('street:',np.unique(street))

street[(street > 0) & (street < 7)] = 1
street[(street >= 7) & (street < 20)] = 2
print('street:',np.unique(street))

# ------------------------------------
# 绘制街区图
plt.figure(figsize=(10, 8))

# 使用不同的颜色绘制街区图
# 蓝色表示次要街区（值为1），红色表示主要街区（值为2）

# 创建一个色图，蓝色对应1，红色对应2
cmap = mpl.colors.ListedColormap(['blue', 'red'])

# 绘制 street_type 的图像
# 传入 x, y 坐标以及相应的 street 类型
plt.imshow(street, cmap=cmap, origin='lower', extent=[x.min(), x.max(), y.min(), y.max()])

# 添加颜色条，说明蓝色和红色代表的含义
cbar = plt.colorbar(ScalarMappable(cmap=cmap), ticks=[1, 2])
cbar.set_label('Street Type')
cbar.set_ticks([1, 2])
cbar.set_ticklabels(['Minor Streets', 'Major Streets'])

# 设置标题和标签
plt.title('Street Types Visualization')
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')

# 显示图形
plt.show()
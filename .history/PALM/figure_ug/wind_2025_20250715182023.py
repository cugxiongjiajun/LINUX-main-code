import matplotlib.pyplot as plt###引入库包
import numpy as np
import matplotlib as mpl
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.ticker as mticker
import netCDF4 as nc
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from netCDF4 import Dataset

mpl.rcParams["font.family"] = 'Arial'  #默认字体类型
mpl.rcParams["mathtext.fontset"] = 'cm' #数学文字字体
mpl.rcParams["font.size"] = 12   #字体大小
mpl.rcParams["axes.linewidth"] = 1   #轴线边框粗细（默认的太粗了）

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test4/OUTPUT/chem_wuhan2_test4_3d.000.nc')

x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
ta = f.variables["ta"][:]
T_HGT = Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test4/INPUT/chem_wuhan2_test4_static', 'r').variables["zt"][:]
zu_3d = f.variables["zu_3d"][:]
#print(u)
X, Y= np.meshgrid(x,y)
HGT_id = np.searchsorted(zu_3d, T_HGT)
j, i = np.meshgrid(np.arange(500), np.arange(500))
u = f.variables["u"][:][3,HGT_id, i, j]
v = f.variables["v"][:][3,HGT_id, i, j]
#u = np.flipud(u)
#v = np.flipud(v)

height_data = Dataset('/data2/jjxiong/PALM/palm/current_version_new5/JOBS/chem_wuhan2_test4/INPUT/chem_wuhan2_test4_static', 'r').variables['buildings_2d'][:]
height_data = np.flipud(height_data)
#height_data = np.flipud(height_data)
test = np.array(height_data)
#print(np.unique(test))
height_data[height_data < 5] = np.nan
#height_data = np.rot90(height_data, k=-1)
#height_data = np.rot90(height_data, k=-1)
#height_data = np.rot90(height_data, k=-1)
#height_data = np.flipud(height_data)

print(np.unique(height_data))
print(height_data.shape)

# 修改后的可视化部分
fig, ax = plt.subplots(figsize=(10, 8))

# 绘制建筑高度场
im = ax.imshow(height_data, cmap="rainbow", extent=[0, 5000, 0, 5000], 
               interpolation='nearest', vmin=3, vmax=123)
cbar1 = plt.colorbar(im, ax=ax, label='Building Height (m)', 
                    location='right', pad=0.05)

# 绘制风场箭头
q = ax.quiver(x, y, u, v, scale=200, color='k', width=0.0002,
             headwidth=4, headlength=7)

# 计算风速并绘制流线
wind_speed = np.sqrt(u**2 + v**2)
cmap = plt.cm.viridis
u1 = f.variables["u"][:]
v1 = f.variables["v"][:]
norm = plt.Normalize(vmin=np.min(np.sqrt(u1**2 + v1**2)), vmax=np.max(np.sqrt(u1**2 + v1**2)))
strm = ax.streamplot(x, y, u, v, color=wind_speed, cmap=cmap, norm=norm,
                    linewidth=1, arrowsize=1, density=2)

# 添加风速色条
cbar2 = plt.colorbar(strm.lines, ax=ax, label='Wind Speed (m/s)', 
                    location='right', pad=0.15)

# 添加图例和标注
ax.quiverkey(q, 0.95, 1.02, 1, '1 m/s', labelpos='E', coordinates='axes')
#plt.axhline(y[160], color='r', linestyle='-', linewidth=3, label='Section Line')

# 设置坐标轴和图题
plt.xlabel('X Coordinate (m)')
plt.ylabel('Y Coordinate (m)')
plt.title('Wind Field (Height = 5m) (2023-01-05-01:15:00)')
plt.xlim(0, 5000)
plt.ylim(0, 5000)

#plt.savefig('D:\\figure\\PALM\\chem_wuhan1_1hour2\\Wind_Field.png', dpi=1000, bbox_inches='tight')
plt.show()



import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar, to_np, ALL_TIMES
from matplotlib.colors import ListedColormap, BoundaryNorm

def read_LU_INDEX(inputpath, year, mon, day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename = f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00"
    data = nc.Dataset(inputpath + filename, "r")
    LU_INDEX = to_np(getvar(data, "LU_INDEX", timeidx=ALL_TIMES, method="cat"))
    LU_INDEX = np.array(np.nanmean(LU_INDEX, axis=0))
    return LU_INDEX

def landuse(LU_INDEX):
    # 将数据分为三类
    LU_classified = np.zeros_like(LU_INDEX, dtype=int)
    LU_classified[LU_INDEX == 1] = 0   # 城市区域
    LU_classified[LU_INDEX == 16] = 1  # 水体
    LU_classified[(LU_INDEX != 1) & (LU_INDEX != 16)] = 2  # 非城市区域

    # 定义颜色和标签
    colors = ['red', 'blue', 'green']
    labels = ['Urban Area', 'Water Body', 'Non-Urban Area']

    # 创建颜色映射
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    # 创建图形和坐标轴
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)
    img = ax.imshow(LU_classified, origin='lower', cmap=cmap, norm=norm)
    ax.axis('off')

    # 设置颜色条（右侧对齐，高度与主图一致）
    cax = fig.add_axes([0.88, 0.12, 0.03, 0.76])  # [左，下，宽，高]
    cbar = plt.colorbar(img, cax=cax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(labels)
    #cbar.set_label('Land Use Classes')

    plt.show()

if __name__ == "__main__":
    input_path = '/data3/jjxiong/WRF-Chem/WRF-3.9/run-33/'
    year = 2017
    mon = 7
    LU_INDEX = read_LU_INDEX(input_path, year, mon, 3)
    landuse(LU_INDEX)
    print("数组形状:", LU_INDEX.shape)
    print("唯一值:", np.unique(LU_INDEX).astype(int))
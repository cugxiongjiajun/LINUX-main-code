import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from wrf import getvar,to_np,ALL_TIMES
from matplotlib.colors import ListedColormap, BoundaryNorm

def read_LU_INDEX(inputpath,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename=(f"wrfout_d02_{c[0]}-{c[1]}-{c[2]}_12:00:00")
    data = nc.Dataset(inputpath + filename, "r")
    LU_INDEX = to_np(getvar(data,"LU_INDEX",timeidx=ALL_TIMES, method="cat"))
    LU_INDEX = np.array(np.nanmean(LU_INDEX,axis=0))
    return LU_INDEX

def landuse(LU_INDEX):
    # 定义独特的土地分类值并排序
    unique_values = [1, 2, 3, 5, 6, 7, 8, 10, 11, 14, 15, 16, 19, 22]
    #unique_values =[1,3,7,8,9,14,16,17,19]
    sorted_values = sorted(unique_values)

    # 生成边界列表：每个分类值对应的区间边界
    boundaries = [sorted_values[0] - 0.5]  # 初始边界
    for i in range(len(sorted_values) - 1):
        midpoint = (sorted_values[i] + sorted_values[i+1]) / 2  # 相邻值的中间点
        boundaries.append(midpoint)
    boundaries.append(sorted_values[-1] + 0.5)  # 最终边界

    # 创建颜色映射（使用 'tab20' 的14种颜色）
    cmap = ListedColormap(plt.cm.tab20.colors[:len(sorted_values)])
    norm = BoundaryNorm(boundaries, cmap.N)

    # 绘制土地分类图
    plt.figure(figsize=(10, 8))
    img = plt.imshow(LU_INDEX,origin='lower', cmap=cmap, norm=norm)

    # 添加颜色条并设置刻度为分类值
    cbar = plt.colorbar(img, ticks=sorted_values, shrink=0.6)
    cbar.set_label('Land Use Classes')

    plt.title('Land Use Classification Map')
    plt.axis('off')  # 关闭坐标轴
    plt.show()

if __name__=="__main__":
    input_path = '/data3/jjxiong/WRF-Chem/WRF-3.9/run-42/'
    year = 2017
    mon = 7
    LU_INDEX = read_LU_INDEX(input_path,year,mon,3)
    landuse(LU_INDEX)
    print(LU_INDEX.shape)
    print(np.unique(LU_INDEX).astype(int))
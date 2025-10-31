import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# 读取 NetCDF 文件
file_path = r"D:\PALM\static\wuhan_new\chem_wuhan2_static.nc"
ds = xr.open_dataset(file_path)

# 提取四个变量的数据数组并进行转置 (形状从 (500,500) -> (500,500) 但行列交换)
building = ds["building_type"].values.T    # 添加 .T 转置
vegetation = ds["vegetation_type"].values.T
water = ds["water_type"].values.T
pavement = ds["pavement_type"].values.T

# --- 步骤1: 创建综合分类矩阵 (基于转置后的数据) ---
classified = np.zeros_like(building, dtype=np.int8)
classified[building > 0] = 1    # 建筑类型 -> 编码1
classified[vegetation > 0] = 2  # 植被类型 -> 编码2
classified[water > 0] = 3       # 水域类型 -> 编码3
classified[pavement > 0] = 4    # 铺装类型 -> 编码4

# 验证数据唯一性（确保每个网格仅属于一个类型）
overlap_mask = (
    (building > 0).astype(int) + 
    (vegetation > 0).astype(int) + 
    (water > 0).astype(int) + 
    (pavement > 0).astype(int)
) > 1
if np.any(overlap_mask):
    print(f"警告: 发现 {np.sum(overlap_mask)} 个网格存在类型重叠！")

# --- 步骤2: 定义颜色映射和标签 ---
colors = ["red", "green", "blue", "lightgrey"]
cmap = ListedColormap(colors)
labels = ["Building", "Vegetation", "Water", "Pavement"]

# --- 步骤3: 绘制转置后的分类图 ---
plt.figure(figsize=(10, 8))

# 绘制转置后的分类矩阵
img = plt.imshow(
    classified,  # 注意：数据已经转置，无需额外操作
    cmap=cmap,
    vmin=1,
    vmax=4,
    origin="lower",  # 保持坐标原点在左下角
    aspect="auto"    # 自动调整纵横比
)

# 调整坐标轴标签（体现转置效果）
plt.xlabel("Original Y Index (转置后为X轴)")
plt.ylabel("Original X Index (转置后为Y轴)")
plt.title("Land Cover Classification (X-Y转置)")

# 添加色带
cbar = plt.colorbar(img, ticks=[1, 2, 3, 4])
cbar.ax.set_yticklabels(labels)

plt.tight_layout()
plt.show()
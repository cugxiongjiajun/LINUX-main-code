import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.integrate import simps

# 假设您已经有198个数据点
x = np.linspace(0, 10, 198)
# 生成一个带有多个凸起的数据序列
y = np.sin(x) + 0.2 * np.random.normal(size=x.size)  # 带有噪声的正弦波

# 可视化原始数据
plt.plot(x, y, label='Data with bumps', color='blue')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Data with Bumps')
plt.legend()
plt.show()

# 1. 查找局部峰值
peaks, _ = find_peaks(y)

# 2. 检查每个峰值的左侧和右侧点，以确定其是否形成凸起
bump_info = []
for peak in peaks:
    if peak > 0 and peak < len(y) - 1:
        # 确保是先增加后减少
        if y[peak - 1] < y[peak] > y[peak + 1]:
            # 计算凸起的高度
            height = y[peak] - min(y[peak - 1], y[peak + 1])  # 相邻点的最小值
            bump_info.append((x[peak], height))

# 3. 量化并打印凸起信息
if bump_info:
    for x_val, height in bump_info:
        print(f'找到凸起：位置 x = {x_val:.2f}, 高度 = {height:.4f}')
else:
    print("没有检测到凸起。")

# 4. 量化凸起的面积
if bump_info:
    for x_val, _ in bump_info:
        # 定义凸起的范围
        left_index = np.searchsorted(x, x_val - 0.5)  # 假设左右各0.5范围内
        right_index = np.searchsorted(x, x_val + 0.5)
        bump_area = simps(y[left_index:right_index], x[left_index:right_index])
        print(f'凸起面积在x = {x_val:.2f}附近: {bump_area:.4f}')
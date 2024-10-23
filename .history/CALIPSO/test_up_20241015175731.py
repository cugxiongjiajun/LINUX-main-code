import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.integrate import simps

# 假设你已经有198个数据点
x = np.linspace(0, 10, 198)
# 假设的指数函数
y_exp = np.exp(x / 10)
# 添加一些凸起
y = y_exp.copy()
y[70:130] += 0.2 * np.exp(-((x[70:130] - 7)**2) / 0.5)  # 形成一个凸起

# 可视化原始数据
plt.plot(x, y, label='Data with bump', color='blue')
plt.plot(x, y_exp, label='Exponential Function', color='orange', linestyle='--')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Data with Exponential Function Comparison')
plt.legend()
plt.show()

# 1. 使用平滑处理数据（可选）
# 使用简单的移动平均
y_smooth = np.convolve(y, np.ones(5)/5, mode='same')

# 2. 查找局部峰值
peaks, _ = find_peaks(y_smooth)

# 3. 检查每个峰值的左侧和右侧点，以确定其是否形成凸起
bump_info = []
for peak in peaks:
    if peak > 0 and peak < len(y_smooth) - 1:
        # 确保是先增加后减少
        if y_smooth[peak - 1] < y_smooth[peak] > y_smooth[peak + 1]:
            # 计算凸起的高度
            height = y_smooth[peak] - y_exp[peak]  # 与指数函数的差
            bump_info.append((x[peak], height))

# 4. 量化并打印凸起信息
if bump_info:
    for x_val, height in bump_info:
        print(f'找到凸起：位置 x = {x_val:.2f}, 高度 = {height:.4f}')
else:
    print("没有检测到凸起。")

# 5. 量化凸起的面积
if bump_info:
    for x_val, _ in bump_info:
        # 定义凸起的范围
        left_index = np.searchsorted(x, x_val - 0.5)  # 假设左右各0.5范围内
        right_index = np.searchsorted(x, x_val + 0.5)
        bump_area = simps(y_smooth[left_index:right_index], x[left_index:right_index])
        print(f'凸起面积在x = {x_val:.2f}附近: {bump_area:.4f}')
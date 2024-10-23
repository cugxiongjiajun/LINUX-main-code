import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# 定义归一化函数
def normalized_ex(x):
    return np.exp(x) / np.exp(10)

# 计算 y 从 0 到 1 的 x 范围
y_lower = 0.01  # 设定一个小值避免log(0)的情况
y_upper = 1.0

# 找到对应的 x 值
x_lower = np.log(y_lower) + 10
x_upper = np.log(y_upper) + 10

# 计算面积，面积 = ∫[x_lower, x_upper] (e^x / e^10) dx
area, error = quad(normalized_ex, x_lower, x_upper)

# 创建图形
x = np.linspace(0, 15, 100)  # 适当扩大范围以便可视化
y = normalized_ex(x)

plt.figure(figsize=(10, 6))
plt.plot(x, y, label='$\\frac{e^x}{e^{10}}$', color='blue')

# 填充积分区域
x_fill = np.linspace(x_lower, x_upper, 100)
y_fill = normalized_ex(x_fill)
plt.fill_between(x_fill, y_fill, color='lightblue', alpha=0.5)

# 添加标题和标签
plt.title('Area Under the Curve from $y=0$ to $y=1$')
plt.xlabel('$x$')
plt.ylabel('$\\frac{e^x}{e^{10}}$')
plt.axhline(0, color='black', lw=0.5, ls='--')
plt.axvline(0, color='black', lw=0.5, ls='--')

# 添加图例
plt.legend()

# 显示图形
plt.grid()
plt.show()

# 打印面积
print(f"The area between the curve and the y-axis from y=0 to y=1 is approximately: {area:.4f}")

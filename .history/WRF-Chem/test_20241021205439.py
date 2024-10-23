import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# 定义函数
def normalized_ex(x):
    return np.exp(x) / np.exp(10)

# 计算积分，面积 = ∫[0, 10] (e^x / e^10) dx
area, error = quad(normalized_ex, 0, 10)

# 定义 x 的范围
x = np.linspace(0, 10, 100)

# 计算归一化后的 e^x
y = normalized_ex(x)

# 创建图形
plt.figure(figsize=(10, 6))

# 绘制归一化后的 e^x 的曲线
plt.plot(x, y, label='$\\frac{e^x}{e^{10}}$', color='blue')

# 填充积分区域
x_fill = np.linspace(0, 10, 100)
y_fill = normalized_ex(x_fill)
plt.fill_between(x_fill, y_fill, color='lightblue', alpha=0.5)

# 添加标题和标签
plt.title('Normalized Integral of $e^x$ from 0 to 10')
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
print(f"The area between the curve and the y-axis from 0 to 10 is approximately: {area:.4f}")

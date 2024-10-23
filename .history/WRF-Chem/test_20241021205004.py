python
import numpy as np
import matplotlib.pyplot as plt

# 定义 x 的范围
x = np.linspace(0, 10, 100)
# 计算 e^x
y = np.exp(x)

# 创建图形
plt.figure(figsize=(10, 6))

# 绘制 e^x 的曲线
plt.plot(x, y, label='$e^x$', color='blue')

# 填充积分区域
x_fill = np.linspace(0, 10, 100)
y_fill = np.exp(x_fill)
plt.fill_between(x_fill, y_fill, color='lightblue', alpha=0.5)

# 添加标题和标签
plt.title('Integral of $e^x$ from 0 to 10')
plt.xlabel('$x$')
plt.ylabel('$e^x$')
plt.axhline(0, color='black', lw=0.5, ls='--')
plt.axvline(0, color='black', lw=0.5, ls='--')

# 添加图例
plt.legend()

# 显示图形
plt.grid()
plt.show()
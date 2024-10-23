import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simps

# 假设你有198个点的x和y坐标
x = np.linspace(0, 10, 198)  # 生成均匀分布的x值
y = np.exp(x) / np.exp(10)  # y值为一个类似指数的函数，归一化处理，确保y值在[0,1]之间

# 可视化这些点
plt.scatter(x, y, color='blue', label='Data points')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Data points Distribution')
plt.legend()
plt.show()

# 使用数值积分计算面积
area = np.trapz(y, x)  # 或者使用 simps(y, x)

print(f'与x轴的面积为: {area}')
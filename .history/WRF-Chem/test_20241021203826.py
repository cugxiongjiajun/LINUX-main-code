import numpy as np
from scipy.integrate import simps
import matplotlib.pyplot as plt

# 示例数据
x = np.array([0, 1, 2, 3, 4])  # x 值
y = np.array([0, 1, 0, 1, 0])  # y 值

# 反转 x 和 y 的关系
y_unique = np.unique(y)
x_for_y = np.interp(y_unique, y, x)

# 计算与 y 轴围成的面积
area_with_y_axis = simps(x_for_y, y_unique)
print(f"Calculated area with respect to the y-axis: {area_with_y_axis}")

# 手动计算
manual_area = 1  # 手动计算的结果
print(f"Manually calculated area: {manual_area}")

# 验证是否一致
assert np.isclose(area_with_y_axis, manual_area), "Area calculations do not match!"

# 绘制
plt.figure(figsize=(8, 5))
plt.plot(x, y, label='y = f(x)', color='blue')
plt.fill_betweenx(y, 0, x_for_y, color='lightgrey', alpha=0.5, label='Area with respect to y-axis')
plt.xlabel('x-axis')
plt.ylabel('y-axis')
plt.title('Area with Respect to the Y-Axis')
plt.legend()
plt.grid()
plt.show()
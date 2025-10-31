import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 示例数据（替换为实际数据）
observed = [15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
simulated = [18, 22, 27, 29, 34, 38, 43, 48, 53, 58]

# 或从CSV文件读取数据（假设有两列：Obs_NO2 和 Sim_NO2）
# data = pd.read_csv('no2_data.csv')
# observed = data['Obs_NO2']
# simulated = data['Sim_NO2']

# 计算统计指标
correlation_matrix = np.corrcoef(observed, simulated)
R = correlation_matrix[0, 1]
R_squared = R ** 2
rmse = np.sqrt(np.mean((np.array(observed) - np.array(simulated)) ** 2))

# 创建散点图
plt.figure(figsize=(8, 6))
plt.scatter(observed, simulated, alpha=0.6, edgecolors='w', label='Data Points')

# 添加y=x参考线
max_val = max(max(observed), max(simulated))
min_val = min(min(observed), min(simulated))
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='y = x')

# 添加统计信息
text_str = f'$R^2$ = {R_squared:.2f}\nRMSE = {rmse:.2f}'
plt.gca().text(0.05, 0.95, text_str, transform=plt.gca().transAxes,
               fontsize=12, verticalalignment='top',
               bbox=dict(facecolor='white', alpha=0.9))

# 添加标签和图例
plt.xlabel('Observed NO$_2$ (µg/m³)', fontsize=12)
plt.ylabel('Simulated NO$_2$ (µg/m³)', fontsize=12)
plt.title('Observed vs Simulated NO$_2$ Concentrations', fontsize=14)
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

plt.show()
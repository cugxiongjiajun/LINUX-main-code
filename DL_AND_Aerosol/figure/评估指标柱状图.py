import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ============ 1. 数据准备 ============ #
# 将你的表格数据整理为 DataFrame
data = {
    'Experiment': ['Exp-2017'] * 3 + ['Exp-2018'] * 3 + ['Exp-2019'] * 3,
    'Split': ['Train', 'Val', 'Test'] * 3,
    'R':    [0.803, 0.629, 0.666,  0.824, 0.652, 0.659,  0.763, 0.609, 0.651],
    'MAE':  [0.013, 0.015, 0.014,  0.013, 0.015, 0.014,  0.014, 0.015, 0.015],
    'RMSE': [0.032, 0.042, 0.039,  0.030, 0.041, 0.039,  0.033, 0.042, 0.041]
}
df = pd.DataFrame(data)

# ============ 2. 绘图设置 (SCI 风格) ============ #
# 设置字体和风格
sns.set_theme(style="whitegrid", font="Arial", font_scale=1.1)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 定义颜色 (蓝色系用于 Train/Val, 醒目的橙色用于 Test)
palette = {"Train": "#a6cee3", "Val": "#1f78b4", "Test": "#ff7f00"}

# ============ 3. 绘制三个子图 ============ #
metrics = ['R', 'MAE', 'RMSE']
titles = ['Correlation Coefficient (R)', 'Mean Absolute Error (MAE)', 'Root Mean Square Error (RMSE)']

for i, metric in enumerate(metrics):
    ax = axes[i]
    
    # 绘制柱状图
    sns.barplot(
        data=df, 
        x='Experiment', 
        y=metric, 
        hue='Split', 
        palette=palette, 
        ax=ax,
        edgecolor='black',  # 加边框更清晰
        linewidth=1,
        alpha=0.9
    )
    
    # 美化
    ax.set_title(titles[i], fontweight='bold', pad=15)
    ax.set_xlabel('')
    ax.set_ylabel(metric)
    
    # 在柱子上标注数值 (保留3位小数)
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3, fontsize=9)
    
    # 调整图例
    if i == 1: # 只在中间的图显示图例
        ax.legend(title='Dataset Split', loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
    else:
        ax.get_legend().remove()

    # 针对 R 值图，y轴范围设为 0-1
    if metric == 'R':
        ax.set_ylim(0, 1.0)
    else:
        # 误差图自动适应，留一点头部空间
        ax.margins(y=0.1)

plt.tight_layout()
plt.savefig('/home/jjxiong/figure/DL/CV_Performance_Comparison.png', dpi=300, bbox_inches='tight')
plt.show()
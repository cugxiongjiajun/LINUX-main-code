# ------------------------------------

# @ project     :scatter_ec
# @ Author      :JJXiong
# @ EndTime     :2025/11/18
# @ Email       :2361657963@qq.com
# @ env         :d2l_zh

# ------------------------------------

import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import matplotlib.colors as colors
from matplotlib import rcParams
import os
#import POST_CAL_GC

# ------------------------------------

# 设置字体大小
rcParams['font.size'] = 14
rcParams['font.family'] = 'DejaVu Sans'  # 确保支持英文

def plot_EC_density_scatter(nc_file_path, x, output_path=None, xlim=(0, 2), ylim=(0, 2)):
    """
    绘制CAL_EC_train vs GC_EC_train的密度散点图
    
    Parameters:
    -----------
    nc_file_path : str
        NetCDF文件路径
    output_path : str, optional
        输出图片路径，如果为None则不保存
    xlim : tuple, optional
        x轴范围
    ylim : tuple, optional
        y轴范围
    """
    
    # 读取数据
    print("📖 读取NetCDF文件...")
    ds = xr.open_dataset(nc_file_path)
    
    # 提取CAL_EC_train和GC_EC_train数据
    print("📊 提取CAL_EC_train和GC_EC_train数据...")
    cal_ec = ds[f'CAL_EC_{x}'].values  
    gc_ec = ds[f'GC_EC_{x}'].values    

    #mask = cal_ec >= 1e-4
    #cal_ec_clean = np.where(mask, cal_ec, np.nan)
    #gc_ec_clean = np.where(mask, gc_ec, np.nan)
    #print(f"原始点数: {cal_ec.size}")
    #print(f"过滤后点数: {cal_ec_clean.size}")

    #将多维数据展平为一维
    #cal_ec_flat = cal_ec_clean.flatten()
    #gc_ec_flat = gc_ec_clean.flatten()
    cal_ec_flat = cal_ec.flatten()
    gc_ec_flat = gc_ec.flatten()
    
    print(f"📊 原始数据点数量: {len(cal_ec_flat)}")
    
    # 移除NaN值
    valid_mask = ~(np.isnan(cal_ec_flat) | np.isnan(gc_ec_flat))
    cal_ec_valid = cal_ec_flat[valid_mask]
    gc_ec_valid = gc_ec_flat[valid_mask]
    
    print(f"📊 有效数据点数量: {len(cal_ec_valid)}")
    print(f"📊 数据范围 - CAL_EC: [{cal_ec_valid.min():.3f}, {cal_ec_valid.max():.3f}]")
    print(f"📊 数据范围 - GC_EC: [{gc_ec_valid.min():.3f}, {gc_ec_valid.max():.3f}]")
    
    # 关闭数据集
    ds.close()
    
    # 计算统计指标
    r_value = np.corrcoef(cal_ec_valid, gc_ec_valid)[0, 1]
    mae = np.mean(np.abs(gc_ec_valid - cal_ec_valid))
    rmse = np.sqrt(np.mean((gc_ec_valid - cal_ec_valid)**2))
    
    print(f"📈 统计指标 - R: {r_value:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}")
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 10))
    
    ######################################################################################
    #RD_EC_train_0 = POST_CAL_GC.calculate_residual_with_nan(gc_ec_valid, cal_ec_valid)
    ## 统计正值和负值的数量
    #positive_count = np.sum(RD_EC_train_0 > 0)
    #negative_count = np.sum(RD_EC_train_0 < 0)
    #zero_count = np.sum(RD_EC_train_0 == 0)
    #positive_ratio = (positive_count/(positive_count+negative_count)) * 100
    #negative_ratio = (negative_count/(positive_count+negative_count)) * 100
    #print('GC-CAL')
    #print(f"正值数量: {positive_count}")
    #print(f"负值数量: {negative_count}")
    #print(f"零值数量: {zero_count}")
    #print(f'正值占比: {positive_ratio} %' )
    #print(f'负值占比: {negative_ratio} %' )
    ########################################################################################

    # 使用hist2d创建密度散点图
    h, xedges, yedges, img = ax.hist2d(cal_ec_valid, gc_ec_valid, 
                                      bins=100,  # 调整bins数量控制精度
                                      range=[xlim, ylim],
                                      cmap='rainbow',
                                      norm=colors.LogNorm(),  # 使用对数标准化
                                      alpha=0.9)
    
    # 添加颜色条
    cbar = plt.colorbar(img, ax=ax, label='Point Density')
    cbar.set_label('Number of Points', fontsize=16, fontweight='bold')
    
    # 设置坐标轴范围
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    
    # 添加对角线 (y = x)
    ax.plot([xlim[0], xlim[1]], [xlim[0], xlim[1]], 
            'k--', linewidth=2, alpha=0.7, label='1:1 Line')
    
    # 计算并添加线性回归线
    slope, intercept, r_val, p_val, std_err = stats.linregress(cal_ec_valid, gc_ec_valid)
    regression_line = slope * np.array(xlim) + intercept
    ax.plot(xlim, regression_line, 
            'r-', linewidth=2, alpha=0.8, label=f'Regression Line (slope={slope:.3f})')
    
    # 设置坐标轴标签
    ax.set_xlabel('CALIOP', fontsize=18, fontweight='bold')
    ax.set_ylabel('GEOS-Chem', fontsize=18, fontweight='bold')
    
    # 设置标题
    ax.set_title('CAL_EC vs GC_EC - Training Data\nDensity Scatter Plot', 
                 fontsize=20, fontweight='bold', pad=20)
    
    # 在左上角添加统计信息框
    stats_text = f'R = {r_value:.4f}\nMAE = {mae:.4f}\nRMSE = {rmse:.4f}\nN = {len(cal_ec_valid):,}'
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
            fontsize=16, 
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, 
                     edgecolor='gray', linewidth=1),
            fontfamily='monospace')  # 使用等宽字体使数字对齐
    
    # 添加图例
    ax.legend(loc='lower right', fontsize=14, framealpha=0.8)
    
    # 设置网格
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    #if output_path:
    #    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    #    print(f"💾 图片已保存至: {output_path}")
    
    # 显示图片
    plt.show()
    
    return r_value, mae, rmse

# 使用示例
if __name__ == "__main__":
    a = 1
    if a == 1:
        x = 'train'
    else:
        x = 'val'

    # 文件路径
    nc_file_path = "/data2/jjxiong/TF_GC_outputdata/exp21_cv/exp21_cv_input_ec_Data.nc"
    output_image_path = "/data2/jjxiong/TF_GC_outputdata/exp21/CAL_GC_EC_scatter_density_plot.png"
    
    # 创建输出目录（如果不存在）
    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    
    # 绘制训练数据的散点图
    try:
        print("🎨 开始绘制CAL_EC_train vs GC_EC_train散点图...")
        r, mae, rmse = plot_EC_density_scatter(nc_file_path, x, output_image_path, 
                                                   xlim=(0, 2), ylim=(0, 2))
        print(f"✅ 绘图完成! R: {r:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}")
    except Exception as e:
        print(f"❌ 绘图过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    

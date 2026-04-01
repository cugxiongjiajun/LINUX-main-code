# ------------------------------------

# @ project     :scatter_aodscatter_aod
# @ Author      :JJXiong
# @ EndTime     :2025/11/27
# @ env         :python3116
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.gridspec as gridspec
import matplotlib.colors as colors
from scipy import stats

# ------------------------------------

def get_v_grid():
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt","r",encoding="gbk") as f:
        data=f.readlines()
    edg=data[::2]
    cen=data[1::2]
    EDG=[]
    CEN=[]
    for i in edg:
        i=i[35:41]
        EDG.append(float(i))
    for i in cen:
        i=i[35:41]
        CEN.append(float(i))
    return np.array(EDG[::-1]),np.array(CEN[::-1])

def read_data(path,year,mon,day,version):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    #f = nc.Dataset(path + f'TF-GC-inputdata-EC-{c[0]}{c[1]}{c[2]}.nc', 'r')
    f = nc.Dataset(path + f'TF-GC-outputdata-EC-{c[0]}{c[1]}{c[2]}-{version}.nc', 'r')
    EC_cal = f['EC_cal'][:] #(24, 33, 31, 23)
    EC_gc = f['EC_gc'][:]
    EC_tf = f['EC_tf'][:]
    lon = f['lon'][:]
    lat = f['lat'][:]
    return np.nanmean(EC_cal,axis=0),np.nanmean(EC_gc,axis=0),np.nanmean(EC_tf,axis=0),lon,lat

if __name__=="__main__":
    #path = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC/'
    path = '/data2/jjxiong/TF_GC_outputdata/resample/exp100_cv/v28/'
    al_box_edg,_ = get_v_grid()
    al_box = np.diff(al_box_edg)
    EC_cal_year = []
    EC_gc_year = []
    EC_tf_year = []
    version = 'v28'
    YEAR = 2018
    for year in [YEAR]:
        for mon in range(1,13):
            if mon in [1, 3, 5, 7, 8, 10, 12]:
                daynum = 31
            elif mon in [4, 6, 9, 11]:
                daynum = 30
            else:
                if (year % 4 == 0 & year % 100 != 0) | (year % 400 == 0):
                    daynum = 29
                else:
                    daynum = 28
            for day in range(1,daynum+1):
                try:
                    EC_cal_day,EC_gc_day,EC_tf_day,lon,lat = read_data(path,year,mon,day,version)
                    EC_cal_year.append(EC_cal_day)
                    EC_gc_year.append(EC_gc_day)
                    EC_tf_year.append(EC_tf_day)
                except:
                    print(f"{year}-{mon}-{day}" + ' is not found !')
                    continue
    
EC_cal_year = np.array(EC_cal_year)
EC_gc_year = np.array(EC_gc_year)
EC_tf_year = np.array(EC_tf_year)
#print(EC_cal_year.shape, EC_gc_year.shape)

AOD_gc = np.nansum(np.nanmean(EC_gc_year,axis=0)*al_box[1:24][np.newaxis, np.newaxis, :],axis = 2)
AOD_cal = np.nansum(np.nanmean(EC_cal_year,axis=0)*al_box[1:24][np.newaxis, np.newaxis, :],axis = 2)
AOD_tf = np.nansum(np.nanmean(EC_tf_year,axis=0)*al_box[1:24][np.newaxis, np.newaxis, :],axis = 2)

print(AOD_gc.shape)

########################################## 画图 #####################################################
# 计算统计指标
r_gc = np.corrcoef(AOD_cal.flatten(), AOD_gc.flatten())[0, 1]
mae_gc = np.mean(np.abs(AOD_cal - AOD_gc))
rmse_gc = np.sqrt(np.mean((AOD_cal - AOD_gc)**2))
r_tf = np.corrcoef(AOD_cal.flatten(), AOD_tf.flatten())[0, 1]
mae_tf = np.mean(np.abs(AOD_cal - AOD_tf))
rmse_tf = np.sqrt(np.mean((AOD_cal - AOD_tf)**2))
print(f"📈 统计指标GC - R: {r_gc:.4f}, MAE: {mae_gc:.4f}, RMSE: {rmse_gc:.4f}")
print(f"📈 统计指标TF - R: {r_tf:.4f}, MAE: {mae_tf:.4f}, RMSE: {rmse_tf:.4f}")

xlim = (0, 0.2)
ylim = (0, 0.2)

# 使用gridspec来精确控制布局
fig = plt.figure(figsize=(16, 12))

# 创建4行2列的网格，调整高度比例让标题更近
gs = gridspec.GridSpec(4, 2, 
                      height_ratios=[0.5, 20, 1, 0.5],  # 减小标题行高度，让标题更近
                      hspace=0.1, wspace=0.2)  # 减小垂直间距

# 添加大标题（跨越两列）
title_ax = fig.add_subplot(gs[0, :])
title_ax.text(0.5, 0.5, f'{YEAR} AOD', 
             fontsize=24, fontweight='bold', 
             horizontalalignment='center', verticalalignment='center',
             transform=title_ax.transAxes)
title_ax.axis('off')  # 隐藏坐标轴

# 创建两个主图子图
ax1 = fig.add_subplot(gs[1, 0])  # GC散点图
ax2 = fig.add_subplot(gs[1, 1])  # TF散点图

# 创建共享的颜色条（跨越两列）
cax = fig.add_subplot(gs[2, :])  # 共享颜色条

# 为了确保两个图使用相同的颜色映射，先计算全局的最大密度值
all_data_gc = np.histogram2d(AOD_cal.flatten(), AOD_gc.flatten(), 
                            bins=100, range=[xlim, ylim])[0]
all_data_tf = np.histogram2d(AOD_cal.flatten(), AOD_tf.flatten(), 
                            bins=100, range=[xlim, ylim])[0]
global_vmax = max(np.max(all_data_gc), np.max(all_data_tf))

# 使用散点图而不是hist2d来获得圆点效果
# 首先计算每个点的密度
from scipy.stats import gaussian_kde

def create_density_scatter(x, y, ax, cmap='rainbow', bins=100, point_size=20):  # 增大点的大小从8/10到20
    """创建密度散点图（圆点）"""
    # 计算二维直方图用于颜色映射
    heatmap, xedges, yedges = np.histogram2d(x, y, bins=bins, range=[xlim, ylim])
    
    # 找到每个点对应的密度值
    x_bins = np.digitize(x, xedges) - 1
    y_bins = np.digitize(y, yedges) - 1
    
    # 确保索引在范围内
    x_bins = np.clip(x_bins, 0, bins-1)
    y_bins = np.clip(y_bins, 0, bins-1)
    
    # 获取每个点的密度值
    densities = heatmap[x_bins, y_bins]
    
    # 过滤掉密度为0的点
    valid_mask = densities > 0
    x_valid = x[valid_mask]
    y_valid = y[valid_mask]
    densities_valid = densities[valid_mask]
    
    # 创建散点图，使用圆点标记
    scatter = ax.scatter(x_valid, y_valid, 
                        c=densities_valid, 
                        cmap=cmap,
                        norm=colors.LogNorm(vmin=1, vmax=100),  # 设置色棒范围为1到100 (10^0到10^2)
                        s=point_size,  # 点的大小 - 增大
                        alpha=0.7,
                        marker='o',  # 圆点
                        edgecolors='none')  # 无边框
    
    return scatter

# GC散点图（使用圆点）- 增大点的大小
scatter_gc = create_density_scatter(AOD_cal.flatten(), AOD_gc.flatten(), ax1, point_size=25)

# TF散点图（使用圆点）- 增大点的大小
scatter_tf = create_density_scatter(AOD_cal.flatten(), AOD_tf.flatten(), ax2, point_size=25)

# 设置坐标轴范围，确保长宽比一致
ax1.set_xlim(xlim)
ax1.set_ylim(ylim)
ax2.set_xlim(xlim)
ax2.set_ylim(ylim)

# 设置相同的纵横比，确保格子是正方形
ax1.set_aspect('equal')
ax2.set_aspect('equal')

# 添加对角线 (y = x)
ax1.plot([xlim[0], xlim[1]], [xlim[0], xlim[1]], 
        'k--', linewidth=2, alpha=0.7, label='1:1 Line')
ax2.plot([xlim[0], xlim[1]], [xlim[0], xlim[1]], 
        'k--', linewidth=2, alpha=0.7, label='1:1 Line')

# 计算并添加线性回归线
slope_gc, intercept_gc, _, _, _ = stats.linregress(AOD_cal.flatten(), AOD_gc.flatten())
regression_line_gc = slope_gc * np.array(xlim) + intercept_gc
ax1.plot(xlim, regression_line_gc, 
        'r-', linewidth=2, alpha=0.8, label=f'Regression Line (slope={slope_gc:.3f})')

slope_tf, intercept_tf, _, _, _ = stats.linregress(AOD_cal.flatten(), AOD_tf.flatten())
regression_line_tf = slope_tf * np.array(xlim) + intercept_tf
ax2.plot(xlim, regression_line_tf, 
        'r-', linewidth=2, alpha=0.8, label=f'Regression Line (slope={slope_tf:.3f})')

# 在左上角添加统计信息框（增大字体）- 移除slope显示
stats_text_gc = f'R = {r_gc:.4f}\nMAE = {mae_gc:.4f}\nRMSE = {rmse_gc:.4f}'
ax1.text(0.05, 0.95, stats_text_gc, transform=ax1.transAxes, 
        fontsize=14,  # 增大字体
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, 
                 edgecolor='gray', linewidth=1),
        fontfamily='monospace')

stats_text_tf = f'R = {r_tf:.4f}\nMAE = {mae_tf:.4f}\nRMSE = {rmse_tf:.4f}'
ax2.text(0.05, 0.95, stats_text_tf, transform=ax2.transAxes, 
        fontsize=14,  # 增大字体
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, 
                 edgecolor='gray', linewidth=1),
        fontfamily='monospace')

# 添加图例（增大字体）
ax1.legend(loc='lower right', fontsize=12, framealpha=0.8)  # 增大字体
ax2.legend(loc='lower right', fontsize=12, framealpha=0.8)  # 增大字体

# 设置网格
ax1.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax2.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

# 设置坐标轴标签（增大字体）
ax1.set_xlabel('CALIOP', fontsize=16, fontweight='bold')  # 增大字体
ax1.set_ylabel('GC', fontsize=16, fontweight='bold')  # 增大字体
ax2.set_xlabel('CALIOP', fontsize=16, fontweight='bold')  # 增大字体
ax2.set_ylabel('GC-TF', fontsize=16, fontweight='bold')  # 增大字体

# 设置坐标轴刻度 - 只在原点显示一个0.0
ax1.tick_params(axis='both', which='major', labelsize=14)
ax2.tick_params(axis='both', which='major', labelsize=14)

# 设置x轴和y轴的刻度位置，确保只在左下角显示一个0.0
#for ax in [ax1, ax2]:
#    # 获取当前的刻度位置
#    x_ticks = ax.get_xticks()
#    y_ticks = ax.get_yticks()
#    
#    # 设置x轴刻度标签：只在原点显示0.0，其他位置正常显示
#    x_ticklabels = []
#    for tick in x_ticks:
#        if tick == 0 and 0 in y_ticks:  # 只在原点位置显示0.0
#            x_ticklabels.append('0.0')
#        elif tick > 0:  # 其他正数位置正常显示
#            x_ticklabels.append(f'{tick:.1f}')
#        else:  # 负数位置不显示（因为范围是0-0.9）
#            x_ticklabels.append('')
#    
#    # 设置y轴刻度标签：只在原点显示0.0，其他位置正常显示
#    #y_ticklabels = []
#    #for tick in y_ticks:
#    #    if tick == 0 and 0 in x_ticks:  # 只在原点位置显示0.0
#    #        y_ticklabels.append('0.0')
#    #    elif tick > 0:  # 其他正数位置正常显示
#    #        y_ticklabels.append(f'{tick:.1f}')
#    #    else:  # 负数位置不显示（因为范围是0-0.9）
#    #        y_ticklabels.append('')
#    
#    ax.set_xticks(x_ticks)
#    ax.set_yticks(y_ticks)
#    ax.set_xticklabels(x_ticklabels)
#    #ax.set_yticklabels(y_ticklabels)

# 设置标题（增大字体）
ax1.set_title('GC vs CALIPSO', fontsize=18, fontweight='bold')  # 增大字体
ax2.set_title('GC-TF vs CALIPSO', fontsize=18, fontweight='bold')  # 增大字体

# 为两个图添加共享的水平颜色条（增大字体，设置范围为10^0到10^2）
cbar = fig.colorbar(scatter_tf, cax=cax, orientation='horizontal')
cbar.set_label('Point Density', fontsize=16, fontweight='bold')  # 增大字体
cbar.ax.tick_params(labelsize=14)  # 增大刻度标签字体

# 设置色棒的范围为10^0到10^2
cbar.set_ticks([1, 10, 100])  # 设置刻度为1, 10, 100
cbar.set_ticklabels(['$10^0$', '$10^1$', '$10^2$'])  # 设置刻度标签

# 调整布局
plt.tight_layout()
#plt.savefig(f'/home/jjxiong/figure/DL/exp100_cv/AOD_scatter_comparison_{YEAR}_{version}.png', 
#            dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
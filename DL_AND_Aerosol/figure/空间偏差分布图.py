# ------------------------------------
# @ project     : Vertically_Averaged_Bias_Map (ACP Style)
# @ Author      : JJXiong (Modified by Assistant)
# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker

# ================= 🎨 ACP 风格全局配置 =================
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
mpl.rcParams['mathtext.fontset'] = 'stixsans'
mpl.rcParams['axes.linewidth'] = 1.0
mpl.rcParams['font.size'] = 14

# ... (保留原有的基础配置函数 get_v_grid, get_latlon_grid, read_data, get_yearly_mean_data, get_region_mask, extract_region_profile) ...
# 为了节省篇幅，这里假设上述数据处理函数已定义 (或您可以直接复制之前的代码块)

# ------------------------------------
# 1. 基础配置与网格定义 (为了完整性，简单列出)
# ------------------------------------
def get_v_grid():
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt","r",encoding="gbk") as f:
        data=f.readlines()
    cen=data[1::2]
    CEN=[float(i[35:41]) for i in cen]
    return np.array(CEN[::-1])[1:24]

def get_latlon_grid():
    lon_arr = np.linspace(70, 150, 33)
    lat_arr = np.linspace(0, 60, 31)
    return lon_arr, lat_arr

def read_data(path, year, mon, day, version):
    time_str = f"{year}-{mon}-{day}"
    try:
        c = time_str.split('-')
        file_path = path + f'TF-GC-outputdata-EC-{c[0]}{c[1]}{c[2]}-{version}.nc'
        f = nc.Dataset(file_path, 'r')
        EC_cal = f['EC_cal'][:]
        EC_gc = f['EC_gc'][:]
        EC_tf = f['EC_tf'][:]
        f.close()
        return np.nanmean(EC_cal, axis=0), np.nanmean(EC_gc, axis=0), np.nanmean(EC_tf, axis=0)
    except:
        return None, None, None

def get_yearly_mean_data(path, year_list, version):
    list_cal, list_gc, list_tf = [], [], []
    print(f"Reading {year_list}...")
    for year in year_list:
        for mon in range(1, 13):
            # 简化逻辑
            daynum = 31 if mon in [1,3,5,7,8,10,12] else 30 if mon!=2 else 28
            for day in range(1, daynum + 1):
                d_cal, d_gc, d_tf = read_data(path, year, mon, day, version)
                if d_cal is not None:
                    list_cal.append(d_cal)
                    list_gc.append(d_gc)
                    list_tf.append(d_tf)
    if not list_cal: return None, None, None
    print(f"Loaded {len(list_cal)} days.")
    return np.nanmean(list_cal, axis=0), np.nanmean(list_gc, axis=0), np.nanmean(list_tf, axis=0)


# ------------------------------------
# 🔥 核心绘图函数 (美化版)
# ------------------------------------
def plot_vertically_averaged_bias_map_refined(mean_cal, mean_gc, mean_tf, lon_arr, lat_arr):
    """
    绘制全层垂直平均偏差空间分布图 (ACP Style)
    """
    # 1. 数据处理
    bias_gc_3d = mean_gc - mean_cal
    bias_tf_3d = mean_tf - mean_cal
    
    # 垂直平均 (0-6km, axis=2) -> (Lat, Lon)
    bias_gc_2d = np.nanmean(bias_gc_3d, axis=2).T
    bias_tf_2d = np.nanmean(bias_tf_3d, axis=2).T
    
    # 2. 🔥 设定整齐的色标范围 (关键修改)
    # 强制设为 -0.2 到 0.2，或者根据数据自动设为 -Max 到 +Max 并取整
    # 这里我们设定为 -0.2 到 0.2，每隔 0.02 一个刻度
    VMAX = 0.2
    VMIN = -VMAX
    # 生成 levels: -0.2, -0.18, ..., 0.2 (共 21 个级别)
    levels = np.linspace(VMIN, VMAX, 21)
    
    # 3. 绘图初始化
    fig = plt.figure(figsize=(15, 7))
    
    # 投影
    proj = ccrs.PlateCarree()
    extent = [70, 150, 0, 60]
    
    # --- 子图 1: GEOS-Chem Bias ---
    ax1 = fig.add_subplot(1, 2, 1, projection=proj)
    ax1.set_extent(extent, crs=proj)
    
    # 地图特征
    ax1.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.8, edgecolor='black')
    ax1.add_feature(cfeature.BORDERS.with_scale('50m'), linestyle='-', linewidth=0.5, edgecolor='gray')
    # 可选: 添加淡灰色陆地背景，如果数据是稀疏的很有用，如果是满覆盖则不需要
    # ax1.add_feature(cfeature.LAND, facecolor='#f5f5f5') 

    # 绘图 (contourf)
    cf1 = ax1.contourf(lon_arr, lat_arr, bias_gc_2d, levels=levels, 
                       cmap='RdBu_r', extend='both', transform=proj)
    
    ax1.set_title("(a) GEOS-Chem Vertically Averaged Bias", fontsize=14, fontweight='bold', pad=10)
    
    # 添加经纬度刻度
    gl1 = ax1.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle=':')
    gl1.top_labels = False
    gl1.right_labels = False
    gl1.xlabel_style = {'size': 11}
    gl1.ylabel_style = {'size': 11}

    # --- 子图 2: Transformer Bias ---
    ax2 = fig.add_subplot(1, 2, 2, projection=proj)
    ax2.set_extent(extent, crs=proj)
    
    ax2.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.8, edgecolor='black')
    ax2.add_feature(cfeature.BORDERS.with_scale('50m'), linestyle='-', linewidth=0.5, edgecolor='gray')

    cf2 = ax2.contourf(lon_arr, lat_arr, bias_tf_2d, levels=levels, 
                       cmap='RdBu_r', extend='both', transform=proj)
    
    ax2.set_title("(b) Transformer Vertically Averaged Bias", fontsize=14, fontweight='bold', pad=10)
    
    gl2 = ax2.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle=':')
    gl2.top_labels = False
    gl2.right_labels = False
    gl2.left_labels = False # 中间不显示纬度
    gl2.xlabel_style = {'size': 11}
    gl2.ylabel_style = {'size': 11}

    # --- 🔥 公共色标 (美化核心) ---
    # 调整色棒位置和宽度
    cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.7]) 
    
    # 绘制色棒
    cbar = fig.colorbar(cf2, cax=cbar_ax, orientation='vertical')
    
    # 设置色棒标签
    cbar.set_label('Mean Extinction Coef Bias [$\mathregular{km^{-1}}$]', fontsize=14, labelpad=15)
    
    # 🔥 设置整齐的刻度 (Ticks)
    # 我们希望刻度显示为: -0.2, -0.1, 0, 0.1, 0.2
    tick_locs = np.linspace(VMIN, VMAX, 5) # 5个主刻度
    cbar.set_ticks(tick_locs)
    cbar.ax.tick_params(labelsize=12) # 刻度字体大小
    
    # 标题
    plt.suptitle("Spatial Distribution of Vertically Averaged Bias (0-6 km)", fontsize=16, fontweight='bold', y=0.98)
    
    # 保存
    save_path = '/home/jjxiong/figure/DL/exp23_cv/Spatial_Mean_Bias_Map_ACP.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"🎉 Map saved to {save_path}")
    plt.show()

def plot_bias_map_below_limit(mean_cal, mean_gc, mean_tf, al, lon_arr, lat_arr, top_limit=2.0):
    """
    绘制指定高度（例如 2km）以下的垂直平均偏差空间分布图
    top_limit: 高度上限 (km)，默认 2.0
    """
    # 1. 找到高度小于 top_limit 的层索引
    # al 是高度数组，例如 [0.1, 0.3, ... 5.8, 6.0]
    layer_indices = np.where(al <= top_limit)[0]
    
    if len(layer_indices) == 0:
        print(f"Error: No layers found below {top_limit} km!")
        return

    print(f"Selecting layers below {top_limit} km. Layer indices: {layer_indices}")
    print(f"Altitude range: {al[layer_indices[0]]:.2f} - {al[layer_indices[-1]]:.2f} km")

    # 2. 计算 3D 偏差 (Lon, Lat, Alt)
    bias_gc_3d = mean_gc - mean_cal
    bias_tf_3d = mean_tf - mean_cal
    
    # 3. 只选取特定层进行垂直平均
    # 注意：mean_cal shape (33, 31, 23) -> (Lon, Lat, Alt)
    # 我们先切片取出特定层，再沿 axis=2 (Alt) 求平均
    
    # 原始 GC 偏差 (2km以下)
    bias_gc_below = bias_gc_3d[:, :, layer_indices]
    bias_gc_2d = np.nanmean(bias_gc_below, axis=2).T  # 转置为 (Lat, Lon)
    
    # Transformer 偏差 (2km以下)
    bias_tf_below = bias_tf_3d[:, :, layer_indices]
    bias_tf_2d = np.nanmean(bias_tf_below, axis=2).T

    # 4. 设定色标范围 (ACP 推荐整齐的刻度)
    # 2km 以下通常浓度较高，偏差可能比全层平均大，建议范围稍微设大一点，或者保持 0.2
    # 这里我们动态计算最大值，或者你可以强制设为 [-0.3, 0.3]
    # VMAX = 0.3  # 2km以下偏差可能较大，这里设宽一点
    VMAX = 0.2    # 如果想和之前的图保持一致，保持 0.2
    VMIN = -VMAX
    levels = np.linspace(VMIN, VMAX, 21)
    
    # 5. 绘图初始化
    fig = plt.figure(figsize=(15, 7))
    proj = ccrs.PlateCarree()
    extent = [70, 150, 0, 60]
    
    # --- 子图 1: GEOS-Chem Bias (< 2km) ---
    ax1 = fig.add_subplot(1, 2, 1, projection=proj)
    ax1.set_extent(extent, crs=proj)
    ax1.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.8, edgecolor='black')
    ax1.add_feature(cfeature.BORDERS.with_scale('50m'), linestyle='-', linewidth=0.5, edgecolor='gray')
    
    cf1 = ax1.contourf(lon_arr, lat_arr, bias_gc_2d, levels=levels, 
                       cmap='RdBu_r', extend='both', transform=proj)
    
    ax1.set_title(f"(a) GEOS-Chem Bias (< {top_limit} km)", fontsize=14, fontweight='bold', pad=10)
    
    # 经纬度刻度
    gl1 = ax1.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle=':')
    gl1.top_labels = False
    gl1.right_labels = False
    gl1.xlabel_style = {'size': 11}
    gl1.ylabel_style = {'size': 11}

    # --- 子图 2: Transformer Bias (< 2km) ---
    ax2 = fig.add_subplot(1, 2, 2, projection=proj)
    ax2.set_extent(extent, crs=proj)
    ax2.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.8, edgecolor='black')
    ax2.add_feature(cfeature.BORDERS.with_scale('50m'), linestyle='-', linewidth=0.5, edgecolor='gray')

    cf2 = ax2.contourf(lon_arr, lat_arr, bias_tf_2d, levels=levels, 
                       cmap='RdBu_r', extend='both', transform=proj)
    
    ax2.set_title(f"(b) Transformer Bias (< {top_limit} km)", fontsize=14, fontweight='bold', pad=10)
    
    gl2 = ax2.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle=':')
    gl2.top_labels = False
    gl2.right_labels = False
    gl2.left_labels = False
    gl2.xlabel_style = {'size': 11}
    gl2.ylabel_style = {'size': 11}

    # --- 公共色标 ---
    cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.7]) 
    cbar = fig.colorbar(cf2, cax=cbar_ax, orientation='vertical')
    cbar.set_label(f'Mean Bias (< {top_limit} km) [$\mathregular{{km^{{-1}}}}$]', fontsize=14, labelpad=15)
    
    # 设置整齐的刻度
    tick_locs = np.linspace(VMIN, VMAX, 5) 
    cbar.set_ticks(tick_locs)
    cbar.ax.tick_params(labelsize=12)
    
    # 总标题
    plt.suptitle(f"Spatial Distribution of Bias Below {top_limit} km", fontsize=16, fontweight='bold', y=0.98)
    
    # 保存
    save_path = f'/home/jjxiong/figure/DL/exp23_cv/Spatial_Bias_Map_Below_{int(top_limit)}km_ACP.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"🎉 Map saved to {save_path}")
    plt.show()

def plot_bias_improvement_map(mean_cal, mean_gc, mean_tf, al, lon_arr, lat_arr):
    """
    绘制绝对偏差改善分布图 (Improvement = |Bias_GC| - |Bias_TF|)
    正值表示 Transformer 使得误差减小（优化）；负值表示误差增大。
    """
    # 1. 计算 3D 偏差
    bias_gc_3d = mean_gc - mean_cal
    bias_tf_3d = mean_tf - mean_cal
    
    # 2. 计算 0-6km 垂直平均的“绝对偏差” (Mean Absolute Error, MAE)
    # 也就是在垂直方向上，先看整体的误差大小
    # 或者：先垂直平均 Bias，再取绝对值。通常推荐先垂直平均 Bias，看整体柱浓度的偏差改善。
    
    # 方法 A: 比较垂直平均后的偏差绝对值 (Column Bias Improvement)
    bias_gc_col = np.nanmean(bias_gc_3d, axis=2) # (Lon, Lat)
    bias_tf_col = np.nanmean(bias_tf_3d, axis=2)
    
    abs_bias_gc = np.abs(bias_gc_col).T # 转置为 (Lat, Lon)
    abs_bias_tf = np.abs(bias_tf_col).T
    
    # 3. 计算改善量 (Improvement)
    # 如果 GC 误差是 0.2，TF 误差是 0.05，则改善为 0.15 (正值)
    improvement = abs_bias_gc - abs_bias_tf
    
    # 4. 绘图
    fig = plt.figure(figsize=(10, 8))
    proj = ccrs.PlateCarree()
    extent = [70, 150, 0, 60]
    
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_extent(extent, crs=proj)
    
    # 地图特征
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.8, edgecolor='black')
    ax.add_feature(cfeature.BORDERS.with_scale('50m'), linestyle='-', linewidth=0.5, edgecolor='gray')
    
    # 设置色标：红正蓝负 (红色代表改进，蓝色代表变差)
    # 找到最大变化幅度，保证 0 点居中
    limit = np.nanmax(np.abs(improvement)) * 0.8 # 稍微缩一点以突显大部分区域
    levels = np.linspace(-limit, limit, 21)
    
    # 使用 RdBu_r colormap: Red=Positive(Improvement), Blue=Negative(Degradation)
    # 注意：通常 RdBu 是红正蓝负，这里我们需要 红色=正值(改进)
    cf = ax.contourf(lon_arr, lat_arr, improvement, levels=levels, 
                     cmap='RdBu_r', extend='both', transform=proj)
    
    # 标题
    ax.set_title("Absolute Bias Reduction (0-6 km)\n(Positive = Model Improvement)", fontsize=16, fontweight='bold', pad=12)
    
    # 经纬度
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle=':')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {'size': 12}
    gl.ylabel_style = {'size': 12}
    
    # 色棒
    cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.08, shrink=0.8)
    cbar.set_label('Reduction in Absolute Bias [$\mathregular{km^{-1}}$]', fontsize=14)
    
    # 统计全场平均改善量
    mean_improv = np.nanmean(improvement)
    ax.text(0.02, 0.02, f"Mean Improvement: {mean_improv:.4f} $km^{{-1}}$", transform=ax.transAxes,
            fontsize=12, fontweight='bold', bbox=dict(facecolor='white', alpha=0.9, edgecolor='red'))

    save_path = '/home/jjxiong/figure/DL/exp23_cv/Bias_Improvement_Map.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"🎉 Improvement Map saved to {save_path}")
    plt.show()

# ------------------------------------
# 程序入口
# ------------------------------------
if __name__ == "__main__":
    path = '/data2/jjxiong/TF_GC_outputdata/resample/exp23_cv/v28/'
    version = 'v28'
    year_list = [2019] # 根据需要修改
    
    al = get_v_grid()
    lon_arr, lat_arr = get_latlon_grid()
    
    # 读取数据
    mean_cal, mean_gc, mean_tf = get_yearly_mean_data(path, year_list, version)

    #if mean_cal is not None:
    #    plot_vertically_averaged_bias_map_refined(mean_cal, mean_gc, mean_tf, lon_arr, lat_arr)
    #else:
    #    print("Data load failed.")

    #if 'mean_cal' in locals() and mean_cal is not None:
    #    # 调用函数，指定 2.0 km
    #    plot_bias_map_below_limit(mean_cal, mean_gc, mean_tf, al, lon_arr, lat_arr, top_limit=2.0)
    #else:
    #    print("请先运行数据读取部分！")

    if 'mean_cal' in locals() and mean_cal is not None:
        plot_bias_improvement_map(mean_cal, mean_gc, mean_tf, al, lon_arr, lat_arr)
    else:
        print("请先读取数据！")
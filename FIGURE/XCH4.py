import os
import sys

# ================= 0. 环境设置 =================
os.environ['HDF5_DISABLE_VERSION_CHECK'] = '2'
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
import warnings
warnings.filterwarnings('ignore')

class SuppressStderr:
    def __init__(self):
        self.null_fd = os.open(os.devnull, os.O_RDWR)
        self.save_fd = os.dup(2)
    def __enter__(self):
        os.dup2(self.null_fd, 2)
    def __exit__(self, *_):
        os.dup2(self.save_fd, 2)
        os.close(self.null_fd)
        os.close(self.save_fd)

import math
import glob
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import numpy as np
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

# ================= 1. XCH4 计算核心函数 =================
def calculate_xch4_mean(data_dir):
    """
    读取 SpeciesConc 和 StateMet，计算 XCH4 (柱平均浓度)
    """
    # 构造文件路径 (同时匹配 9月 和 10月)
    # 注意：这里假设 StateMet 和 SpeciesConc 在同一个文件夹下
    conc_pattern = os.path.join(data_dir, 'GEOSChem.SpeciesConc.2023[0-1][0-9]*.nc4')
    met_pattern  = os.path.join(data_dir, 'GEOSChem.StateMet.2023[0-1][0-9]*.nc4')
    
    # 检查文件是否存在
    files_conc = sorted(glob.glob(conc_pattern))
    files_met = sorted(glob.glob(met_pattern))
    
    if not files_conc or not files_met:
        print(f"警告: 在 {data_dir} 未找到足够的文件 (Conc 或 Met 缺失)")
        return None
        
    print(f"正在处理: {data_dir}")
    print(f"  - 找到 {len(files_conc)} 个化学文件")
    print(f"  - 找到 {len(files_met)} 个气象文件")

    with SuppressStderr():
        try:
            # 1. 读取化学浓度 (SpeciesConc_CH4)
            ds_conc = xr.open_mfdataset(files_conc, combine='by_coords', parallel=True)
            # 2. 读取干空气质量 (Met_AD)
            #    drop_variables 可以加速读取，只保留我们需要的 Met_AD
            ds_met = xr.open_mfdataset(files_met, combine='by_coords', parallel=True)[['Met_AD']]
            
            # 3. 数据对其与计算
            # 确保两个数据集时间对齐 (GEOS-Chem 输出通常是对齐的)
            
            # 分子: 每一层的 CH4 质量 (实际上是摩尔数比例 * 质量权重)
            # CH4 (mol/mol) * AirMass (kg)
            weighted_ch4 = ds_conc['SpeciesConc_CH4'] * ds_met['Met_AD']
            
            # 对垂直层 (lev) 求和，得到“总柱量”
            total_ch4_column = weighted_ch4.sum(dim='lev')
            total_air_mass_column = ds_met['Met_AD'].sum(dim='lev')
            
            # 计算 XCH4 (mol/mol)
            xch4_2d = total_ch4_column / total_air_mass_column
            
            # 4. 计算时间平均 (9-10月平均) 并转换为 ppb
            xch4_final = xch4_2d.mean(dim='time') * 1e9
            
            # 立即触发计算 (Compute)
            result = xch4_final.compute()
            
        except Exception as e:
            sys.stderr.write(f"计算出错: {e}\n")
            return None
            
    return result

# ================= 2. 加载数据 =================
dir_gfed_on = '/data/jjxiong/GEOS-RUN/CH4/gc_2x25_47L_merra2_CH4_GFED_on/OutputDir'
dir_gfed_off = '/data/jjxiong/GEOS-RUN/CH4/gc_2x25_47L_merra2_CH4_GFED_off/OutputDir'

print(">>> 开始计算 XCH4 (这可能需要几分钟，因为涉及3D数据积分)...")
xch4_on = calculate_xch4_mean(dir_gfed_on)
xch4_off = calculate_xch4_mean(dir_gfed_off)

if xch4_on is None or xch4_off is None:
    sys.exit(1)

# ================= 3. 计算差异 =================
diff_data = xch4_on - xch4_off
max_diff = diff_data.max().item()
print(f"XCH4 最大差异值: {max_diff:.2f} ppb")

# ================= 4. 设定色标 =================
# XCH4 的数值通常比地表低 (因为平流层 CH4 浓度低)，所以范围要重新自适应
g_min = min(xch4_on.min().item(), xch4_off.min().item())
g_max = max(xch4_on.max().item(), xch4_off.max().item())

# 绝对值色标 (每 50 ppb 一个刻度)
interval_abs = 50 
vmin_abs = math.floor(g_min / interval_abs) * interval_abs
vmax_abs = math.ceil(g_max / interval_abs) * interval_abs
ticks_abs = np.arange(vmin_abs, vmax_abs + interval_abs, interval_abs)

# 差异色标 (XCH4 的差异通常比地表小，因为被整个大气柱稀释了)
# 如果地表差异是 100-700，XCH4 差异可能只有 10-50
# 我们先自适应，或者手动给一个较小的范围以便看清
vmax_diff_limit = math.ceil(max_diff / 5) * 5  # 向上取整到最近的5
if vmax_diff_limit < 10: vmax_diff_limit = 10  # 至少给个10
# 如果差异特别大，可以限制一下
if vmax_diff_limit > 50: vmax_diff_limit = 50 

ticks_diff = np.linspace(0, vmax_diff_limit, 6) # 生成6个均匀刻度

print(f"绝对浓度色标: {vmin_abs}-{vmax_abs}")
print(f"差异图色标: 0-{vmax_diff_limit}")

# ================= 5. 绘图 =================
fig, axes = plt.subplots(1, 3, figsize=(26, 7), subplot_kw={'projection': ccrs.PlateCarree()})
plt.subplots_adjust(wspace=0.15)

def beautify_ax(ax, title):
    ax.set_title(title, fontsize=16, pad=10)
    ax.coastlines()
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    return gl

# Plot 1
im1 = xch4_on.plot.pcolormesh(ax=axes[0], transform=ccrs.PlateCarree(), cmap='jet', vmin=vmin_abs, vmax=vmax_abs, add_colorbar=False)
beautify_ax(axes[0], 'XCH4 (Column Avg) - GFED ON')

# Plot 2
im2 = xch4_off.plot.pcolormesh(ax=axes[1], transform=ccrs.PlateCarree(), cmap='jet', vmin=vmin_abs, vmax=vmax_abs, add_colorbar=False)
gl2 = beautify_ax(axes[1], 'XCH4 (Column Avg) - GFED OFF')
gl2.left_labels = False

# Plot 3 (Difference)
im3 = diff_data.plot.pcolormesh(ax=axes[2], transform=ccrs.PlateCarree(), cmap='OrRd', vmin=0, vmax=vmax_diff_limit, add_colorbar=False)
gl3 = beautify_ax(axes[2], 'XCH4 Difference (ON - OFF)')
gl3.left_labels = False

# ================= 6. 添加色棒 =================
# Cbar 1
cax1 = fig.add_axes([0.13, 0.08, 0.5, 0.03]) 
cbar1 = fig.colorbar(im1, cax=cax1, orientation='horizontal', extend='both')
cbar1.set_label('XCH4 (ppb)', fontsize=13)
cbar1.set_ticks(ticks_abs)
cbar1.ax.set_xticklabels([f'{int(x)}' for x in ticks_abs], fontsize=12)

# Cbar 2
cax2 = fig.add_axes([0.67, 0.08, 0.2, 0.03])
cbar2 = fig.colorbar(im3, cax=cax2, orientation='horizontal', extend='max')
cbar2.set_label('XCH4 Difference (ppb)', fontsize=13)
cbar2.set_ticks(ticks_diff)
cbar2.ax.set_xticklabels([f'{x:.1f}' for x in ticks_diff], fontsize=12)

# ================= 7. 保存 =================
output_dir = '/home/jjxiong/figure/CH4'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
output_filename = os.path.join(output_dir, 'XCH4_SepOct2023.png')
plt.savefig(output_filename, dpi=300, bbox_inches='tight')

print(f"成功！XCH4 图片已保存至: {output_filename}")
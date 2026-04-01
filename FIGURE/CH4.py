import os
import sys

# ================= 0. 环境设置 =================
os.environ['HDF5_DISABLE_VERSION_CHECK'] = '2'
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
import warnings
warnings.filterwarnings('ignore')

# 静音类：屏蔽 HDF5 报错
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
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import numpy as np
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

# ================= 1. 数据读取函数 (升级版) =================
def get_mean_ch4_surface(data_dir):
    # 【关键修改】同时匹配 202309 和 202310 的文件
    # 使用 glob 的列表功能或者 xarray 的通配符
    # 这里我们用通配符匹配 202309* 和 202310*
    # 简单的做法是匹配 'GEOSChem.SpeciesConc.2023*.nc4' 然后在内部筛选时间
    # 但为了效率，我们直接构建文件列表
    import glob
    files_sep = glob.glob(os.path.join(data_dir, 'GEOSChem.SpeciesConc.202309*.nc4'))
    files_oct = glob.glob(os.path.join(data_dir, 'GEOSChem.SpeciesConc.202310*.nc4'))
    all_files = sorted(files_sep + files_oct)
    
    if not all_files:
        print(f"警告：在 {data_dir} 未找到 9月或10月 的文件")
        return None

    print(f"正在读取 {data_dir} (共 {len(all_files)} 个文件: 9月+10月) ...")
    
    with SuppressStderr():
        try:
            with xr.open_mfdataset(all_files, combine='by_coords', parallel=True) as ds:
                data_ch4 = ds['SpeciesConc_CH4']
                # 计算 9-10 月的总平均 -> 选地表 -> 换算单位
                ch4_mean = data_ch4.mean(dim='time').isel(lev=0) * 1e9
                result = ch4_mean.compute()
        except Exception as e:
            sys.stderr.write(f"读取出错: {e}\n")
            return None
    return result

# ================= 2. 加载数据 =================
dir_gfed_on = '/data/jjxiong/GEOS-RUN/CH4/gc_2x25_47L_merra2_CH4_GFED_on/OutputDir'
dir_gfed_off = '/data/jjxiong/GEOS-RUN/CH4/gc_2x25_47L_merra2_CH4_GFED_off/OutputDir'

ch4_on = get_mean_ch4_surface(dir_gfed_on)
ch4_off = get_mean_ch4_surface(dir_gfed_off)

if ch4_on is None or ch4_off is None:
    sys.exit(1)

# ================= 3. 计算差异 =================
diff_data = ch4_on - ch4_off
max_diff = diff_data.max().item()
min_diff = diff_data.min().item()
print(f"9-10月平均 最大差异值: {max_diff:.2f} ppb")
print(f"9-10月平均 最小差异值: {min_diff:.2f} ppb")

# ================= 4. 设定色标 (关键调整) =================
# A. 绝对浓度 (ON/OFF)
g_min = min(ch4_on.min().item(), ch4_off.min().item())
g_max = max(ch4_on.max().item(), ch4_off.max().item())
interval_abs = 200 
vmin_abs = math.floor(g_min / interval_abs) * interval_abs
vmax_abs = math.ceil(g_max / interval_abs) * interval_abs
ticks_abs = np.arange(vmin_abs, vmax_abs + interval_abs, interval_abs)

# B. 差异图 (Difference)
# 【重点】人为设置一个较低的上限，以便看清非东南亚地区的火灾
# 虽然最大值有 700+，但我们把色棒卡在 100，让超过 100 的地方变成深红
vmax_diff_limit = 100  
interval_diff = 20
ticks_diff = np.arange(0, vmax_diff_limit + interval_diff, interval_diff)

print(f"绝对浓度色标: {vmin_abs}-{vmax_abs}")
print(f"差异图色标: 0-{vmax_diff_limit} (超过部分显示为深红)")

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
    gl.xlabel_style = {'size': 11}
    gl.ylabel_style = {'size': 11}
    return gl

# 图 1: GFED ON
im1 = ch4_on.plot.pcolormesh(
    ax=axes[0], transform=ccrs.PlateCarree(),
    cmap='jet', vmin=vmin_abs, vmax=vmax_abs, add_colorbar=False
)
gl1 = beautify_ax(axes[0], 'CH4 Surface (GFED ON) [Sep-Oct 2023]')

# 图 2: GFED OFF
im2 = ch4_off.plot.pcolormesh(
    ax=axes[1], transform=ccrs.PlateCarree(),
    cmap='jet', vmin=vmin_abs, vmax=vmax_abs, add_colorbar=False
)
gl2 = beautify_ax(axes[1], 'CH4 Surface (GFED OFF) [Sep-Oct 2023]')
gl2.left_labels = False

# 图 3: DIFFERENCE
# 使用 extend='max' 箭头，表示超过 100 的数值也是红色
im3 = diff_data.plot.pcolormesh(
    ax=axes[2], transform=ccrs.PlateCarree(),
    cmap='OrRd', vmin=0, vmax=vmax_diff_limit, add_colorbar=False
)
gl3 = beautify_ax(axes[2], 'Difference (ON - OFF)')
gl3.left_labels = False

# ================= 6. 添加色棒 =================
# 色棒 1 (绝对值)
cax1 = fig.add_axes([0.13, 0.08, 0.5, 0.03]) 
cbar1 = fig.colorbar(im1, cax=cax1, orientation='horizontal', extend='both')
cbar1.set_label('CH4 Concentration (ppb)', fontsize=13)
cbar1.set_ticks(ticks_abs)
cbar1.ax.set_xticklabels([f'{int(x)}' for x in ticks_abs], fontsize=12)

# 色棒 2 (差异值)
cax2 = fig.add_axes([0.67, 0.08, 0.2, 0.03])
# extend='max' 很重要，它会在色棒右边画个尖尖，表示 >100 的值
cbar2 = fig.colorbar(im3, cax=cax2, orientation='horizontal', extend='max')
cbar2.set_label('GFED Contribution (ppb)', fontsize=13)
cbar2.set_ticks(ticks_diff)
cbar2.ax.set_xticklabels([f'{int(x)}' for x in ticks_diff], fontsize=12)

# ================= 7. 保存 =================
output_dir = '/home/jjxiong/figure/CH4'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
output_filename = os.path.join(output_dir, 'CH4_Impact_SepOct2023.png')
plt.savefig(output_filename, dpi=300, bbox_inches='tight')

print(f"成功！图片已保存至: {output_filename}")
# GEOS-Chem 逐小时数据整理脚本

脚本：`build_geoschem_hourly_daily.py`

## 依赖

```bash
conda install -c conda-forge netcdf4 numpy
# 或
pip install netCDF4 numpy
```

## 先检查 2018-01-01

```bash
python build_geoschem_hourly_daily.py \
  --input-dir /data3/jjxiong/GEOS-OUTPUT \
  --start 2018-01-01 \
  --inspect #这个表示只检查不输出
```

## 生成 2018 年 1—11 月全球逐小时、按天文件

```bash
python build_geoschem_hourly_daily.py \
  --input-dir /data3/jjxiong/GEOS-OUTPUT \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-01-01 \
  --end 2018-11-30 \
  --hemco-mode broadcast
```

输出示例：

```text
GEOSChem.MLHourly.20180101.nc4
GEOSChem.MLHourly.20180102.nc4
...
```

每个文件保留 24 个小时、原生 47 层，以及全球 91×144 网格。

## 裁剪区域示例

北美：

```bash
python build_geoschem_hourly_daily.py \
  --start 2018-01-01 --end 2018-11-30 \
  --lat-min 26 --lat-max 54 \
  --lon-min -130 --lon-max -70
```

东亚：

```bash
python build_geoschem_hourly_daily.py \
  --start 2018-01-01 --end 2018-11-30 \
  --lat-min 0 --lat-max 60 \
  --lon-min 70 --lon-max 150
```

## HEMCO 三种处理模式

- `broadcast`：把月文件唯一记录复制到每个日文件的 24 个小时。文件最方便，但重复存储很多数据。
- `separate`：每天文件不重复排放；每月另存一个 `HEMCO.MLSelected.YYYYMM.nc4`，推荐节省空间时使用。
- `omit`：暂不处理 HEMCO。

HEMCO 月文件只有一个时间记录，任何模式都不能从中恢复真实逐小时排放变化。

## 变量清单

变量清单集中在脚本开头的：

- `SPECIESCONC_VARS`
- `AEROSOLMASS_VARS`
- `AEROSOLS_VARS`
- `STATEMET_VARS`
- `HEMCO_VARS`

直接编辑这些列表即可增删变量。

## 其他常用参数

```text
--skip-missing-days    缺少日文件时跳过
--skip-missing-vars    缺少某个变量时警告并继续
--overwrite            覆盖已有输出
--no-derived-optics    不计算 AEC532 和柱 AOD
--compression-level 4  NetCDF 压缩级别
--time-chunk 4         每次读写 4 小时
```

正式批量运行前，建议先处理一天，再用：

```bash
ncdump -h /data2/jjxiong/GC/ML_hourly_daily/GEOSChem.MLHourly.20180101.nc4
```

检查维度、变量、单位和属性。






补充总结内容
：这些诊断量的属性多为 time-averaged，所以现在所说的“逐小时”是逐小时平均数据，不是瞬时状态。例如 SpeciesConc_SO4 就是逐小时平均的干空气混合比。

输出默认按天保存：

GEOSChem.MLHourly.20180101.nc4
GEOSChem.MLHourly.20180102.nc4
GEOSChem.MLHourly.20180103.nc4
...
GEOSChem.MLHourly.20181130.nc4

每个日文件结构大致为：

time = 24
lev  = 47
lat  = 91
lon  = 144

代码默认不做固定海拔重采样，因为四类日文件已经具有完全相同的水平网格和原生 GEOS-Chem 垂直层。这里进行的是：

变量筛选；
网格一致性检查；
可选经纬度裁剪；
NetCDF 压缩；
五类数据整理；
按天输出。
默认提取的变量

脚本开头有五个变量列表，可以直接增删。

当前状态：SpeciesConc

共 18 个变量：

SpeciesConc_SO4
SpeciesConc_NIT
SpeciesConc_NH4

SpeciesConc_BCPI
SpeciesConc_BCPO
SpeciesConc_OCPI
SpeciesConc_OCPO

SpeciesConc_DST1
SpeciesConc_DST2
SpeciesConc_DST3
SpeciesConc_DST4

SpeciesConc_SALA
SpeciesConc_SALC

SpeciesConc_SO2
SpeciesConc_NH3
SpeciesConc_HNO3
SpeciesConc_NO
SpeciesConc_NO2
质量浓度和空气质量：AerosolMass
AerMassSO4
AerMassNIT
AerMassNH4
AerMassBC
TotalOA
AerMassSAL
PM25
PM10

这些变量的原始维度均为：

(time, lev, lat, lon)

例如 PM₂.₅、SO₄、海盐和 TotalOA 都是三维逐小时质量浓度诊断。

532 nm 光学量：Aerosols

提取：

AODHyg532nm_SO4
AODHyg532nm_SALA
AODHyg532nm_SALC
AODHyg532nm_OCPI
AODHyg532nm_BCPI
AODSOAfromAqIsoprene532nm

AODDust532nm_bin1
...
AODDust532nm_bin7

这些是每一层的光学厚度，不是柱总 AOD。

代码还自动派生：
AOD532_selected_layer
AEC532_selected
AOD532_selected_column
其中：
AEC532=AODlayer/（Met_BXHEIGHT/1000）
Met_BXHEIGHT 的单位是米，因此输出 AEC 的单位为 km-1。

气象：StateMet
默认选择：
Met_U
Met_V
Met_OMEGA
Met_T
Met_SPHU
Met_PMID
Met_QL
Met_QI
Met_CLDF
Met_BXHEIGHT
Met_DELPDRY

Met_PBLH
Met_PHIS
Met_LWI
Met_TS
Met_SUNCOS
Met_PRECTOT
Met_FRLAND
Met_FROCEAN

降水仍保留原始逐小时平均率，例如 Met_PRECTOT 的单位为 mm day-1，代码不会错误地把它自动当作小时累计量。

排放：HEMCO

包括主要总排放、自然源和火灾排放：

EmisSO2_Total
EmisNO_Total
EmisNH3_Total
EmisSO4_Total

EmisBCPI_Total
EmisBCPO_Total
EmisOCPI_Total
EmisOCPO_Total
EmisSOAP_Total

EmisDST1_Total
EmisDST2_Natural
EmisDST3_Natural
EmisDST4_Natural
EmisSALA_Natural
EmisSALC_Natural
EmisDMS_Ocean

EmisSO2_BioBurn
EmisNO_BioBurn
EmisNH3_BioBurn
EmisBCPI_BioBurn
EmisBCPO_BioBurn
EmisOCPI_BioBurn
EmisOCPO_BioBurn

代码会按变量自身的维度处理。例如 EmisSO2_Total 是：

(time, lev, lat, lon)

单位为 kg/m2/s，不会再像旧代码那样统一沿 axis=1 求和。

HEMCO 月文件的特殊处理

你的 HEMCO 文件每月只有一个时间记录：

time = 1
lev  = 47
lat  = 91
lon  = 144

因此它本身无法提供真实的逐小时排放变化。脚本提供三种模式。

模式一：全部放进日文件

这是默认模式：

--hemco-mode broadcast

月文件唯一的排放场会复制到该月每个日文件的 24 个时间位置。这样训练时最方便，但需要明确理解：

这只是让维度和逐小时时间轴对齐，并没有产生真实的逐小时排放变化。

每个输出变量都会带上：

temporal_treatment =
"Single monthly HEMCO record repeated over each hourly output record"
模式二：HEMCO 每月单独保存
--hemco-mode separate

输出为：

HEMCO.MLSelected.201801.nc4
HEMCO.MLSelected.201802.nc4
...

日文件只记录对应的伴随 HEMCO 文件名。这种模式可以避免把完全相同的月排放每天复制一遍，正式生成全球数据时更节省磁盘空间。

模式三：暂时不输出排放
--hemco-mode omit
建议先执行检查模式

先不要直接跑 11 个月，先检查 2018 年 1 月 1 日：

python build_geoschem_hourly_daily.py \
  --input-dir /data3/jjxiong/GEOS-OUTPUT \
  --start 2018-01-01 \
  --inspect

它会输出：

五类文件是否存在；
四类日文件的时间是否完全一致；
lat/lon/lev 是否一致；
每个变量是否存在；
HEMCO 变量是二维排放还是三维排放；
最终输出网格大小。
生成 2018 年 1—11 月数据

把脚本放到服务器后运行：

python build_geoschem_hourly_daily.py \
  --input-dir /data3/jjxiong/GEOS-OUTPUT \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-01-01 \
  --end 2018-11-30 \
  --hemco-mode broadcast

时间范围以后可以直接修改，例如处理 2019 年：

python build_geoschem_hourly_daily.py \
  --start 2019-01-01 \
  --end 2019-12-31 \
  --hemco-mode broadcast
裁剪区域

默认不提供经纬度参数时保存全球数据。

例如东亚：

python build_geoschem_hourly_daily.py \
  --start 2018-01-01 \
  --end 2018-11-30 \
  --lat-min 0 \
  --lat-max 60 \
  --lon-min 70 \
  --lon-max 150 \
  --hemco-mode broadcast

北美：

python build_geoschem_hourly_daily.py \
  --start 2018-01-01 \
  --end 2018-11-30 \
  --lat-min 26 \
  --lat-max 54 \
  --lon-min -130 \
  --lon-max -70
生成一天以后检查
ncdump -h \
  /data2/jjxiong/GC/ML_hourly_daily/GEOSChem.MLHourly.20180101.nc4

也可以用：

python build_geoschem_hourly_daily.py \
  --start 2018-01-01 \
  --end 2018-01-01

先只生成一天。

脚本已经通过 Python 语法检查和命令行入口检查。当前执行环境没有安装 netCDF4，也不能访问你服务器上的 /data3/jjxiong/GEOS-OUTPUT，因此尚未对真实文件完成一次端到端运行；--inspect 就是为第一次服务器验证准备的。
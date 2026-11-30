# 02_compute_normalization_stats.py 使用说明

## 1. 脚本用途

`02_compute_normalization_stats.py` 用于根据 `01_build_sample_index.py` 生成的**训练样本索引**，计算机器学习训练需要的归一化统计量。

它处理的机器学习任务是：

```text
X(t) + M(t) + E(t) -> X(t+1)
```

推荐模型预测状态增量：

```text
ΔX(t) = X(t+1) - X(t)
```

因此本脚本会分别计算：

```text
state       ：化学状态 X
delta_state ：状态增量 X(t+1)-X(t)
met3d       ：三维气象变量
met2d       ：二维气象变量
emission3d  ：三维排放变量
emission2d  ：二维排放变量
```

脚本不会生成新的大型 NetCDF 文件。它会流式读取现有的每日文件，最终写出：

```text
NPZ  ：后续 Dataset 和训练代码直接读取
CSV  ：人工查看每个变量、每一层的统计量
JSON ：记录数据范围、参数和统计方法
```

---

## 2. 为什么必须在模型之前计算归一化统计

不同变量的数值范围差别很大。例如：

```text
SpeciesConc：可能非常小
温度        ：约数百 K
风速        ：约数十 m s-1
排放通量    ：大量为 0，并有极端大值
```

如果直接把原始值送入神经网络，量级较大的变量会主导优化过程。

一般归一化形式为：

```text
z = (x - mean) / safe_std
```

其中：

```text
safe_std = std
```

但如果某个变量或某一层的标准差为 0 或极小，脚本会令：

```text
safe_std = 1
```

以避免除零。

标准差使用总体标准差：

```text
std = sqrt(sum((x-mean)^2) / N)
```

也就是：

```text
ddof = 0
```

这适合用于机器学习归一化。

---

## 3. 防止数据泄漏

归一化参数只能使用训练集计算。

不能使用：

```text
验证集
测试集
```

否则验证和测试数据的分布信息会提前进入训练过程。

当前示例索引：

```text
sample_index_20180101_20180531_train.csv
```

只包含：

```text
2018-01-01 至 2018-03-31
```

因此本脚本应读取这个 `train.csv`，而不是直接把验证集和测试集也混进来。

脚本默认参数为：

```bash
--split train
```

如果传入主索引：

```text
sample_index_20180101_20180531.csv
```

它也会自动筛选：

```text
split == train
```

正式统计时不要使用：

```bash
--split all
```

除非明确是在做测试，而不是生成正式归一化参数。

---

## 4. 半点时间戳不会造成问题

当前日文件中的时间是：

```text
00:30
01:30
02:30
...
23:30
```

这是因为变量多为逐小时平均量，时间戳表示平均时间窗的中心。

例如：

```text
00:30 约代表 00:00—01:00 的平均场
01:30 约代表 01:00—02:00 的平均场
```

所以：

```text
00:30 -> 01:30
```

仍然是严格的一小时样本。

归一化统计只读取索引指定的数据记录，不要求时间必须是整点，因此不需要把时间强行减去 30 分钟。

---

## 5. 脚本使用哪些时间记录

不同组的统计范围略有不同。

### 5.1 state

状态归一化使用训练样本中：

```text
input 时间
+
target 时间
```

的并集。

例如训练时段内有：

```text
00:30 -> 01:30
01:30 -> 02:30
```

状态统计只会把：

```text
00:30
01:30
02:30
```

各统计一次，不会因为 `01:30` 同时是前一个样本的 target 和后一个样本的 input 而重复计算。

这样能够覆盖训练时段内完整的状态分布。

### 5.2 delta_state

严格按照索引中的样本对计算：

```text
X(t+1) - X(t)
```

例如：

```text
X(01:30) - X(00:30)
```

跨日样本也正常计算：

```text
X(次日00:30) - X(当日23:30)
```

但训练/验证边界样本已经在 01 脚本中排除，因此不会使用：

```text
2018-03-31 23:30 -> 2018-04-01 00:30
```

### 5.3 met3d 和 met2d

气象变量只统计模型输入时刻：

```text
M(t)
```

不会使用目标时刻的气象作为输入归一化样本。

### 5.4 emissions

排放也只统计输入时刻：

```text
E(t)
```

---

## 6. 默认变量

变量清单与 `build_geoschem_hourly_daily.py` 保持一致。

### 6.1 state 和 delta_state

共 18 个状态变量：

```text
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
```

这些变量均按原生 47 个 GEOS-Chem 层分别统计。

---

### 6.2 met3d

```text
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
```

每个变量的统计数组形状为：

```text
[变量数, 47]
```

---

### 6.3 met2d

```text
Met_PBLH
Met_PHIS
Met_LWI
Met_TS
Met_SUNCOS
Met_PRECTOT
Met_FRLAND
Met_FROCEAN
```

这些变量没有 `lev` 维度。为保持 NPZ 结构一致，输出形状为：

```text
[变量数, 1]
```

---

### 6.4 emission3d

```text
EmisSO2_Total
EmisNO_Total
EmisNH3_Total
EmisSO4_Total
EmisBCPI_Total
EmisBCPO_Total
EmisOCPI_Total
EmisOCPO_Total
EmisSOAP_Total
```

输出形状：

```text
[9, 47]
```

---

### 6.5 emission2d

```text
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
```

输出形状：

```text
[14, 1]
```

---

## 7. 为什么三维变量按层统计

同一个变量在近地面与高空的数量级可能差别很大。

因此不能只对整个四维变量计算一个全局均值和标准差。

本脚本对三维变量计算：

```text
mean[variable, lev]
std[variable, lev]
```

即每个变量、每个 GEOS-Chem 层都有独立归一化参数。

例如：

```text
SpeciesConc_SO4 第 0 层
SpeciesConc_SO4 第 1 层
...
SpeciesConc_SO4 第 46 层
```

分别统计。

脚本保留原生 47 层，不进行固定海拔重采样。

---

## 8. 排放的 asinh 变换

排放变量通常：

```text
大量为 0
分布明显右偏
少数网格值非常大
```

直接做普通 z-score 可能不稳定。

脚本默认先变换：

```text
E_transformed = asinh(E / scale)
```

再计算：

```text
mean_transformed
std_transformed
```

模型训练时应执行：

```text
E1 = asinh(E / scale)
E_norm = (E1 - mean) / safe_std
```

### 8.1 scale 如何确定

脚本为每个排放变量、每个垂直层自动计算独立的 `scale`。

主要依据：

```text
原始排放的近似 p01
原始排放的近似 p99
原始排放的精确 min/max
```

这样既能压缩极端值，也不会把不同变量强行使用同一个尺度。

### 8.2 同时保存原始排放统计

输出中同时包含：

```text
emission3d_raw
emission2d_raw
```

以及变换后的：

```text
emission3d
emission2d
```

因此可以比较：

```text
原始排放分布
asinh 变换后的分布
```

### 8.3 关闭排放变换

可以使用：

```bash
--emission-transform none
```

此时模型输入归一化为：

```text
(E - mean) / safe_std
```

第一版推荐保留默认：

```bash
--emission-transform asinh
```

---

## 9. 当前月 HEMCO 数据的高效处理

当前 HEMCO 原文件每月只有一个时间记录，之前的整理脚本把同一个月场广播到每天的 24 个时间位置。

如果逐小时重复读取，将会反复读取完全相同的数组。

因此默认：

```bash
--emission-reference-mode monthly
```

处理逻辑是：

1. 每个月只读取一次 HEMCO 场；
2. 统计该月有多少个训练输入小时；
3. 使用该小时数作为权重更新均值和标准差。

例如某个月有 744 个训练输入小时：

```text
读取月排放一次
权重 = 744
```

其统计结果与把同一个排放场复制 744 次后逐次统计相同，但 I/O 小得多。

### 9.1 当前数据应使用 monthly

当前数据来自：

```text
每月一个 HEMCO 记录
-> 广播到逐小时日文件
```

因此应保留默认：

```bash
--emission-reference-mode monthly
```

### 9.2 未来真实逐小时排放

如果以后重新输出了真实逐小时 HEMCO，不再是月场广播，应使用：

```bash
--emission-reference-mode indexed
```

它会按照索引中的每个唯一：

```text
hemco_file + hemco_time_index
```

读取排放。

这个模式更加通用，但读取量可能很大。

---

## 10. 精确统计和近似统计

### 10.1 精确流式统计

以下结果遍历所有有效训练网格值，属于精确统计：

```text
count
total_count
missing_count
mean
variance
std
safe_std
min
max
missing_fraction
zero_fraction
negative_fraction
```

脚本使用并行 Welford 合并公式计算均值和方差，避免把全部数据一次性加载到内存。

### 10.2 近似分位数

以下结果使用有限容量蓄水池近似：

```text
p01
p50
p99
```

因为如果保存所有变量、所有层、所有网格和所有小时的值，内存需求会非常大。

默认参数：

```text
每个变量/层蓄水池容量：2048
每次每层抽取空间点数：32
每隔 24 个时间记录采样一次
随机种子：42
```

这些分位数主要用于：

```text
数据质量检查
确定裁剪范围
确定排放 asinh scale
发现异常值
```

均值和标准差不受近似采样影响。

---

## 11. 安装依赖

脚本依赖：

```text
Python >= 3.9
numpy
pandas
netCDF4
```

当前环境名为：

```text
python3116
```

可以检查：

```bash
python - <<'PY'
import numpy
import pandas
import netCDF4

print("numpy :", numpy.__version__)
print("pandas:", pandas.__version__)
print("netCDF4:", netCDF4.__version__)
PY
```

---

## 12. 第一步：check-only 检查

先不要立即读取全部训练数据。

运行：

```bash
python -u 02_compute_normalization_stats.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --check-only
```

它会检查：

```text
索引是否存在
索引字段是否完整
样本是否严格相差一小时
输入和目标文件是否存在
HEMCO 文件是否存在
首个日文件中的状态变量是否齐全
首个日文件中的气象变量是否齐全
首个 HEMCO 文件中的排放变量是否齐全
变量维度和单位
```

`check-only` 不计算统计量，也不写输出。

---

## 13. 第二步：小规模试运行

正式运行前，建议只使用前 48 个训练样本：

```bash
python -u 02_compute_normalization_stats.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization_smoke \
  --max-samples 48 \
  --quantile-reservoir 512 \
  --overwrite
```

这一步用于验证：

```text
NetCDF 能否正常读取
所有变量维度是否符合预期
state/delta 是否能正常计算
排放 asinh 是否能正常计算
NPZ、CSV、JSON 是否能写出
```

注意：

```text
max-samples 生成的统计量不能用于正式训练
```

---

## 14. 第三步：正式运行当前训练集

当前索引划分是：

```text
训练：2018 年 1—3 月
验证：2018 年 4 月
测试：2018 年 5 月
```

正式命令：

```bash
python -u 02_compute_normalization_stats.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar
```

默认已经包含：

```text
state
delta_state
met3d
met2d
emissions
```

默认排放设置为：

```text
asinh
monthly
```

等价于显式写：

```bash
python -u 02_compute_normalization_stats.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar \
  --groups state,delta_state,met3d,met2d,emissions \
  --emission-transform asinh \
  --emission-reference-mode monthly
```

---

## 15. 使用主索引运行

也可以传入主索引：

```text
sample_index_20180101_20180531.csv
```

脚本会根据默认：

```bash
--split train
```

只选择训练行：

```bash
python -u 02_compute_normalization_stats.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --split train \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar
```

使用单独的 `_train.csv` 更清晰，因此更推荐。

---

## 16. 不连续年份合并训练集

例如最终训练划分为：

```text
训练：2015 全年 + 2018 年 1—9 月
验证：2018 年 10—12 月
测试：2022 全年
```

合并脚本会生成：

```text
sample_index_2015_2018_2022_train.csv
sample_index_2015_2018_2022_val.csv
sample_index_2015_2018_2022_test.csv
```

归一化统计只读取：

```text
sample_index_2015_2018_2022_train.csv
```

运行：

```bash
python -u 02_compute_normalization_stats.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_2015_2018_2022_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2015_plus_2018JanSep
```

脚本会：

```text
统计 2015 年内部的状态和样本
统计 2018 年 1—9 月内部的状态和样本
不会计算 2015 -> 2018 的错误 delta
不会读取验证集或测试集
```

因为 delta 的有效配对完全由训练 CSV 决定。

---

## 17. 只计算部分 groups

### 17.1 只计算状态和 delta

```bash
python -u 02_compute_normalization_stats.py \
  --index-csv /path/to/train.csv \
  --groups state,delta_state \
  --output-dir /path/to/output
```

### 17.2 只计算气象

```bash
python -u 02_compute_normalization_stats.py \
  --index-csv /path/to/train.csv \
  --groups met3d,met2d \
  --output-dir /path/to/output
```

### 17.3 只计算排放

```bash
python -u 02_compute_normalization_stats.py \
  --index-csv /path/to/train.csv \
  --groups emissions \
  --output-dir /path/to/output
```

部分 groups 主要用于：

```text
调试
检查变量
评估运行时间
定位错误
```

正式训练建议一次生成完整统计文件，避免多个输出配置不一致。

---

## 18. 输出文件

假设输入索引为：

```text
sample_index_20180101_20180531_train.csv
```

默认输出目录：

```text
/data2/jjxiong/GC/ML_hourly_daily/normalization
```

自动前缀为：

```text
normalization_stats_20180101_20180531_train
```

生成：

```text
normalization_stats_20180101_20180531_train.npz
normalization_stats_20180101_20180531_train.csv
normalization_stats_20180101_20180531_train.summary.json
```

如果指定：

```bash
--output-dir /custom/path
--output-prefix my_stats
```

则生成：

```text
/custom/path/my_stats.npz
/custom/path/my_stats.csv
/custom/path/my_stats.summary.json
```

---

## 19. NPZ 文件结构

用 Python 查看：

```bash
python - <<'PY'
import numpy as np

path = (
    "/data2/jjxiong/GC/ML_hourly_daily/"
    "normalization/2018_Jan_Mar/"
    "normalization_stats_20180101_20180531_train.npz"
)

stats = np.load(path, allow_pickle=False)

for key in stats.files:
    print(f"{key:45s}", stats[key].shape, stats[key].dtype)
PY
```

主要键包括：

```text
lev

state_names
state_mean
state_std
state_safe_std
state_p01
state_p50
state_p99

delta_state_names
delta_state_mean
delta_state_std
delta_state_safe_std

met3d_names
met3d_mean
met3d_std
met3d_safe_std

met2d_names
met2d_mean
met2d_std
met2d_safe_std

emission3d_raw_mean
emission3d_raw_std

emission3d_transform
emission3d_transform_scale
emission3d_mean
emission3d_std
emission3d_safe_std

emission2d_raw_mean
emission2d_mean
emission2d_transform_scale
```

---

## 20. 数组形状

### 20.1 三维变量

```text
state_mean.shape       = [18, 47]
delta_state_mean.shape = [18, 47]
met3d_mean.shape       = [11, 47]
emission3d_mean.shape  = [9, 47]
```

### 20.2 二维变量

为统一格式：

```text
met2d_mean.shape      = [8, 1]
emission2d_mean.shape = [14, 1]
```

### 20.3 变量顺序

不要在训练代码里假设变量顺序。

应读取：

```python
state_names = stats["state_names"].tolist()
```

然后检查它与 Dataset 中实际堆叠顺序一致。

---

## 21. CSV 文件说明

CSV 每一行代表：

```text
一个 group
一个变量
一个垂直层
```

主要字段：

| 字段 | 含义 |
|---|---|
| `group` | `state`、`delta_state`、`met3d` 等 |
| `variable` | 变量名 |
| `level_index` | 垂直层下标；二维变量为空 |
| `lev_value` | 原始 lev 坐标值 |
| `units` | 原始单位 |
| `transform` | `none` 或 `asinh` |
| `transform_scale` | asinh 使用的尺度 |
| `count` | 有效数据数量 |
| `total_count` | 包括缺测位置的总数量 |
| `missing_count` | 缺测数量 |
| `mean` | 均值 |
| `std` | 总体标准差 |
| `safe_std` | 训练时实际使用的分母 |
| `min` | 精确最小值 |
| `max` | 精确最大值 |
| `p01` | 近似 1% 分位数 |
| `p50` | 近似中位数 |
| `p99` | 近似 99% 分位数 |
| `zero_fraction` | 有效值中等于 0 的比例 |
| `negative_fraction` | 有效值中小于 0 的比例 |
| `missing_fraction` | 缺测比例 |

查看前几行：

```bash
head -10 \
/path/to/normalization_stats_20180101_20180531_train.csv
```

---

## 22. JSON 摘要

JSON 记录：

```text
使用的索引
数据目录
训练样本数
唯一状态时刻数
唯一输入时刻数
时间范围
使用的 groups
排放参考模式
排放变换
分位数采样参数
运行时间
输出文件位置
每组变量名和数组形状
```

查看：

```bash
cat \
/path/to/normalization_stats_20180101_20180531_train.summary.json
```

---

## 23. 在 Dataset 中使用

### 23.1 状态输入

```python
import numpy as np

stats = np.load("normalization_stats.npz", allow_pickle=False)

state_mean = stats["state_mean"]          # [C_state, 47]
state_std = stats["state_safe_std"]       # [C_state, 47]

# state_t: [C_state, 47, lat, lon]
state_norm = (
    state_t
    - state_mean[:, :, None, None]
) / state_std[:, :, None, None]
```

### 23.2 delta 标签

```python
delta_mean = stats["delta_state_mean"]
delta_std = stats["delta_state_safe_std"]

delta = state_t1 - state_t

delta_norm = (
    delta
    - delta_mean[:, :, None, None]
) / delta_std[:, :, None, None]
```

模型输出反归一化：

```python
delta_pred = (
    delta_pred_norm
    * delta_std[:, :, None, None]
    + delta_mean[:, :, None, None]
)

state_pred_t1 = state_t + delta_pred
```

### 23.3 三维气象

```python
met3d_mean = stats["met3d_mean"]
met3d_std = stats["met3d_safe_std"]

met3d_norm = (
    met3d
    - met3d_mean[:, :, None, None]
) / met3d_std[:, :, None, None]
```

### 23.4 二维气象

```python
met2d_mean = stats["met2d_mean"][:, 0]
met2d_std = stats["met2d_safe_std"][:, 0]

met2d_norm = (
    met2d
    - met2d_mean[:, None, None]
) / met2d_std[:, None, None]
```

### 23.5 三维排放

```python
emission_scale = stats["emission3d_transform_scale"]
emission_mean = stats["emission3d_mean"]
emission_std = stats["emission3d_safe_std"]

emission_transformed = np.arcsinh(
    emission / emission_scale[:, :, None, None]
)

emission_norm = (
    emission_transformed
    - emission_mean[:, :, None, None]
) / emission_std[:, :, None, None]
```

二维排放同理，只需要使用：

```text
[:, 0]
```

去掉长度为 1 的统计维度。

---

## 24. 运行资源与性能

这个步骤会读取大量全球四维数据。

即使只统计训练集 2018 年 1—3 月，也需要读取：

```text
18 个状态变量
11 个三维气象变量
8 个二维气象变量
状态增量
排放
```

脚本已经通过以下方式减少资源需求：

```text
按文件读取
按变量读取
每次只读取少量小时
state 与 delta 共用一次状态读取
月 HEMCO 只读取一次并加权
不保存所有网格值
```

默认：

```bash
--block-records 4
```

如果内存较充足，可尝试：

```bash
--block-records 8
```

如果内存紧张：

```bash
--block-records 1
```

更大的 block 通常减少 I/O 调用，但增加峰值内存。

---

## 25. SLURM 示例

可以创建：

```text
run_02.slurm
```

示例：

```bash
#!/bin/bash
#SBATCH --job-name=gc_norm
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out

source ~/.bashrc
conda activate python3116

python -u 02_compute_normalization_stats.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar
```

分区名、内存和时间需要根据你的集群配置修改。

脚本目前是单进程流式 I/O，`cpus-per-task` 不需要设置得很大。

---

## 26. 建议的运行顺序

```text
1. --check-only
2. --max-samples 48 小规模测试
3. 检查 smoke 输出
4. 正式运行完整 train 索引
5. 检查 CSV 和 JSON
6. 使用 NPZ 开发 Dataset
```

---

## 27. 正式结果检查

### 27.1 检查输出文件

```bash
ls -lh /path/to/normalization/output
```

### 27.2 检查 JSON 中样本数

当前训练集理论样本数：

```text
2159
```

应看到：

```text
number_of_training_pairs = 2159
```

状态时刻是 input 和 target 并集，因此应接近：

```text
2160
```

即：

```text
number_of_unique_state_times = 2160
```

输入时刻数应为：

```text
2159
```

### 27.3 检查统计是否有限

```bash
python - <<'PY'
import numpy as np

path = "/path/to/normalization_stats.npz"
stats = np.load(path, allow_pickle=False)

for key in [
    "state_mean",
    "state_safe_std",
    "delta_state_mean",
    "delta_state_safe_std",
    "met3d_mean",
    "met3d_safe_std",
]:
    values = stats[key]
    print(
        key,
        "shape=", values.shape,
        "finite=", np.isfinite(values).mean(),
        "min=", np.nanmin(values),
        "max=", np.nanmax(values),
    )
PY
```

### 27.4 检查缺测率

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/normalization_stats.csv"
df = pd.read_csv(path)

bad = df[df["missing_fraction"] > 0]
print(bad[
    ["group", "variable", "level_index", "missing_fraction"]
].head(30).to_string(index=False))
PY
```

如果大量层缺测，需要先检查数据，而不是直接训练。

### 27.5 检查标准差为零的变量

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/normalization_stats.csv"
df = pd.read_csv(path)

constant = df[(df["std"] == 0) | (~df["std"].notna())]
print(constant[
    ["group", "variable", "level_index", "mean", "std", "safe_std"]
].to_string(index=False))
PY
```

部分静态或近似静态二维场可能出现零标准差，这是可能的。训练时 `safe_std=1`，归一化后该通道为常数。

---

## 28. 常见问题

### 28.1 报错：索引中没有 split=train

可能传入的是使用 `--no-split` 生成的年度索引，其中：

```text
split = all
```

正式归一化前，应先用合并脚本把年度索引分配到：

```text
train
val
test
```

临时检查可以使用：

```bash
--split all
```

但正式模型不能用验证或测试数据计算归一化参数。

---

### 28.2 报错：索引引用的文件不存在

索引默认保存相对路径。

确认：

```bash
--data-dir
```

指向每日 NetCDF 所在目录。

例如：

```bash
--data-dir /data2/jjxiong/GC/ML_hourly_daily
```

---

### 28.3 报错：缺少变量

先运行：

```bash
--check-only
```

确认变量名。

如果不同年份的输出变量不一致，不能悄悄把缺失通道当成 0。

默认程序会停止。

仅调试时可以：

```bash
--allow-missing-variables
```

但正式训练不建议使用，因为不同文件的通道定义会不一致。

---

### 28.4 为什么运行很慢

这是 I/O 密集型任务，需要读取大量四维数据。

建议：

```text
在计算节点运行
避免多个任务同时读取同一磁盘
先做 48 样本测试
使用 monthly 排放模式
```

---

### 28.5 为什么有 emission_raw 和 emission

```text
emission_raw：原始 kg/m2/s 等单位的统计
emission    ：asinh 变换后的统计
```

训练 M3 时通常使用：

```text
emission
```

原始组主要用于质量检查。

---

### 28.6 为什么没有 AerosolMass、PM25、AOD、AEC

当前归一化脚本面向：

```text
状态回输变量
气象输入
排放输入
delta 状态标签
```

以下量目前作为诊断或评价输出：

```text
PM25
PM10
AerMassSO4
AOD
AEC
```

没有纳入第一版输入归一化。

后续如果决定让模型直接预测这些诊断量，可以单独增加一个：

```text
diagnostics
```

统计组。

---

### 28.7 可以不用 delta_state 吗

可以：

```bash
--groups state,met3d,met2d,emissions
```

但当前推荐模型预测：

```text
ΔX = X(t+1)-X(t)
```

因此建议保留 `delta_state`。

---

### 28.8 中断后能否续跑

当前脚本没有断点续算。

如果中断，需要重新运行。

因此务必先完成：

```text
check-only
smoke test
```

再提交完整任务。

---

## 29. 参数汇总

查看：

```bash
python 02_compute_normalization_stats.py --help
```

主要参数：

| 参数 | 作用 |
|---|---|
| `--index-csv` | 01 脚本生成的索引，必填 |
| `--data-dir` | 每日 NetCDF 根目录 |
| `--split` | 默认只选择 `train` |
| `--groups` | 选择要计算的变量组 |
| `--output-dir` | 输出目录 |
| `--output-prefix` | 输出前缀 |
| `--block-records` | 每次读取的时间记录数 |
| `--quantile-reservoir` | 每变量/层分位数蓄水池容量 |
| `--quantile-samples-per-update` | 每次每层抽取的空间点数 |
| `--quantile-stride` | 每隔多少记录更新分位数 |
| `--random-seed` | 随机种子 |
| `--std-floor` | safe_std 防除零阈值 |
| `--emission-transform` | `asinh` 或 `none` |
| `--emission-reference-mode` | `monthly` 或 `indexed` |
| `--min-emission-scale` | asinh scale 最小值 |
| `--max-samples` | 小规模试运行样本数 |
| `--check-only` | 只检查，不计算 |
| `--allow-missing-variables` | 允许跳过缺失变量 |
| `--overwrite` | 覆盖已有输出 |
| `--verbose` | 详细日志 |

---

## 30. 本阶段完成标准

进入 `03_check_hourly_pairs.py` 或 `05_geoschem_dataset.py` 前，应确认：

```text
正式统计只使用 train 索引
训练样本数正确
唯一状态时刻数正确
所有变量均存在
state/delta/met/emission 数组形状正确
mean/std 大部分为有限值
没有异常的大面积缺测
safe_std 没有 0
排放 transform 为预期的 asinh
CSV、NPZ、JSON 三个文件均成功生成
```

之后可以继续：

```text
03_check_hourly_pairs.py
```

用于随机抽取若干 `t -> t+1` 样本，检查：

```text
时间配对
变量形状
单位
数值范围
delta 分布
跨日读取
归一化和反归一化是否可逆
```

再之后才进入 PyTorch `Dataset/DataLoader` 和持续性基线。

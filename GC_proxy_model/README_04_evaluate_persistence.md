# 04_evaluate_persistence.py 使用说明

## 1. 当前是否可以进入 04

可以。

你已经完成并通过：

```text
训练集：PASS
验证集：PASS
测试集：PASS
```

三部分检查均为：

```text
ERROR   = 0
WARNING = 0
```

这说明目前抽查范围内：

```text
时间配对正确
跨日读取正确
跨月读取正确
CSV 与 NetCDF 时间一致
input/target/HEMCO 网格一致
变量和维度正确
归一化与反归一化可逆
没有缺测或明显异常负值
```

因此可以进入：

```text
04_evaluate_persistence.py
```

---

# 2. 什么是持续性基线

持续性基线假设下一小时状态与当前小时完全相同：

```text
X_pred(t+1) = X(t)
```

等价于预测状态增量：

```text
delta_X_pred = 0
```

真实状态增量是：

```text
delta_X_true = X(t+1) - X(t)
```

因此持续性基线误差为：

```text
error = prediction - target
      = X(t) - X(t+1)
      = -delta_X_true
```

这是逐小时大气化学代理模型必须首先建立的基线。

因为一小时内很多大气状态变化较慢，持续性通常是一个很强的基线。后续神经网络如果不能稳定优于它，就没有证明模型真正学到了动力学和化学变化。

---

# 3. 为什么先做持续性基线再训练神经网络

持续性基线可以回答：

```text
当前一小时预测任务本身有多难
哪些物种最容易预测
哪些物种变化最快
哪些高度层误差最大
哪些月份或小时最难
跨日样本是否更难
模型至少要达到什么水平
```

后续所有模型，例如：

```text
M1：仅状态
M2：状态 + 气象
M3：状态 + 气象 + 排放
```

都应使用相同的：

```text
split
变量
面积权重
指标
归一化统计
```

与持续性基线比较。

---

# 4. 脚本输入

脚本需要：

```text
01 生成的某个 split 样本索引
02 生成的训练集 normalization NPZ
每日 GEOSChem.MLHourly NetCDF
```

例如验证集：

```text
sample_index_20180101_20180531_val.csv
```

测试集：

```text
sample_index_20180101_20180531_test.csv
```

归一化文件始终使用训练集生成的：

```text
normalization_stats_20180101_20180531_train.npz
```

不能为验证集或测试集重新计算归一化参数。

---

# 5. 评价对象

脚本默认读取归一化 NPZ 中全部：

```text
state_names
```

当前为 18 个 SpeciesConc 状态变量：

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

每个变量均在原生 47 个 GEOS-Chem 层评价。

---

# 6. 评价指标

## 6.1 Bias

```text
Bias = weighted mean(prediction - target)
```

对于持续性：

```text
Bias = weighted mean(X(t) - X(t+1))
```

解释：

```text
Bias > 0：持续性总体高估下一小时
Bias < 0：持续性总体低估下一小时
```

---

## 6.2 MAE

```text
MAE = weighted mean(abs(prediction - target))
```

反映平均绝对误差。

---

## 6.3 RMSE

```text
RMSE = sqrt(weighted mean((prediction-target)^2))
```

RMSE 对局地大误差更敏感。

---

## 6.4 标准化误差

不同物种量级和单位可能差别很大，不能直接把原始 RMSE 混在一起求总体平均。

因此脚本使用训练集的：

```text
delta_state_safe_std[variable, level]
```

计算：

```text
normalized_error =
    (prediction-target) / delta_state_safe_std
```

再得到：

```text
normalized_bias
normalized_mae
normalized_rmse
```

这些是无量纲指标，可以在不同物种和垂直层之间比较。

注意：

```text
delta_state_mean 不影响预测误差的标准化
```

因为真实增量和预测增量同时减去同一个训练均值后，误差中均值会抵消。

持续性物理预测为：

```text
delta_pred = 0
```

标准化后的预测与目标之差仍等于：

```text
-delta_true / safe_std
```

---

## 6.5 相关系数

计算：

```text
X(t) 与 X(t+1)
```

之间的面积加权 Pearson 相关系数。

持续性在一小时尺度上可能具有很高相关系数，但高相关不代表误差很小。

例如空间结构几乎不变，但局地浓度发生明显增加或减少时：

```text
correlation 可能很高
RMSE 仍可能较大
```

因此不能只看相关系数。

---

## 6.6 R²

```text
R² = 1 - SSE / SST
```

其中：

```text
SSE：持续性预测平方误差
SST：目标相对其加权均值的平方偏差
```

R² 可以为负。

负值表示：

```text
持续性预测在该变量或高度层上，
比直接使用目标场的加权均值还差。
```

---

# 7. 空间面积权重

默认：

```bash
--weighting coslat
```

即使用：

```text
cos(latitude)
```

作为经纬网格面积权重。

这是因为规则经纬网格中，高纬度网格实际面积比低纬度小。

如果不加权，高纬度会被过度代表。

也可以使用：

```bash
--weighting uniform
```

但全球评价推荐保留：

```text
coslat
```

---

# 8. 垂直方向如何汇总

脚本首先为每个变量、每个原生层分别计算指标。

然后生成每变量跨层汇总。

当前跨层汇总方式是：

```text
按每层有效面积权重合并
```

因为各层水平网格数相同，这近似让每个有效垂直层获得相同权重。

这不是：

```text
空气质量加权
层厚加权
气柱质量积分
```

因此：

```text
by_variable.csv
```

适合做机器学习通道整体比较，但不能解释为物理气柱总量误差。

---

# 9. 跨物种总体指标

原始单位不同的物种不能直接做有物理意义的总体 RMSE。

所以摘要中的总体指标只报告：

```text
headline_normalized_metrics
```

也就是使用每变量、每层训练增量标准差标准化后的总体误差。

---

# 10. 推荐运行顺序

推荐先评价验证集，再评价测试集。

```text
验证集：用于开发和模型选择
测试集：用于最终独立报告
```

不要根据测试集结果反复调整模型，否则测试集会逐渐变成验证集。

当前可以先完成两个基线文件，但后续模型开发时主要与验证集持续性结果比较。

---

# 11. 小规模试运行

正式评价前可以先用前 24 个样本测试：

```bash
python -u 04_evaluate_persistence.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_val.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split val \
  --max-samples 24 \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/persistence_smoke
```

该结果仅用于检查代码，不能作为正式基线。

---

# 12. 正式评价验证集

验证集为 2018 年 4 月，共：

```text
719 个样本
```

运行：

```bash
python -u 04_evaluate_persistence.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_val.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split val \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/persistence/val
```

---

# 13. 正式评价测试集

测试集为 2018 年 5 月，共：

```text
743 个样本
```

运行：

```bash
python -u 04_evaluate_persistence.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_test.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split test \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/persistence/test
```

---

# 14. 可选：评价训练集

训练集基线主要用于检查训练分布，不用于最终泛化评价。

```bash
python -u 04_evaluate_persistence.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split train \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/persistence/train
```

---

# 15. 输出文件

脚本默认生成五类输出。

## 15.1 by_level.csv

```text
*.by_level.csv
```

每行表示：

```text
一个 split
一个状态变量
一个垂直层
```

字段包括：

```text
variable
units
level_index
lev_value
total_count
valid_count
missing_fraction
bias
mae
rmse
normalized_bias
normalized_mae
normalized_rmse
mean_prediction
mean_target
std_prediction
std_target
correlation
r2
delta_safe_std
```

这是最详细的总体评价文件。

---

## 15.2 by_variable.csv

```text
*.by_variable.csv
```

每行表示一个状态变量跨 47 层的汇总：

```text
bias
mae
rmse
normalized_bias
normalized_mae
normalized_rmse
correlation_weighted_mean
r2_weighted_mean
```

适合快速比较哪些物种最难预测。

---

## 15.3 by_group.csv

```text
*.by_group.csv
```

按以下类别分组：

```text
hour
month
cross_day
cross_month
```

其中：

```text
group_type = hour
group_value = 00, 01, ..., 23
```

可查看不同输入小时的误差。

```text
group_type = month
group_value = 201804
```

可用于未来多月或多年评价。

```text
group_type = cross_day
group_value = 0 或 1
```

可比较普通样本和跨日样本。

---

## 15.4 by_sample_variable.csv

```text
*.by_sample_variable.csv
```

每行表示：

```text
一个样本
一个状态变量
```

包含该变量跨层和空间汇总的：

```text
bias
mae
rmse
normalized_bias
normalized_mae
normalized_rmse
```

可用于寻找误差最大的具体时刻。

如果不需要该文件：

```bash
--no-sample-metrics
```

---

## 15.5 summary.json

包含：

```text
基线定义
样本数
变量数
网格形状
面积权重
时间范围
归一化来源
总体 normalized RMSE/MAE/Bias
输出文件路径
运行时间
```

---

# 16. 正常结束输出

示例：

```text
========== 持续性基线评价完成 ==========
split               : val
样本数              : 719
状态变量数          : 18
面积权重            : coslat
总体 normalized RMSE : ...
总体 normalized MAE  : ...
逐层指标            : ...
逐变量指标          : ...
分组指标            : ...
逐样本-变量指标     : ...
摘要                : ...
运行时间            : ...
========================================
```

该步骤不是 PASS/FAIL 检查。

它输出的是基线性能，数值本身没有统一通过阈值。

---

# 17. 如何理解 normalized RMSE

例如：

```text
normalized_rmse = 1.0
```

表示持续性误差的加权均方根，大约等于该变量、该层在训练集中的一小时增量标准差。

```text
normalized_rmse < 1
```

表示该 split 的持续性误差小于训练增量的典型变化尺度。

```text
normalized_rmse > 1
```

表示该 split 的变化比训练统计中的典型一小时变化更强，或者存在分布偏移和极端事件。

这不是传统意义上的技能评分，只是标准化误差。

---

# 18. 查看最难预测的变量

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/persistence.by_variable.csv"
df = pd.read_csv(path)

cols = [
    "variable",
    "normalized_rmse",
    "normalized_mae",
    "correlation_weighted_mean",
    "r2_weighted_mean",
]

print(
    df.sort_values(
        "normalized_rmse", ascending=False
    )[cols].to_string(index=False)
)
PY
```

---

# 19. 查看最难预测的垂直层

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/persistence.by_level.csv"
df = pd.read_csv(path)

cols = [
    "variable",
    "level_index",
    "lev_value",
    "normalized_rmse",
    "correlation",
    "r2",
]

print(
    df.sort_values(
        "normalized_rmse", ascending=False
    )[cols].head(50).to_string(index=False)
)
PY
```

---

# 20. 查看误差最大的时间样本

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/persistence.by_sample_variable.csv"
df = pd.read_csv(path)

cols = [
    "sample_id",
    "input_time_utc",
    "target_time_utc",
    "variable",
    "normalized_rmse",
]

print(
    df.sort_values(
        "normalized_rmse", ascending=False
    )[cols].head(50).to_string(index=False)
)
PY
```

---

# 21. 按小时查看基线误差

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/persistence.by_group.csv"
df = pd.read_csv(path)

hourly = df[df["group_type"] == "hour"].copy()

print(
    hourly.sort_values(
        ["variable", "group_value"]
    )[
        [
            "group_value",
            "variable",
            "normalized_rmse",
            "normalized_mae",
        ]
    ].to_string(index=False)
)
PY
```

---

# 22. 只评价部分变量

例如只评价硫酸盐、硝酸盐和铵盐：

```bash
python -u 04_evaluate_persistence.py \
  --index-csv /path/to/val.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /path/to/train_normalization.npz \
  --split val \
  --variables SpeciesConc_SO4,SpeciesConc_NIT,SpeciesConc_NH4
```

变量名必须存在于：

```text
state_names
```

---

# 23. sample-stride

用于调试：

```bash
--sample-stride 24
```

表示每 24 个索引样本取一个。

正式评价必须：

```bash
--sample-stride 1
```

默认就是 1。

---

# 24. block-records

默认：

```bash
--block-records 4
```

表示同一日文件中每次读取最多 4 个时间记录。

内存较充足可尝试：

```bash
--block-records 8
```

内存紧张：

```bash
--block-records 1
```

脚本按变量流式读取，峰值内存远低于一次加载全部状态变量。

---

# 25. 为什么脚本按变量流式读取

如果一次读取：

```text
18 个变量
× 47 层
× 91 纬度
× 144 经度
× 多个小时
```

内存需求会很大。

当前实现为：

```text
一次处理一个状态变量
按日文件读取少量时间记录
保持上一个时刻
遇到合法索引配对时计算 X(t) -> X(t+1)
```

这样：

```text
跨日配对正常
不连续年份不会错误连接
内存需求较低
每个状态记录尽量只读取一次
```

---

# 26. 不连续年份

如果训练或测试索引包含：

```text
2015
2018
2022
```

脚本只评价 CSV 中已经存在的合法样本对。

即使状态时间排序后出现：

```text
2015 年末
2018 年初
```

因为 pair map 中不存在该组合，所以不会计算：

```text
2015-12-31 -> 2018-01-01
```

错误样本。

---

# 27. 验证集与测试集的使用原则

建议：

```text
持续性验证集结果
用于模型架构、损失函数、学习率和输入组合选择

持续性测试集结果
用于最终独立评价和论文报告
```

神经网络训练过程中不要根据测试集表现反复调参。

---

# 28. 后续神经网络如何比较

假设持续性验证集得到：

```text
normalized RMSE = P
```

模型验证集得到：

```text
normalized RMSE = M
```

可定义相对改善：

```text
improvement = (P - M) / P
```

例如：

```text
持续性：1.00
模型：  0.80
```

则：

```text
相对 RMSE 改善 = 20%
```

但正式比较应逐变量、逐层同时报告，而不仅看一个总体数字。

---

# 29. SLURM 示例

```bash
#!/bin/bash
#SBATCH --job-name=gc_persist
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out

source ~/.bashrc
conda activate python3116

python -u 04_evaluate_persistence.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_val.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split val \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/persistence/val
```

分区、内存和时间需要根据集群配置调整。

---

# 30. 常见问题

## 30.1 为什么没有使用排放和气象

持续性基线只定义为：

```text
X_pred(t+1) = X(t)
```

它不需要气象或排放。

气象和排放将在 M2、M3 神经网络中体现价值。

---

## 30.2 为什么没有保存预测 NetCDF

持续性预测就是已有的输入状态：

```text
prediction = X(t)
```

重复保存会占用大量磁盘，没有必要。

脚本只保存评价统计。

未来需要绘制某个具体案例时，可以根据样本索引现场读取输入作为预测。

---

## 30.3 为什么原始 RMSE 不能跨物种直接平均

不同变量可能：

```text
单位相同但数量级差异很大
垂直分布差异很大
典型变化尺度不同
```

直接平均会让数值较大的变量主导。

所以跨物种总体使用：

```text
normalized_rmse
```

---

## 30.4 为什么相关系数很高但 RMSE 也可能很大

相关系数主要衡量空间变化模式是否一致。

持续性会保留当前场的空间结构，因此一小时相关通常很高。

但如果下一小时发生系统增加、降低或局地强变化，RMSE 仍会较大。

---

## 30.5 R² 为什么可能为负

R² 不是相关系数平方。

当持续性误差平方和大于目标围绕均值的平方和时：

```text
R² < 0
```

这是允许的，不是代码错误。

---

## 30.6 为什么 val 和 test 必须使用 train NPZ

为了避免数据泄漏。

验证集和测试集不能参与：

```text
delta_safe_std
mean
std
```

的计算。

---

## 30.7 运行很慢怎么办

可先测试：

```bash
--max-samples 24
```

或者：

```bash
--variables SpeciesConc_SO4
```

确认代码后再完整运行。

也可不保存逐样本指标：

```bash
--no-sample-metrics
```

但这主要减少输出文件，不会显著减少 NetCDF 读取量。

---

# 31. 参数汇总

查看：

```bash
python 04_evaluate_persistence.py --help
```

| 参数 | 作用 |
|---|---|
| `--index-csv` | 某个 split 的样本索引 |
| `--data-dir` | 每日 NetCDF 根目录 |
| `--normalization-npz` | 训练集生成的归一化 NPZ |
| `--split` | train、val、test 或 all |
| `--weighting` | coslat 或 uniform |
| `--variables` | 只评价指定状态变量 |
| `--max-samples` | 只评价前 N 个样本 |
| `--sample-stride` | 每隔多少个样本取一个 |
| `--block-records` | 每次读取的时间记录数 |
| `--output-dir` | 输出目录 |
| `--output-prefix` | 输出文件前缀 |
| `--no-sample-metrics` | 不保存逐样本-变量指标 |
| `--overwrite` | 覆盖已有输出 |
| `--verbose` | 输出详细日志 |

---

# 32. 本阶段完成标准

至少完成：

```text
验证集完整持续性评价
测试集完整持续性评价
```

检查：

```text
样本数分别为 719 和 743
全部 18 个状态变量均完成
47 层指标均生成
missing_fraction 接近或等于 0
所有主要指标为有限值
输出文件完整
```

然后记录：

```text
验证集总体 normalized RMSE
测试集总体 normalized RMSE
每变量 normalized RMSE
最难的变量和垂直层
跨日与普通样本差异
不同小时的误差差异
```

完成持续性基线后，下一步建议编写：

```text
05_geoschem_dataset.py
```

把样本索引、NetCDF 读取、归一化和 delta 标签正式封装为 PyTorch Dataset。

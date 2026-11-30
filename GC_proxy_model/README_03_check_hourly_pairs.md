# 03_check_hourly_pairs.py 使用说明

## 1. 当前 02 步骤结果是否正常

你当前得到：

```text
训练样本对   : 2159
唯一状态时刻 : 2160
唯一输入时刻 : 2159
```

这与 2018 年 1—3 月训练时段完全对应：

```text
90 天 × 24 小时 = 2160 个状态时刻
2160 - 1 = 2159 个逐小时样本对
```

因此从数量上看，`02_compute_normalization_stats.py` 已经正常完成。

输出组也符合预期：

```text
state
delta_state
met3d
met2d
emission3d_raw
emission2d_raw
emission3d
emission2d
```

其中：

```text
emission*_raw  ：原始排放统计，用于质量检查
emission*      ：经过 asinh 变换后的排放统计，用于模型输入
```

不过，数量正确并不能完全证明：

```text
CSV 时间与 NetCDF 时间一致
跨日文件读取正确
变量顺序与 NPZ 一致
归一化和反归一化可逆
所有变量没有异常缺测
```

所以接下来进行：

```text
03_check_hourly_pairs.py
```

是正确的。

---

# 2. 03 脚本的用途

`03_check_hourly_pairs.py` 是一个端到端抽样检查脚本。

它不会训练模型，也不会生成新的大型 NetCDF。

它会把以下三部分连接起来：

```text
01 生成的样本索引 CSV
+
每日 GEOS-Chem MLHourly NetCDF
+
02 生成的 normalization NPZ
```

然后随机和定向抽取若干样本，检查整个数据链条是否正确。

---

# 3. 主要检查内容

## 3.1 检查索引中的时间间隔

脚本要求：

```text
target_time - input_time = 1 hour
```

例如：

```text
2018-01-01 00:30 -> 2018-01-01 01:30
```

或者跨日：

```text
2018-01-01 23:30 -> 2018-01-02 00:30
```

都属于严格的一小时样本。

---

## 3.2 检查 CSV 与 NetCDF 的真实时间

脚本不仅相信 CSV，还会读取 NetCDF 的：

```text
time
time:units
time:calendar
```

并检查：

```text
CSV input_time  == input NetCDF 的真实 time
CSV target_time == target NetCDF 的真实 time
```

这一步可以发现：

```text
文件和时间下标错位
跨日目标文件错了
时间坐标被错误平移
CSV 与数据文件不一致
```

---

## 3.3 检查半点时间戳

你的数据时间是：

```text
00:30
01:30
02:30
...
```

因为这些变量大多是逐小时平均量，时间戳表示平均窗口中心。

例如：

```text
00:30 约代表 00:00—01:00 平均
01:30 约代表 01:00—02:00 平均
```

所以：

```text
00:30 -> 01:30
```

仍然是正确的一小时预测样本。

03 脚本会保留真实半点时间，不会把它强制改成整点。

---

## 3.4 检查跨日和跨月样本

默认会自动加入：

```text
一个跨日样本
一个跨月样本（若当前 split 中存在）
```

例如：

```text
2018-01-01 23:30 -> 2018-01-02 00:30
```

和：

```text
2018-01-31 23:30 -> 2018-02-01 00:30
```

它会确认：

```text
input_time_index  = 23
target_time_index = 0
```

并确认两个文件的状态网格完全一致。

---

## 3.5 检查网格

脚本会比较：

```text
input 与 target
input 与 HEMCO
```

的：

```text
lev
lat
lon
```

包括：

```text
坐标数组形状
坐标实际数值
```

如果不同文件中的网格不一致，会记录为 `ERROR`。

---

## 3.6 检查变量及维度

脚本直接从归一化 NPZ 读取变量名和顺序。

它不会在 03 脚本里另外硬编码一套变量顺序。

检查维度：

```text
state       : (time, lev, lat, lon)
delta_state : 由 state 计算
met3d       : (time, lev, lat, lon)
met2d       : (time, lat, lon)
emission3d  : (time, lev, lat, lon)
emission2d  : (time, lat, lon)
```

这可以确保后续 Dataset 堆叠通道时，顺序与归一化参数完全一致。

---

## 3.7 检查状态增量

脚本从输入和目标状态计算：

```text
delta_state = X(t+1) - X(t)
```

然后使用 02 步骤生成的：

```text
delta_state_mean
delta_state_safe_std
```

进行归一化和反归一化测试。

---

## 3.8 检查归一化与反归一化

对状态、气象和增量，检查：

```text
z = (x - mean) / safe_std
x_recovered = z × safe_std + mean
```

对排放，默认检查：

```text
x1 = asinh(x / scale)
z  = (x1 - mean) / safe_std

x1_recovered = z × safe_std + mean
x_recovered  = sinh(x1_recovered) × scale
```

最后检查：

```text
x_recovered ≈ x
```

默认容差：

```text
绝对容差：1e-12
相对容差：1e-6
```

如果超过容差，会记录：

```text
ROUNDTRIP_FAILED
```

并作为 `ERROR`。

---

## 3.9 检查缺测、零值和负值

每个抽样样本、每个变量都会统计：

```text
有效值数量
缺测值数量
缺测率
最小值
最大值
均值
标准差
零值率
负值率
归一化后的最小值/最大值/均值/标准差
反变换最大误差
```

对于理论上应非负的变量，例如：

```text
SpeciesConc 状态
排放
Met_SPHU
Met_QL
Met_QI
Met_CLDF
Met_BXHEIGHT
Met_PBLH
Met_PRECTOT
```

如果出现明显负值，会记录 `WARNING`。

`delta_state` 可以为负，因此不进行非负检查。

---

# 4. 默认抽取哪些样本

默认选择：

```text
当前 split 第一个样本
当前 split 最后一个样本
一个跨日样本
一个跨月样本
4 个随机样本
```

重复样本会自动去重。

因此通常检查约：

```text
7—8 个样本
```

每个样本会读取：

```text
输入状态
目标状态
输入气象
输入排放
```

所以虽然只是抽样检查，全球 47 层数据仍需要一定时间和内存，但远小于完整训练。

---

# 5. 文件下载

脚本：

```text
03_check_hourly_pairs.py
```

README：

```text
README_03_check_hourly_pairs.md
```

---

# 6. 当前训练集的推荐运行命令

你的训练索引：

```text
/data2/jjxiong/GC/ML_hourly_daily/
sample_index_20180101_20180531_train.csv
```

归一化文件：

```text
/data2/jjxiong/GC/ML_hourly_daily/
normalization/2018_Jan_Mar/
normalization_stats_20180101_20180531_train.npz
```

运行：

```bash
python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split train
```

默认报告输出到：

```text
/data2/jjxiong/GC/ML_hourly_daily/
normalization/2018_Jan_Mar/pair_checks/
```

---

# 7. 指定输出目录

```bash
python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split train \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/checks/2018_Jan_Mar_train
```

---

# 8. 覆盖已有报告

如果重新运行：

```bash
--overwrite
```

完整命令：

```bash
python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split train \
  --overwrite
```

---

# 9. 增加随机样本数

默认：

```text
--num-random 4
```

例如增加到 10：

```bash
python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split train \
  --num-random 10
```

不建议第一次就抽太多，因为每个样本都要读取多个全球四维变量。

---

# 10. 指定 sample_id

可以额外检查某个具体样本：

```bash
--sample-id train_00000000
```

可重复使用：

```bash
python -u 03_check_hourly_pairs.py \
  --index-csv /path/to/train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /path/to/normalization.npz \
  --sample-id train_00000000 \
  --sample-id train_00001000
```

---

# 11. 只检查部分变量组

## 11.1 只检查状态和增量

```bash
python -u 03_check_hourly_pairs.py \
  --index-csv /path/to/train.csv \
  --normalization-npz /path/to/normalization.npz \
  --groups state,delta_state
```

## 11.2 只检查气象

```bash
--groups met3d,met2d
```

## 11.3 只检查排放

```bash
--groups emission3d,emission2d
```

正式完整检查建议使用默认全部组。

---

# 12. 检查验证集和测试集

归一化参数必须始终使用训练集生成的 NPZ。

但 03 步骤应该进一步使用同一个训练归一化文件检查验证集和测试集。

## 12.1 验证集

```bash
python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_val.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split val \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/checks/2018_Apr_val
```

## 12.2 测试集

```bash
python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_test.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split test \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/checks/2018_May_test
```

注意：

```text
验证集和测试集归一化后的均值不一定等于 0
标准差也不一定等于 1
```

这是正常的，因为它们没有参与训练统计量计算。

03 步骤主要检查：

```text
数值有限
变换可逆
变量范围合理
没有结构错误
```

---

# 13. 输出文件

默认生成四个文件。

## 13.1 samples.csv

例如：

```text
hourly_pair_check_20180101_20180531_train_train.samples.csv
```

每一行是一个抽查样本，包含：

```text
sample_id
选择原因
CSV input/target 时间
NetCDF input/target 时间
input/target 文件
时间下标
HEMCO 文件和下标
是否跨日
是否跨月
PASS/WARN/FAIL
```

---

## 13.2 variables.csv

每一行代表：

```text
一个样本
一个角色
一个变量
```

角色可能是：

```text
input
target
target_minus_input
input_forcing
```

包含：

```text
raw_min
raw_max
raw_mean
raw_std
missing_fraction
zero_fraction
negative_fraction
normalized_min
normalized_max
normalized_mean
normalized_std
roundtrip_max_abs_error
roundtrip_max_rel_error
roundtrip_violation_fraction
```

该文件是最详细的数值检查报告。

---

## 13.3 issues.csv

只记录问题：

```text
ERROR
WARNING
```

主要问题代码包括：

| 代码 | 含义 |
|---|---|
| `TIME_MISMATCH` | CSV 与 NetCDF 时间不一致 |
| `NETCDF_LEAD_NOT_ONE_HOUR` | NetCDF 实际时间差不是 1 小时 |
| `COORD_SHAPE_MISMATCH` | 网格坐标形状不一致 |
| `COORD_VALUE_MISMATCH` | 网格坐标值不一致 |
| `ROUNDTRIP_FAILED` | 归一化反变换不能恢复原值 |
| `MISSING_VALUES` | 缺测率超过阈值 |
| `UNEXPECTED_NEGATIVE` | 理论非负变量出现明显负值 |
| `SAMPLE_EXCEPTION` | 样本读取或计算异常 |

如果没有问题，该文件仍会生成，但只有表头。

---

## 13.4 summary.json

记录：

```text
总体状态
索引样本数
本次抽查样本数
抽到哪些 sample_id
每个样本的选择原因
检查了哪些 groups
ERROR/WARNING 数量
使用的容差
输入文件和输出文件位置
运行时间
```

---

# 14. PASS、WARN 和 FAIL

## PASS

```text
ERROR = 0
WARNING = 0
总体状态 = PASS
```

表示抽查未发现问题。

---

## WARN

```text
ERROR = 0
WARNING > 0
总体状态 = WARN
```

可能原因：

```text
理论非负变量有很小负值
部分变量存在缺测
```

需要查看 `issues.csv` 判断是否可接受。

默认情况下，有 WARNING 时程序退出码仍为 0。

如果希望 WARNING 也导致非零退出：

```bash
--strict
```

---

## FAIL

```text
ERROR > 0
总体状态 = FAIL
```

可能原因：

```text
时间错配
网格不一致
变量缺失
维度错误
反归一化失败
读取异常
```

此时不应继续开发 Dataset，应先修复数据或代码。

---

# 15. 正常结束输出

预计类似：

```text
========== 逐小时样本检查完成 ==========
索引样本数          : 2159
本次抽查样本数      : 8
样本状态            : {'PASS': 8}
ERROR               : 0
WARNING             : 0
总体状态            : PASS
样本报告            : ...
变量报告            : ...
问题报告            : ...
摘要                : ...
运行时间            : ...
========================================
```

抽查数可能不是严格 8，因为：

```text
首尾样本
跨日样本
跨月样本
随机样本
```

之间可能发生重复，脚本会自动去重。

---

# 16. 运行后的快速检查

## 16.1 查看样本状态

```bash
column -s, -t \
/path/to/hourly_pair_check_*.samples.csv | head -20
```

或者：

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/report.samples.csv"
df = pd.read_csv(path)

print(df[
    [
        "sample_id",
        "selection_reason",
        "input_time_csv",
        "target_time_csv",
        "input_time_netcdf",
        "target_time_netcdf",
        "status",
    ]
].to_string(index=False))
PY
```

---

## 16.2 查看所有问题

```bash
cat /path/to/report.issues.csv
```

或者：

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/report.issues.csv"
df = pd.read_csv(path)

print(df.to_string(index=False))
PY
```

---

## 16.3 查看最大反变换误差

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/report.variables.csv"
df = pd.read_csv(path)

cols = [
    "sample_id",
    "group",
    "variable",
    "roundtrip_max_abs_error",
    "roundtrip_max_rel_error",
    "roundtrip_violation_fraction",
]

print(
    df.sort_values(
        "roundtrip_max_abs_error",
        ascending=False,
    )[cols].head(30).to_string(index=False)
)
PY
```

---

## 16.4 查看缺测变量

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/report.variables.csv"
df = pd.read_csv(path)

bad = df[df["missing_fraction"] > 0]

print(
    bad[
        [
            "sample_id",
            "group",
            "variable",
            "missing_fraction",
        ]
    ].to_string(index=False)
)
PY
```

---

## 16.5 查看理论非负变量的最小值

```bash
python - <<'PY'
import pandas as pd

path = "/path/to/report.variables.csv"
df = pd.read_csv(path)

print(
    df[
        [
            "sample_id",
            "group",
            "variable",
            "raw_min",
            "negative_fraction",
        ]
    ]
    .sort_values("raw_min")
    .head(50)
    .to_string(index=False)
)
PY
```

---

# 17. 缺测率阈值

默认：

```bash
--max-missing-warning 0
```

也就是任何缺测都会产生 WARNING。

如果确认某些变量允许极少量缺测，例如允许万分之一：

```bash
--max-missing-warning 0.0001
```

正式第一轮检查建议保留默认 0。

---

# 18. 负值容许下限

默认：

```bash
--negative-tolerance -1e-30
```

只有低于该值的理论非负变量才会报警。

这样可以容忍极小的浮点舍入误差，但会发现明显负值。

如需更宽松：

```bash
--negative-tolerance -1e-20
```

不建议在没有检查原因前设置得过宽。

---

# 19. 归一化往返容差

默认：

```text
atol = 1e-12
rtol = 1e-6
```

判断条件类似：

```text
abs(recovered - raw)
<=
atol + rtol × abs(raw)
```

对非常小的 SpeciesConc 和排放值，绝对容差与相对容差会共同发挥作用。

若出现少量 `ROUNDTRIP_FAILED`，先查看：

```text
变量名
原始量级
最大绝对误差
最大相对误差
```

不要立即放宽容差。

---

# 20. 不连续年份训练集

如果后续训练索引为：

```text
2015 全年 + 2018 年 1—9 月
```

合并后得到：

```text
sample_index_2015_2018_2022_train.csv
```

02 归一化也使用该训练索引生成新的 NPZ。

03 使用：

```bash
python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_2015_2018_2022_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /path/to/normalization_stats_2015_plus_2018.npz \
  --split train \
  --num-random 10
```

脚本只会检查索引中已有的合法样本，不会创建：

```text
2015 年末 -> 2018 年初
```

这样的错误配对。

---

# 21. SLURM 示例

创建：

```text
run_03.slurm
```

示例：

```bash
#!/bin/bash
#SBATCH --job-name=gc_paircheck
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out

source ~/.bashrc
conda activate python3116

python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split train \
  --output-dir /data2/jjxiong/GC/ML_hourly_daily/checks/2018_Jan_Mar_train
```

分区、内存和运行时间需按集群配置调整。

---

# 22. 常见问题

## 22.1 为什么验证集使用训练 NPZ

因为模型部署时不能重新用验证集或测试集计算归一化参数。

所以必须：

```text
训练、验证、测试全部使用训练集统计量
```

---

## 22.2 为什么单个样本归一化后均值不等于 0

训练统计量是基于整个训练时段、所有空间网格计算的。

单独某一个小时不需要满足：

```text
normalized mean = 0
normalized std  = 1
```

只要：

```text
数值有限
范围不过度异常
反变换可恢复
```

即可。

---

## 22.3 为什么有很多排放零值

排放具有明显稀疏性，大量网格没有某类排放，因此零值率可能很高。

这也是 02 步骤使用：

```text
asinh(E / scale)
```

的原因之一。

---

## 22.4 为什么 target 状态也用 state 统计检查

模型输入使用 `X(t)`，监督标签和滚动评价会涉及 `X(t+1)`。

因此抽查时同时检查：

```text
input state
target state
```

但归一化参数仍只来自训练时段状态并集。

---

## 22.5 出现 WARNING 是否能继续

需要查看原因。

例如：

```text
非常小的浮点负值
极少量已知缺测
```

可能可以接受。

但如果是：

```text
大面积缺测
浓度明显为负
排放值异常
```

则应先处理。

---

## 22.6 出现 ERROR 是否能继续

不建议。

ERROR 通常代表结构性问题：

```text
时间错配
变量缺失
维度错误
网格不同
归一化无法反变换
```

应先修复后重新运行 03。

---

# 23. 参数汇总

查看：

```bash
python 03_check_hourly_pairs.py --help
```

主要参数：

| 参数 | 作用 |
|---|---|
| `--index-csv` | 样本索引，必填 |
| `--data-dir` | NetCDF 根目录 |
| `--normalization-npz` | 02 生成的 NPZ，必填 |
| `--split` | train、val、test 或 all |
| `--groups` | 选择检查的变量组 |
| `--num-random` | 随机样本数 |
| `--sample-id` | 指定额外样本 |
| `--no-first-last` | 不自动检查首尾样本 |
| `--no-cross-day` | 不自动检查跨日样本 |
| `--no-cross-month` | 不自动检查跨月样本 |
| `--seed` | 随机种子 |
| `--output-dir` | 报告目录 |
| `--output-prefix` | 报告文件前缀 |
| `--max-missing-warning` | 缺测报警阈值 |
| `--roundtrip-atol` | 反变换绝对容差 |
| `--roundtrip-rtol` | 反变换相对容差 |
| `--negative-tolerance` | 理论非负变量负值下限 |
| `--strict` | WARNING 也使用非零退出码 |
| `--overwrite` | 覆盖已有报告 |
| `--verbose` | 详细日志 |

---

# 24. 本阶段完成标准

进入 PyTorch Dataset 前，至少应完成：

```text
训练集检查
验证集检查
测试集检查
```

理想结果：

```text
ERROR = 0
总体状态 = PASS
```

如果只有少量 WARNING，需要逐项确认合理性。

重点确认：

```text
CSV 时间与 NetCDF 时间完全一致
跨日样本读取正常
跨月样本读取正常
所有变量存在
input/target/HEMCO 网格一致
delta 可正确计算
safe_std 和 scale 合法
归一化和反归一化可逆
不存在大面积缺测
理论非负变量没有明显负值
```

完成后，下一步可以进入：

```text
04_evaluate_persistence.py
```

用于建立最基本的持续性基线：

```text
X_pred(t+1) = X(t)
```

也可以同时开始编写：

```text
05_geoschem_dataset.py
```

但推荐先完成持续性基线，因为任何神经网络都应与它比较。





！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！1
结论

这次检查可以认为已经通过了结构和流程验证，但属于“带可解释警告的通过”，不是完全无警告的 PASS。

关键结果是：

ERROR   = 0
WARNING = 16

而且 16 个警告全部属于同一种问题：

UNEXPECTED_NEGATIVE

没有时间错配、网格不一致、变量缺失、维度错误、缺测值或归一化反变换失败。摘要也确认 8 个样本全部为 WARN，而不是 FAIL。

16 个 WARNING 是什么

我检查了你上传的 issues.csv。所有警告都来自两个气象变量：

Met_QL
Met_QI

每个抽查样本各出现两个警告，所以：

8 个样本 × 2 个变量 = 16 个 WARNING

它们的最小值约为：

Met_QL：-2.07×10⁻²¹ ～ -2.79×10⁻²¹
Met_QI：-2.11×10⁻²¹ ～ -2.80×10⁻²¹

而它们的正常正值最大约为：

10⁻⁴

也就是说，这些负值比正常正值小大约 17 个数量级，本质上接近数值零。通常属于浮点计算、插值或模式数值处理产生的微小负残差，并不代表存在真实的负云水或负云冰。

当前检查阈值是：

negative_tolerance = -1e-30

这个阈值非常严格。-2e-21 虽然在物理意义上等于零，但仍小于 -1e-30，所以被报告为警告。摘要中也记录了这个阈值。

hourly_pair_check_20180101_20180531_train_train.issues.csv

其他检查结果都正常

我进一步检查了你上传的报告：

8 个 CSV 时间全部与 NetCDF 真实时间一致；
第一个、最后一个、随机、跨日和跨月样本均成功读取；
跨日 23:30 → 次日 00:30 正常；
跨月 1月31日23:30 → 2月1日00:30 正常；
所有变量缺测率最大值为 0；
所有归一化反变换违规比例均为 0；
最大绝对反变换误差约为 9.09×10⁻¹³，在设定容差内；
所有抽样变量均有有限的最小值、最大值、均值和标准差。

本次抽样确实包含首样本、尾样本、跨日、跨月和四个随机样本。

所以这些关键环节已经通过：

时间配对          通过
跨日读取          通过
跨月读取          通过
网格一致性        通过
变量与维度        通过
delta 计算        通过
缺测检查          通过
归一化往返检查    通过
当前应该怎样处理 Met_QL 和 Met_QI

有两种方式。

方案一：暂时保留原值，只放宽检查容差

这是当前最简单、也足够合理的处理方式。

重新运行时设置：

python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split train \
  --negative-tolerance -1e-20 \
  --overwrite

因为当前最低值约为 -2.8e-21，使用：

-1e-20

作为数值噪声容限后，这些警告应当消失。

这不会修改数据，只是告诉检查器：

绝对值小于约 10
−20
 的负云水和负云冰视为浮点零。

方案二：后续 Dataset 中把 QL/QI 的微小负值裁剪到零

例如：

met_ql = np.maximum(met_ql, 0.0)
met_qi = np.maximum(met_qi, 0.0)

从物理约束角度，这更严格。

但是一旦决定这样做，最规范的方法是：

02 计算统计时也裁剪
03 检查时也裁剪
Dataset 读取时也裁剪

然后重新计算归一化统计，确保训练统计与实际模型输入完全一致。

鉴于这些负值只有约 10⁻²¹，当前没有必要立刻重跑耗时 31 分钟的 02。第一版可以先采用方案一，在后续 Dataset 中建立统一的物理裁剪配置时再决定是否重新计算。

还有一个值得注意但不是报错的问题

变量报告中部分网格的归一化极值较大，例如：

Met_QL / Met_QI：部分 normalized_max 可达到几十至接近 100
部分浓度和 delta_state：局地可超过 ±100

这不表示归一化计算错误。原因通常是：

数据分布高度偏斜；
大量网格接近零；
少量云区、污染区或极端变化值很大；
当前采用按变量、按层的普通均值和标准差。

单个小时的空间平均归一化标准差大多仍接近 1，说明总体统计是合理的。但在真正训练模型时，需要考虑：

对归一化输入做有限裁剪，例如 [-20, 20]
或者
对 QL、QI 等偏态变量使用 log1p/asinh 变换

这个问题可以在 Dataset 和初始训练试验阶段处理，不影响本次 03 的结构检查结论。

接下来怎么做

推荐先用同一个训练集归一化 NPZ检查验证集和测试集。

验证集：

python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_val.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split val \
  --negative-tolerance -1e-20

测试集：

python -u 03_check_hourly_pairs.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531_test.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2018_Jan_Mar/normalization_stats_20180101_20180531_train.npz \
  --split test \
  --negative-tolerance -1e-20

训练、验证、测试三部分都没有 ERROR 后，就可以进入：

04_evaluate_persistence.py

也就是评估最基本的持续性基线：

X
(t+1)=X(t)

当前训练集检查结果足以继续，不需要因为这 16 个极小数值负值而停下来。
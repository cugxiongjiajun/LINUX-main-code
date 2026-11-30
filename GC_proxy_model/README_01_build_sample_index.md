# 01_build_sample_index.py 使用说明

## 1. 脚本用途

`01_build_sample_index.py` 用于为已经整理好的逐小时 GEOS-Chem 日文件建立机器学习样本索引。

当前日文件通常命名为：

```text
GEOSChem.MLHourly.YYYYMMDD.nc4
```

例如：

```text
GEOSChem.MLHourly.20180101.nc4
GEOSChem.MLHourly.20180102.nc4
GEOSChem.MLHourly.20180103.nc4
```

每个日文件包含 24 个逐小时记录。机器学习任务定义为：

```text
X(t) + M(t) + E(t) -> X(t+1)
```

也可以把训练目标写成状态增量：

```text
ΔX(t) = X(t+1) - X(t)
```

模型最终预测：

```text
X_pred(t+1) = X(t) + ΔX_pred(t)
```

本脚本不会复制大型四维数组，也不会重新生成一套输入 NetCDF。它只读取：

- 每个日文件的 `time` 坐标；
- `lev/lat/lon` 维度；
- HEMCO 保存方式相关的少量全局属性；
- 文件路径和时间下标。

最终生成体积很小的 CSV 索引，供后续 PyTorch `Dataset` 动态读取数据。

---

## 2. 为什么需要样本索引

一个逐小时样本需要明确知道：

- 输入时刻在哪个文件；
- 输入时刻是文件中的第几个时间记录；
- 目标时刻在哪个文件；
- 目标时刻是文件中的第几个时间记录；
- 输入属于训练集、验证集还是测试集；
- HEMCO 排放在哪里；
- 该样本是否跨日或跨月；
- 输入和目标是否严格相差 1 小时。

例如，同一天内部的样本：

```text
输入：
GEOSChem.MLHourly.20180101.nc4
input_time_index = 0

目标：
GEOSChem.MLHourly.20180101.nc4
target_time_index = 1
```

对应：

```text
2018-01-01 00:00 -> 2018-01-01 01:00
```

跨日样本：

```text
输入：
GEOSChem.MLHourly.20180101.nc4
input_time_index = 23

目标：
GEOSChem.MLHourly.20180102.nc4
target_time_index = 0
```

对应：

```text
2018-01-01 23:00 -> 2018-01-02 00:00
```

因此，样本索引的核心作用是建立正确的 `t -> t+1` 配对，而不是重新存储数据。

---

## 3. 输入数据要求

### 3.1 文件目录

默认数据目录：

```text
/data2/jjxiong/GC/ML_hourly_daily
```

可以通过参数修改：

```bash
--data-dir /your/data/path
```

### 3.2 文件名格式

脚本识别：

```text
GEOSChem.MLHourly.YYYYMMDD.nc4
```

同时也兼容：

```text
GEOSChem.MLHourly.YYYYMMDD.nc
```

### 3.3 必需维度

每个日文件至少应包含：

```text
time
lev
lat
lon
```

当前典型网格为：

```text
time = 24
lev  = 47
lat  = 91
lon  = 144
```

脚本会检查所有日文件的 `lev/lat/lon` 维度是否一致。

### 3.4 时间坐标

日文件必须包含 `time` 变量，并具有：

```text
time:units
```

例如：

```text
minutes since 2018-01-01 00:00:00
```

脚本会读取真实时间坐标，而不是只根据文件名假定时间。

---

## 4. 默认数据划分

当前脚本默认适用于已完成的 2018 年 1 月至 10 月数据：

```text
训练集：2018-01-01 至 2018-08-31
验证集：2018-09-01 至 2018-09-30
测试集：2018-10-01 至 2018-10-31
```

对应参数：

```bash
--start 2018-01-01
--end 2018-10-31
--train-end 2018-08-31
--val-end 2018-09-30
```

数据按连续时段划分，不能随机打散相邻小时，否则会产生时间泄漏。

---

## 5. 基本运行方法

### 5.1 使用完整参数

```bash
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-01-01 \
  --end 2018-10-31 \
  --train-end 2018-08-31 \
  --val-end 2018-09-30
```

### 5.2 使用当前默认值

因为上述路径和日期已设置为默认值，所以也可以直接运行：

```bash
python -u 01_build_sample_index.py
```

### 5.3 覆盖已有索引

默认情况下，如果输出文件已存在，程序会停止，避免误覆盖。

需要重新生成时：

```bash
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-01-01 \
  --end 2018-10-31 \
  --train-end 2018-08-31 \
  --val-end 2018-09-30 \
  --overwrite
```

---

## 6. 输出文件

默认输出到数据目录：

```text
/data2/jjxiong/GC/ML_hourly_daily
```

生成：

```text
sample_index_20180101_20181031.csv
sample_index_20180101_20181031_train.csv
sample_index_20180101_20181031_val.csv
sample_index_20180101_20181031_test.csv
sample_index_20180101_20181031.summary.json
```

### 6.1 主索引

```text
sample_index_20180101_20181031.csv
```

包含训练、验证和测试的所有样本。

### 6.2 子索引

```text
sample_index_20180101_20181031_train.csv
sample_index_20180101_20181031_val.csv
sample_index_20180101_20181031_test.csv
```

后续训练代码可以直接分别读取。

### 6.3 摘要文件

```text
sample_index_20180101_20181031.summary.json
```

包含：

- 日文件数量；
- 时间记录数量；
- 有效样本数量；
- 各 split 样本数量；
- 时间缺口数量；
- 跨日样本数量；
- 跨月样本数量；
- 被排除的 split 边界样本数量；
- HEMCO 保存模式；
- 数据时间范围。

---

## 7. CSV 字段说明

每一行代表一个逐小时样本。

### 7.1 样本身份

| 字段 | 含义 |
|---|---|
| `sample_id` | 样本唯一编号 |
| `split` | `train`、`val`、`test` 或 `all` |
| `lead_hours` | 预测提前时间，当前固定为 1 |

### 7.2 输入与目标时间

| 字段 | 含义 |
|---|---|
| `input_time_utc` | 输入时间 |
| `target_time_utc` | 目标时间 |
| `input_date` | 输入日期 |
| `input_hour` | 输入小时 |
| `target_date` | 目标日期 |
| `target_hour` | 目标小时 |

### 7.3 文件位置

| 字段 | 含义 |
|---|---|
| `input_file` | 输入所在日文件 |
| `input_time_index` | 输入在文件中的时间下标 |
| `target_file` | 目标所在日文件 |
| `target_time_index` | 目标在文件中的时间下标 |

### 7.4 HEMCO 信息

| 字段 | 含义 |
|---|---|
| `hemco_mode` | `broadcast`、`separate` 或 `omit` |
| `hemco_file` | HEMCO 数据所在文件 |
| `hemco_time_index` | HEMCO 时间下标 |
| `input_month_key` | 输入对应年月，例如 `201801` |

### 7.5 边界标记

| 字段 | 含义 |
|---|---|
| `is_cross_day` | 是否跨日 |
| `is_cross_month` | 是否跨月 |

跨年样本也属于跨月，因此跨年时：

```text
is_cross_day   = 1
is_cross_month = 1
```

当前 CSV 没有单独的 `is_cross_year` 字段，但跨年配对本身可以正常处理。

---

## 8. 跨日处理

脚本会自动保留：

```text
2018-01-01 23:00 -> 2018-01-02 00:00
```

对应：

```text
input_file       = GEOSChem.MLHourly.20180101.nc4
input_time_index = 23

target_file       = GEOSChem.MLHourly.20180102.nc4
target_time_index = 0
```

不能只在每天内部建立 23 个样本，否则每天都会丢失一个跨日样本。

---

## 9. 跨月处理

脚本会自动保留：

```text
2018-01-31 23:00 -> 2018-02-01 00:00
```

并正确切换年月键：

```text
input_month_key = 201801
```

如果 HEMCO 采用 `separate` 模式，输入时刻使用 2018 年 1 月的 HEMCO 文件。

---

## 10. 跨年处理

如果数据连续存在：

```text
GEOSChem.MLHourly.20181231.nc4
GEOSChem.MLHourly.20190101.nc4
```

脚本会自动建立：

```text
2018-12-31 23:00 -> 2019-01-01 00:00
```

原因是脚本读取所有真实时间戳、排序，并检查相邻记录是否严格相差 1 小时。

### 10.1 同一个 split 内的跨年

如果跨年两侧属于同一个数据集，样本会保留。

例如：

```bash
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-07-01 \
  --end 2019-06-30 \
  --no-split
```

则：

```text
2018-12-31 23:00 -> 2019-01-01 00:00
```

会正常保留。

### 10.2 跨越 split 边界的跨年

例如：

```text
训练集结束：2018-12-31
验证集开始：2019-01-01
```

则：

```text
2018-12-31 23:00 -> 2019-01-01 00:00
```

会被主动排除。

这是正确行为，因为输入属于训练集、标签属于验证集，保留会造成数据泄漏。

---

## 11. 训练、验证和测试边界

脚本只保留输入和目标属于同一个 split 的样本。

例如默认划分：

```text
训练：2018-01-01 至 2018-08-31
验证：2018-09-01 至 2018-09-30
测试：2018-10-01 至 2018-10-31
```

以下样本会被排除：

```text
2018-08-31 23:00 -> 2018-09-01 00:00
2018-09-30 23:00 -> 2018-10-01 00:00
```

因此总样本数会比全部连续小时对少 2 个。

---

## 12. HEMCO 模式

脚本兼容之前数据整理脚本的三种 HEMCO 保存方式。

### 12.1 broadcast

HEMCO 排放已经复制到每日文件的 24 个小时：

```text
hemco_mode       = broadcast
hemco_file       = input_file
hemco_time_index = input_time_index
```

例如：

```text
input_file = GEOSChem.MLHourly.20180101.nc4
input_time_index = 6

hemco_file = GEOSChem.MLHourly.20180101.nc4
hemco_time_index = 6
```

需要注意：如果原始 HEMCO 月文件只有一个时间记录，那么广播后的 24 个小时只是维度对齐，不代表真实逐小时排放变化。

### 12.2 separate

HEMCO 按月单独保存：

```text
HEMCO.MLSelected.201801.nc4
HEMCO.MLSelected.201802.nc4
...
```

索引中：

```text
hemco_mode       = separate
hemco_file       = HEMCO.MLSelected.YYYYMM.nc4
hemco_time_index = 0
```

这种方式更节省磁盘空间。

### 12.3 omit

当前数据没有 HEMCO：

```text
hemco_mode       = omit
hemco_file       = 空
hemco_time_index = 空
```

默认程序要求 HEMCO 可用。如果允许没有 HEMCO，可以加：

```bash
--allow-missing-hemco
```

---

## 13. 时间完整性检查

程序要求连续样本严格满足：

```text
target_time - input_time = 1 hour
```

如果发现：

```text
2018-03-15 08:00
2018-03-15 10:00
```

脚本不会错误地把它们组成一小时样本。

默认会报错停止，并显示第一个缺口。

### 13.1 推荐做法

先检查：

- 是否缺少整个日文件；
- 某个日文件是否少于 24 个小时；
- 时间坐标是否错误；
- 日期范围是否写错。

### 13.2 确认允许跳过缺口

可以使用：

```bash
--allow-gaps
```

如果还缺少整个日文件，需要同时：

```bash
--allow-missing-daily-files
```

例如：

```bash
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-01-01 \
  --end 2018-10-31 \
  --allow-missing-daily-files \
  --allow-gaps
```

此时缺口两侧不会形成样本，但其他连续时段会正常保留。

---

## 14. 连续多年数据的运行方式

例如数据连续包含 2018—2019 年：

```bash
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-01-01 \
  --end 2019-12-31 \
  --train-end 2018-12-31 \
  --val-end 2019-06-30
```

对应：

```text
训练：2018-01-01 至 2018-12-31
验证：2019-01-01 至 2019-06-30
测试：2019-07-01 至 2019-12-31
```

由于 2018 年末和 2019 年初是训练/验证边界，跨年样本会被排除。

---

## 15. 不连续年份数据

如果数据只存在：

```text
2015 年
2018 年
2022 年
```

不能建立：

```text
2015-12-31 23:00 -> 2018-01-01 00:00
2018-12-31 23:00 -> 2022-01-01 00:00
```

脚本本身会检查相邻时间是否相差 1 小时，因此不会错误连接这些年份。

推荐方式是：每个连续年份或连续时间段分别建立索引，再合并并指定 split。

---

## 16. 不连续年份：推荐运行方式

### 16.1 2015 年

```bash
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2015-01-01 \
  --end 2015-12-31 \
  --no-split \
  --no-split-files \
  --output /data2/jjxiong/GC/ML_hourly_daily/sample_index_2015.csv
```

### 16.2 2018 年

```bash
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-01-01 \
  --end 2018-12-31 \
  --no-split \
  --no-split-files \
  --output /data2/jjxiong/GC/ML_hourly_daily/sample_index_2018.csv
```

### 16.3 2022 年

```bash
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2022-01-01 \
  --end 2022-12-31 \
  --no-split \
  --no-split-files \
  --output /data2/jjxiong/GC/ML_hourly_daily/sample_index_2022.csv
```

这里：

```text
--no-split
```

表示所有样本暂时标记为：

```text
split = all
```

```text
--no-split-files
```

表示不额外生成 `_all.csv` 子文件，只写一个年度索引。

---

## 17. 不连续年份：合并索引

例如希望：

```text
2015：训练集
2018：验证集
2022：测试集
```

可以创建：

```text
merge_noncontinuous_year_indexes.py
```

内容：

```python
from pathlib import Path

import pandas as pd


index_dir = Path("/data2/jjxiong/GC/ML_hourly_daily")

assignments = {
    2015: "train",
    2018: "val",
    2022: "test",
}

all_tables = []

for year, split in assignments.items():
    input_path = index_dir / f"sample_index_{year}.csv"

    if not input_path.is_file():
        raise FileNotFoundError(f"索引不存在：{input_path}")

    table = pd.read_csv(input_path)

    table["split"] = split
    table["sample_id"] = [
        f"{split}_{year}_{i:08d}" for i in range(len(table))
    ]
    table["source_year"] = year

    all_tables.append(table)

combined = pd.concat(all_tables, ignore_index=True)

combined_path = index_dir / "sample_index_2015_2018_2022.csv"
combined.to_csv(combined_path, index=False)

for split in ("train", "val", "test"):
    split_table = combined[combined["split"] == split].copy()
    split_path = index_dir / f"sample_index_2015_2018_2022_{split}.csv"
    split_table.to_csv(split_path, index=False)

    print(f"{split}: {len(split_table)} samples -> {split_path}")

print(f"all: {len(combined)} samples -> {combined_path}")
```

运行：

```bash
python -u merge_noncontinuous_year_indexes.py
```

最终得到：

```text
sample_index_2015_2018_2022.csv
sample_index_2015_2018_2022_train.csv
sample_index_2015_2018_2022_val.csv
sample_index_2015_2018_2022_test.csv
```

---

## 18. 多个不连续年份作为训练集
！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！就是目前存在的那个代码！！！！！！！！！！！！！！！！！！！！！！！！！！！！！11
例如：

```text
2015、2018：训练
2022：测试
```

可以改成：

```python
assignments = {
    2015: "train",
    2018: "train",
    2022: "test",
}
```

但机器学习通常还需要独立验证集。

一种更合理的方案：

```text
训练：2015 全年 + 2018 年 1—9 月
验证：2018 年 10—12 月
测试：2022 全年
```

先分别生成四个连续时间段的索引：

sample_index_2015.csv
sample_index_2018_train.csv
sample_index_2018_val.csv
sample_index_2022.csv

然后用合并脚本生成：

训练集 = 2015 全年 + 2018 年 1—9 月
验证集 = 2018 年 10—12 月
测试集 = 2022 全年
第一步：生成 2015 年索引
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2015-01-01 \
  --end 2015-12-31 \
  --no-split \
  --no-split-files \
  --output /data2/jjxiong/GC/ML_hourly_daily/sample_index_2015.csv
第二步：生成 2018 年训练部分
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-01-01 \
  --end 2018-09-30 \
  --no-split \
  --no-split-files \
  --output /data2/jjxiong/GC/ML_hourly_daily/sample_index_2018_train.csv
第三步：生成 2018 年验证部分
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-10-01 \
  --end 2018-12-31 \
  --no-split \
  --no-split-files \
  --output /data2/jjxiong/GC/ML_hourly_daily/sample_index_2018_val.csv
第四步：生成 2022 年测试索引
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2022-01-01 \
  --end 2022-12-31 \
  --no-split \
  --no-split-files \
  --output /data2/jjxiong/GC/ML_hourly_daily/sample_index_2022.csv
第五步：合并索引

把新的脚本放在服务器上，然后运行：

python -u merge_noncontinuous_year_indexes.py \
  --index-dir /data2/jjxiong/GC/ML_hourly_daily

如果文件已经存在，需要覆盖：

python -u merge_noncontinuous_year_indexes.py \
  --index-dir /data2/jjxiong/GC/ML_hourly_daily \
  --overwrite
合并后生成的文件
sample_index_2015_2018_2022.csv

sample_index_2015_2018_2022_train.csv
sample_index_2015_2018_2022_val.csv
sample_index_2015_2018_2022_test.csv

sample_index_2015_2018_2022.summary.json

其中训练集文件：

sample_index_2015_2018_2022_train.csv

同时包含：

2015-01-01 至 2015-12-31
2018-01-01 至 2018-09-30

这两个时间段在 CSV 中排列在一起，但不会建立：

2015-12-31 23:00 → 2018-01-01 00:00

因为样本配对早已在各自的年度索引中独立完成，合并过程只是纵向拼接现有行。

同样也不会包含：

2018-09-30 23:00 → 2018-10-01 00:00

因为训练部分和验证部分是分别建立索引的。

合并脚本还会做的检查

脚本会检查：

每个输入索引是否存在；
必要字段是否完整；
每个样本是否严格为 t → t+1；
合并后是否出现重复样本；
同一个时间戳是否同时出现在不同 split；
样本编号是否唯一；
各时间段分别贡献了多少样本。

正常输出类似：

========== 索引合并完成 ==========
训练样本：...
验证样本：...
测试样本：...
全部样本：...
主索引  ：.../sample_index_2015_2018_2022.csv
摘要文件：.../sample_index_2015_2018_2022.summary.json

各来源样本数：
split source_period  samples
train     2015_full     ...
train    2018_01_09     ...
val      2018_10_12     ...
test      2022_full     ...
==================================

后续计算归一化参数时，只读取：

sample_index_2015_2018_2022_train.csv

这样统计量就只来自：

2015 全年 + 2018 年 1—9 月

不会使用验证集和测试集数据。

---

## 19. 一次扫描多个不连续年份

也可以一次扫描 2015—2022：

```bash
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2015-01-01 \
  --end 2022-12-31 \
  --no-split \
  --allow-missing-daily-files \
  --allow-gaps \
  --output /data2/jjxiong/GC/ML_hourly_daily/sample_index_available_years.csv
```

脚本会保留：

```text
2015 年内部的连续逐小时样本
2018 年内部的连续逐小时样本
2022 年内部的连续逐小时样本
```

跳过：

```text
2015 -> 2018
2018 -> 2022
```

但这种方法不如分年份运行清晰，因为：

1. 会报告大量缺失日期；
2. 默认连续时间划分不适合表达任意年份到 split 的映射；
3. 后续检查某一年数据质量不够方便。

因此推荐：

```text
每个连续时间段单独建索引
-> 检查每个索引
-> 再合并并指定 train/val/test
```

---

## 20. 路径保存方式

默认 CSV 中保存相对于 `data-dir` 的路径，例如：

```text
GEOSChem.MLHourly.20180101.nc4
```

后续 `Dataset` 应使用：

```python
full_path = data_dir / row["input_file"]
```

这样即使整个数据目录移动，索引仍然容易复用。

如果需要保存绝对路径：

```bash
--absolute-paths
```

CSV 中会写成：

```text
/data2/jjxiong/GC/ML_hourly_daily/GEOSChem.MLHourly.20180101.nc4
```

通常推荐保留默认的相对路径。

---

## 21. 自定义输出路径

可以指定：

```bash
--output /path/to/custom_index.csv
```

例如：

```bash
python -u 01_build_sample_index.py \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --start 2018-01-01 \
  --end 2018-10-31 \
  --train-end 2018-08-31 \
  --val-end 2018-09-30 \
  --output /data2/jjxiong/GC/indexes/sample_index_2018_01_10.csv
```

程序会自动创建输出目录。

---

## 22. 理论样本数

如果 2018 年 1 月 1 日至 10 月 31 日每天都有完整 24 小时：

```text
总时间记录数 = 304 天 × 24 = 7296
```

全部相邻小时对：

```text
7296 - 1 = 7295
```

训练/验证和验证/测试两个边界各排除一个样本：

```text
有效样本数 = 7295 - 2 = 7293
```

理论分布：

```text
训练集：5831
验证集：719
测试集：743
总计：7293
```

如果实际数量不同，需要检查：

- 是否缺少日文件；
- 日文件是否不是 24 个时间记录；
- 时间坐标是否重复；
- 是否存在时间缺口；
- HEMCO 伴随文件是否缺失；
- 实际开始或结束日期是否不同。

---

## 23. 正常结束日志

成功时会显示类似：

```text
========== 样本索引完成 ==========
日文件数        : 304
时间记录数      : 7296
有效逐小时样本数: 7293
各数据集样本数  : {'test': 743, 'train': 5831, 'val': 719}
跨日样本数      : ...
跨月样本数      : ...
划分边界排除数  : 2
时间缺口数      : 0
主索引          : ...
摘要            : ...
==================================
```

重点检查：

```text
时间缺口数 = 0
```

以及各 split 样本数量是否合理。

---

## 24. 运行后检查

查看主索引前几行：

```bash
head -5 \
/data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20181031.csv
```

查看摘要：

```bash
cat \
/data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20181031.summary.json
```

查看各 split 行数：

```bash
wc -l \
/data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20181031_*.csv
```

注意 CSV 第一行是表头，因此：

```text
实际样本数 = wc -l 的结果 - 1
```

检查跨日样本：

```bash
python - <<'PY'
import pandas as pd

path = "/data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20181031.csv"
df = pd.read_csv(path)

print(df[df["is_cross_day"] == 1].head())
PY
```

检查跨月样本：

```bash
python - <<'PY'
import pandas as pd

path = "/data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20181031.csv"
df = pd.read_csv(path)

print(
    df[df["is_cross_month"] == 1][
        [
            "input_time_utc",
            "target_time_utc",
            "input_file",
            "target_file",
            "hemco_file",
        ]
    ]
)
PY
```

---

## 25. 常见问题

### 25.1 为什么没有生成 NetCDF

这个脚本本来就不生成新的大型 NetCDF。

它只生成：

```text
CSV 样本索引
JSON 摘要
```

数据数组仍然保存在原来的每日 NetCDF 文件中。

### 25.2 为什么某个 split 少了一个样本

训练/验证或验证/测试边界的 `23:00 -> 00:00` 样本会被排除，以防数据泄漏。

### 25.3 为什么程序报告缺少日文件

请求时间范围内至少有一天没有找到：

```text
GEOSChem.MLHourly.YYYYMMDD.nc4
```

先检查：

```bash
ls /data2/jjxiong/GC/ML_hourly_daily/GEOSChem.MLHourly.*.nc4 | wc -l
```

### 25.4 为什么发现时间缺口

可能原因：

- 整个日文件缺失；
- 某个日文件少于 24 小时；
- `time` 坐标错误；
- 两个文件的时间重复；
- 数据整理时漏写某个小时。

### 25.5 为什么 separate 模式报 HEMCO 文件不存在

日文件指向的：

```text
HEMCO.MLSelected.YYYYMM.nc4
```

没有放在相同目录，或文件名不一致。

如果只是暂时构建不含排放的索引：

```bash
--allow-missing-hemco
```

但正式 M3 模型训练前应补齐排放文件。

### 25.6 不连续年份能否直接拼接

可以合并 CSV，但不能把年份边界组成样本。

正确原则：

```text
同一连续时段内部：建立 t -> t+1
不同年份或不同 split 之间：不建立配对
最后只合并索引表
```

---

## 26. 参数汇总

查看完整帮助：

```bash
python 01_build_sample_index.py --help
```

主要参数：

| 参数 | 作用 |
|---|---|
| `--data-dir` | 每日 NetCDF 所在目录 |
| `--output` | 主索引输出路径 |
| `--start` | 开始日期，包含 |
| `--end` | 结束日期，包含 |
| `--train-end` | 训练集最后一天 |
| `--val-end` | 验证集最后一天 |
| `--no-split` | 不划分 train/val/test |
| `--allow-gaps` | 允许跳过时间缺口 |
| `--allow-missing-daily-files` | 允许缺少整个日文件 |
| `--allow-missing-hemco` | 允许 HEMCO 文件缺失 |
| `--absolute-paths` | CSV 保存绝对路径 |
| `--no-split-files` | 不写 train/val/test 子索引 |
| `--overwrite` | 覆盖已有输出 |
| `--verbose` | 输出详细日志 |

---

## 27. 后续 PyTorch Dataset 的使用逻辑

后续 `Dataset` 会逐行读取 CSV：

```python
row = index.iloc[i]
```

得到输入：

```python
input_path = data_dir / row["input_file"]
input_time_index = int(row["input_time_index"])
```

得到标签：

```python
target_path = data_dir / row["target_file"]
target_time_index = int(row["target_time_index"])
```

然后读取状态：

```python
X_t = input_nc[state_variables][input_time_index]
X_t1 = target_nc[state_variables][target_time_index]
```

训练目标：

```python
delta_X = X_t1 - X_t
```

同时读取：

```python
M_t = input_nc[meteorology_variables][input_time_index]
E_t = hemco_nc[emission_variables][hemco_time_index]
```

最终返回：

```text
inputs:
    state_t
    meteorology_t
    emissions_t

target:
    delta_state
```

---

## 28. 本阶段完成标准

进入下一步 `02_compute_normalization_stats.py` 前，应确认：

- 所有期望日文件均被发现；
- 所有日文件网格一致；
- 时间记录连续；
- 没有重复时间戳；
- `时间缺口数 = 0`；
- 跨日样本正常存在；
- 跨月样本正常存在；
- split 边界样本被正确排除；
- HEMCO 文件引用正确；
- 训练、验证和测试样本数合理；
- CSV 中的文件路径可以实际打开。

完成这些检查后，下一步是：

```text
02_compute_normalization_stats.py
```

该脚本只使用训练集样本计算变量的均值、标准差、分位数和异常值统计，不能使用验证集或测试集计算归一化参数。




该脚本运行完后需要运行
head -5 /data2/jjxiong/GC/ML_hourly_daily/sample_index_20180101_20180531.csv
01_test1.py
01_test2.py
检查
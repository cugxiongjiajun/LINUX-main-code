# 05_geoschem_dataset.py 使用说明

## 1. 脚本用途

`05_geoschem_dataset.py` 用于把前四个步骤连接成可供 PyTorch 训练直接使用的数据层：

```text
01 生成的逐小时样本索引 CSV
+
每日 GEOSChem.MLHourly NetCDF
+
02 生成的训练集 normalization NPZ
+
PyTorch Dataset / DataLoader
```

当前机器学习任务为：

```text
X(t) + M(t) + E(t) -> X(t+1)
```

推荐预测状态增量：

```text
ΔX(t) = X(t+1) - X(t)
```

模型最终重建：

```text
X_pred(t+1) = X(t) + ΔX_pred(t)
```

本脚本不会重新生成大型 NetCDF，也不会把全年数据一次性载入内存。它根据索引逐样本读取需要的时间记录，并在读取后立即完成变换、归一化和 Tensor 转换。

---

## 2. 在完整流程中的位置

当前代码顺序为：

```text
01_build_sample_index.py
02_compute_normalization_stats.py
03_check_hourly_pairs.py
04_evaluate_persistence.py
05_geoschem_dataset.py
06_model_rescnn.py
07_train_m1.py
08_train_m2_m3.py
09_rollout_evaluation.py
```

前四步分别完成：

```text
01：建立严格一小时 t -> t+1 索引
02：只用训练集计算归一化统计
03：检查时间、变量、网格和变换可逆性
04：建立 X_pred(t+1)=X(t) 的持续性基线
```

`05` 的职责是把这些结果封装成稳定、可复用的数据接口。`06—09` 不应再自行解析 CSV、硬编码变量顺序或重复实现排放变换。

---

## 3. 三种输入方案

脚本通过：

```bash
--input-mode m1|m2|m3
```

控制实际读取的变量组。

### 3.1 M1：仅当前化学状态

```text
输入：X(t)
标签：ΔX(t)
```

返回：

```text
state
目标字段
```

M1 用于判断仅依赖当前状态时，网络能否超过持续性基线。

### 3.2 M2：状态加气象

```text
输入：X(t) + M3D(t) + M2D(t)
标签：ΔX(t)
```

返回：

```text
state
met3d
met2d
目标字段
```

M2 用于衡量风场、温度、湿度、云、边界层和降水等气象信息带来的改进。

### 3.3 M3：状态、气象和排放

```text
输入：X(t) + M3D(t) + M2D(t) + E3D(t) + E2D(t)
标签：ΔX(t)
```

返回：

```text
state
met3d
met2d
emission3d
emission2d
目标字段
```

M3 是当前完整输入方案。

### 3.4 为什么按模式读取

如果训练 M1，Dataset 不会读取气象和排放；训练 M2 时也不会读取 HEMCO。这可以减少不必要的磁盘读取和 CPU 开销。

---

## 4. 默认返回内容和形状

当前归一化文件包含：

```text
state        ：18 个三维状态变量
met3d        ：11 个三维气象变量
met2d        ：8 个二维气象变量
emission3d   ：9 个三维排放变量
emission2d   ：14 个二维排放变量
delta_state  ：18 个三维状态增量
```

在当前 47 层、91×144 网格上，单样本形状为：

| 字段 | 形状 | 含义 |
|---|---|---|
| `state` | `[18,47,91,144]` | 归一化的 `X(t)` |
| `met3d` | `[11,47,91,144]` | 归一化三维气象 |
| `met2d` | `[8,91,144]` | 归一化二维气象 |
| `emission3d` | `[9,47,91,144]` | 变换和归一化三维排放 |
| `emission2d` | `[14,91,144]` | 变换和归一化二维排放 |
| `target_delta` | `[18,47,91,144]` | 归一化 `X(t+1)-X(t)` |

当 DataLoader 使用：

```text
batch_size = B
```

则形状前增加 batch 维：

```text
state        : [B,18,47,91,144]
met3d        : [B,11,47,91,144]
met2d        : [B,8,91,144]
emission3d   : [B,9,47,91,144]
emission2d   : [B,14,91,144]
target_delta : [B,18,47,91,144]
```

---

## 5. 二维变量为什么不在 Dataset 中广播到 47 层

二维气象和二维排放保持：

```text
[C,lat,lon]
```

而不是提前变成：

```text
[C,47,lat,lon]
```

原因是广播后的值在每个垂直层完全相同，却会显著增加 CPU 内存、进程间传输和 GPU 拷贝量。

推荐在 `06_model_rescnn.py` 中根据网络设计处理二维场，例如：

```text
单独二维编码后与三维特征融合
```

或者在 GPU 上临时使用：

```python
met2d_3d = met2d[:, :, None, :, :].expand(
    -1, -1, nlev, -1, -1
)
```

`expand` 只建立视图，比在 Dataset 中实际复制 47 份更节省内存。

---

## 6. 标签类型

通过：

```bash
--target-kind delta|state|both
```

控制标签。

### 6.1 delta

默认值：

```text
target_delta = normalize(X(t+1)-X(t))
```

适合当前增量预测方案。

### 6.2 state

返回：

```text
target_state = normalize(X(t+1))
```

适合直接预测下一小时状态的对照实验。

### 6.3 both

同时返回：

```text
target_delta
target_state
```

主要用于检查或特殊的多目标训练。常规训练不建议同时返回，因为会增加 batch 内存。

---

## 7. 变量顺序

Dataset 不在代码中重新硬编码状态、气象和排放顺序。

变量名和顺序直接读取：

```text
state_names
met3d_names
met2d_names
emission3d_names
emission2d_names
delta_state_names
```

因此，实际堆叠顺序始终与 `02_compute_normalization_stats.py` 的 NPZ 一致。

可以查看：

```python
print(dataset.normalization["state"].names)
print(dataset.normalization["met3d"].names)
print(dataset.normalization["emission3d"].names)
```

训练和模型代码不要另外维护一份变量列表。

---

## 8. 归一化方法

### 8.1 状态、增量和气象

使用：

```text
z = (x - mean) / safe_std
```

三维变量按变量和垂直层分别归一化：

```text
mean[channel,lev]
safe_std[channel,lev]
```

二维变量使用：

```text
mean[channel,0]
safe_std[channel,0]
```

### 8.2 排放

排放使用 NPZ 中记录的变换，而不是 Dataset 自行决定。

当前默认是：

```text
E1 = asinh(E / scale)
E_norm = (E1 - mean) / safe_std
```

其中：

```text
scale[channel,lev]
```

或二维变量的：

```text
scale[channel,0]
```

如果 02 使用：

```bash
--emission-transform none
```

Dataset 会自动按 NPZ 改为普通 z-score。

---

## 9. 反归一化和下一小时状态重建

Dataset 暴露：

```python
dataset.normalization
```

### 9.1 反归一化模型输出的增量

```python
delta_pred_raw = dataset.normalization.decode_tensor(
    "delta_state",
    delta_pred_norm,
)
```

支持：

```text
[C,L,Y,X]
[B,C,L,Y,X]
```

### 9.2 反归一化当前状态

```python
state_t_raw = dataset.normalization.decode_tensor(
    "state",
    batch["state"],
)
```

### 9.3 重建下一小时状态

```python
state_pred_t1 = dataset.normalization.reconstruct_next_state_tensor(
    batch["state"],
    delta_pred_norm,
)
```

等价于：

```text
state_pred_t1 = inverse_state(state_norm)
              + inverse_delta(delta_pred_norm)
```

这个接口可在 `09_rollout_evaluation.py` 中继续使用。

---

## 10. 原始量纲数据

常规训练默认不返回原始量纲状态，避免额外占用内存。

检查或评价时可以启用：

```bash
--return-raw-state
--return-raw-target
```

返回：

```text
raw_state
raw_target_state
```

Python 中对应：

```python
dataset = GEOSChemHourlyDataset(
    ...,
    return_raw_state=True,
    return_raw_target=True,
)
```

正式训练通常保持：

```text
False
```

---

## 11. 缺测和非有限值策略

默认：

```bash
--missing-policy error
```

如果任何返回张量包含：

```text
NetCDF mask
NaN
Inf
```

Dataset 会立即报错，并给出样本和变量组。

这是第一版最安全的策略，因为 03 已经检查训练、验证和测试数据没有明显缺测。

可选：

```bash
--missing-policy zero
```

此时归一化后的无效位置会填为：

```text
0
```

即训练分布均值位置。

只有明确设计了缺测处理或有效掩膜时才建议使用 `zero`。当前正式实验推荐保留 `error`。

---

## 12. 归一化值裁剪

03 的检查可能发现少量局地网格具有较大的归一化极值。这不一定是错误，但可能影响早期训练稳定性。

脚本提供：

```bash
--input-clip 20
```

表示把所有归一化输入裁剪为：

```text
[-20,20]
```

标签单独控制：

```bash
--target-clip 20
```

第一轮正式实验建议：

```text
input_clip  = None
target_clip = None
```

先建立未经人为裁剪的 M1/M2/M3 基线。如果发现梯度爆炸或极端值主导优化，可以再建立明确记录的裁剪实验。

特别是 `target_clip` 会改变监督标签，因此不应在没有对照实验的情况下默认启用。

---

## 13. NetCDF 文件缓存

逐小时相邻样本会反复访问同一个日文件。如果每次 `__getitem__` 都重新打开文件，I/O 开销会很大。

Dataset 使用每个进程独立的 LRU 缓存：

```bash
--max-open-files 8
```

含义是每个 DataLoader worker 最多保持 8 个只读 NetCDF 文件句柄。

M3 中一个样本通常可能涉及：

```text
输入日文件
目标日文件
HEMCO 文件
```

同日样本的输入和目标是同一个文件，缓存不会重复打开。

### 13.1 为什么每个 worker 必须独立

NetCDF4/HDF5 文件句柄不应在多个 DataLoader 进程之间共享。

当前实现会：

```text
检测进程 PID
fork 后清空继承的句柄
worker 初始化时重建缓存
spawn 序列化时关闭旧缓存
```

因此缓存逻辑适用于：

```text
num_workers = 0
Linux fork
persistent_workers
```

缓存对象本身也实现了 spawn 所需的序列化清理，但由于文件名以数字开头，若显式把 DataLoader 启动方式改为 `spawn`，还必须把该文件复制/重命名为可正常导入的模块名，例如：

```text
geoschem_dataset.py
```

在当前 Linux Slurm 环境使用默认 `fork` 时，不需要额外处理。

### 13.2 文件句柄数量估算

例如：

```text
num_workers = 4
max_open_files = 8
```

理论最大打开数量约为：

```text
4 × 8 = 32
```

如果集群的文件句柄限制较严，可降低为：

```bash
--max-open-files 4
```

---

## 14. 安装依赖

需要：

```text
Python >= 3.9
numpy
pandas
netCDF4
torch
```

当前环境可以检查：

```bash
python - <<'PY'
import numpy
import pandas
import netCDF4
import torch

print("numpy  :", numpy.__version__)
print("pandas :", pandas.__version__)
print("netCDF4:", netCDF4.__version__)
print("torch  :", torch.__version__)
PY
```

---

## 15. 当前 2019 数据的文件路径

当前时间范围为：

```text
2019-01-01 至 2019-12-30
```

划分为：

```text
train：2019-01-01 至 2019-09-30
val  ：2019-10-01 至 2019-10-31
test ：2019-11-01 至 2019-12-30
```

索引通常为：

```text
/data2/jjxiong/GC/ML_hourly_daily/
sample_index_20190101_20191230_train.csv

/data2/jjxiong/GC/ML_hourly_daily/
sample_index_20190101_20191230_val.csv

/data2/jjxiong/GC/ML_hourly_daily/
sample_index_20190101_20191230_test.csv
```

训练归一化 NPZ 应为类似：

```text
/data2/jjxiong/GC/ML_hourly_daily/
normalization/2019_Jan_Dec/
normalization_stats_20190101_20191230_train.npz
```

实际文件名以 02 的正式输出为准。验证集和测试集必须继续使用这个训练集 NPZ。

---

## 16. 第一步：M1 小规模检查

只取前两个训练样本：

```bash
python -u 05_geoschem_dataset.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split train \
  --input-mode m1 \
  --target-kind delta \
  --max-samples 2 \
  --batch-size 1 \
  --num-workers 0 \
  --benchmark-batches 2 \
  --return-metadata
```

预计主要输出：

```text
state        [1,18,47,91,144]
target_delta [1,18,47,91,144]
```

---

## 17. 第二步：M2 小规模检查

```bash
python -u 05_geoschem_dataset.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split train \
  --input-mode m2 \
  --target-kind delta \
  --max-samples 2 \
  --batch-size 1 \
  --num-workers 0 \
  --benchmark-batches 2
```

预计增加：

```text
met3d [1,11,47,91,144]
met2d [1,8,91,144]
```

---

## 18. 第三步：M3 小规模检查

```bash
python -u 05_geoschem_dataset.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split train \
  --input-mode m3 \
  --target-kind delta \
  --max-samples 2 \
  --batch-size 1 \
  --num-workers 0 \
  --benchmark-batches 2
```

预计增加：

```text
emission3d [1,9,47,91,144]
emission2d [1,14,91,144]
```

该步骤同时验证：

```text
HEMCO 路径和时间下标
排放变量维度
asinh 变换
排放归一化
```

---

## 19. 检查多 worker

单进程通过后，再测试：

```bash
python -u 05_geoschem_dataset.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split train \
  --input-mode m3 \
  --max-samples 8 \
  --batch-size 1 \
  --num-workers 2 \
  --prefetch-factor 2 \
  --benchmark-batches 4
```

建议按以下顺序增加：

```text
num_workers=0
num_workers=1
num_workers=2
num_workers=4
```

不要直接假定 worker 越多越快。全球 47 层 NetCDF 的性能同时受：

```text
共享文件系统吞吐
CPU 解压
进程调度
内存带宽
单节点文件句柄限制
```

影响。

---

## 20. 检查验证集

验证集必须继续使用训练归一化 NPZ：

```bash
python -u 05_geoschem_dataset.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20190101_20191230_val.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split val \
  --input-mode m3 \
  --max-samples 4 \
  --batch-size 1 \
  --num-workers 0 \
  --benchmark-batches 4 \
  --return-metadata
```

验证集归一化后的均值和标准差不必等于 0 和 1，这是正常的。

---

## 21. 检查测试集

```bash
python -u 05_geoschem_dataset.py \
  --index-csv /data2/jjxiong/GC/ML_hourly_daily/sample_index_20190101_20191230_test.csv \
  --data-dir /data2/jjxiong/GC/ML_hourly_daily \
  --normalization-npz /data2/jjxiong/GC/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split test \
  --input-mode m3 \
  --max-samples 4 \
  --batch-size 1 \
  --num-workers 0 \
  --benchmark-batches 4 \
  --return-metadata
```

---

## 22. Python 中创建 Dataset

### 22.1 编号文件的导入限制

Python 模块名不能直接以数字开头，因此不能使用普通的 `from 05_geoschem_dataset import ...`。正式工程中有两种做法：

```text
做法一：把文件复制或重命名为 geoschem_dataset.py
做法二：训练脚本使用 importlib 按文件路径加载
```

更推荐在同一目录保留阶段编号文件，同时在训练脚本使用 `importlib`。示例见下一节。

---

## 23. 在 07/08 中加载编号模块

```python
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

module_path = Path(__file__).with_name("05_geoschem_dataset.py")
spec = spec_from_file_location("geoschem_dataset", module_path)
if spec is None or spec.loader is None:
    raise ImportError(f"无法加载 {module_path}")

geoschem_dataset = module_from_spec(spec)
sys.modules[spec.name] = geoschem_dataset
spec.loader.exec_module(geoschem_dataset)

GEOSChemHourlyDataset = geoschem_dataset.GEOSChemHourlyDataset
make_dataloader = geoschem_dataset.make_dataloader
```

然后：

```python
train_dataset = GEOSChemHourlyDataset(
    index_csv=(
        "/data2/jjxiong/GC/ML_hourly_daily/"
        "sample_index_20190101_20191230_train.csv"
    ),
    data_dir="/data2/jjxiong/GC/ML_hourly_daily",
    normalization_npz=(
        "/data2/jjxiong/GC/ML_hourly_daily/normalization/"
        "2019_Jan_Dec/"
        "normalization_stats_20190101_20191230_train.npz"
    ),
    split="train",
    input_mode="m1",
    target_kind="delta",
    missing_policy="error",
)

train_loader = make_dataloader(
    train_dataset,
    batch_size=1,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True,
    seed=42,
)
```

---

## 24. 训练循环中的基本使用

```python
for batch in train_loader:
    state = batch["state"].to(device, non_blocking=True)
    target = batch["target_delta"].to(device, non_blocking=True)

    prediction = model(state)
    loss = loss_function(prediction, target)
```

M2：

```python
state = batch["state"].to(device, non_blocking=True)
met3d = batch["met3d"].to(device, non_blocking=True)
met2d = batch["met2d"].to(device, non_blocking=True)

prediction = model(state, met3d, met2d)
```

M3：

```python
state = batch["state"].to(device, non_blocking=True)
met3d = batch["met3d"].to(device, non_blocking=True)
met2d = batch["met2d"].to(device, non_blocking=True)
emission3d = batch["emission3d"].to(device, non_blocking=True)
emission2d = batch["emission2d"].to(device, non_blocking=True)

prediction = model(
    state,
    met3d,
    met2d,
    emission3d,
    emission2d,
)
```

---

## 25. metadata

默认不返回 metadata，减少训练时 Python 对象和字符串的整理开销。

启用：

```bash
--return-metadata
```

或：

```python
return_metadata=True
```

返回：

```text
sample_id
split
input_time_utc
target_time_utc
input_hour
input_month_key
is_cross_day
is_cross_month
hemco_mode
```

metadata 适合：

```text
验证和测试结果追踪
寻找最大误差样本
按小时或月份分组
rollout 起始时间选择
```

正式训练通常关闭。

---

## 26. 面积权重

Dataset 提供：

```python
weights = dataset.area_weights()
```

返回：

```text
[lat,lon]
```

默认使用：

```text
cos(latitude)
```

并归一化到空间平均值约为 1。

训练中可以扩展为：

```python
weights = weights[None, None, None, :, :].to(device)
```

然后计算面积加权损失。

是否在 07/08 中加入面积权重，应作为明确的训练配置记录。为了与 04 的全球评价保持一致，推荐至少报告面积加权验证指标。

---

## 27. CLI 输出摘要 JSON

可选：

```bash
--summary-json /path/to/dataset_check.summary.json
```

例如：

```bash
python -u 05_geoschem_dataset.py \
  --index-csv /path/to/train.csv \
  --normalization-npz /path/to/train_stats.npz \
  --input-mode m3 \
  --max-samples 8 \
  --benchmark-batches 4 \
  --summary-json /path/to/dataset_m3_smoke.summary.json
```

摘要包含：

```text
索引和归一化路径
split
输入模式
样本数量
时间范围
网格形状
各组通道数和变量名
裁剪与缺测策略
实际读取 batch 的形状和数值范围
运行时间
```

---

## 28. sample-stride 和 max-samples

### 28.1 max-samples

```bash
--max-samples 24
```

只保留筛选后的前 24 个样本，用于 smoke test。

### 28.2 sample-stride

```bash
--sample-stride 24
```

每 24 个索引样本取一个。

只适合：

```text
调试
I/O 测试
模型结构 smoke test
```

正式训练必须使用：

```text
sample_stride = 1
max_samples = None
```

---

## 29. 训练集 shuffle

训练集：

```python
shuffle=True
```

验证和测试：

```python
shuffle=False
```

注意：

```text
Dataset 中的原始索引仍按时间排序
shuffle 只由 DataLoader 的 sampler 实现
```

这样 `09_rollout_evaluation.py` 仍可以使用时间有序的数据集。

---

## 30. batch_size 建议

单个完整 M3 样本较大，尤其是：

```text
18 个状态通道
11 个三维气象通道
9 个三维排放通道
47 层全球网格
```

建议第一轮从：

```text
batch_size = 1
```

开始。

之后根据 GPU 显存和模型结构尝试：

```text
batch_size = 2
梯度累积
混合精度
```

不要只根据原始输入大小估计显存，ResCNN 中间特征通常比输入占用更多。

---

## 31. DataLoader 参数建议

第一轮：

```python
batch_size=1
num_workers=0
pin_memory=False
```

确认数值和模型接口后：

```python
batch_size=1
num_workers=2
pin_memory=True
persistent_workers=True
prefetch_factor=2
```

如果共享文件系统压力大，可能：

```text
num_workers=1 比 4 更快
```

应使用实际训练节点测量，而不是在登录节点得出结论。

---

## 32. 常见错误

### 32.1 normalization NPZ 缺少 group

例如 M3 报：

```text
归一化 NPZ 缺少 emission3d_names
```

说明 02 正式统计没有包含 emissions，或传错了 NPZ。

应确认 02 使用：

```text
state,delta_state,met3d,met2d,emissions
```

### 32.2 M3 样本没有 HEMCO

报错类似：

```text
M3 需要排放，但 hemco_mode=omit
```

M1/M2 可在无 HEMCO 时运行，M3 不可以。

### 32.3 变量维度不一致

例如：

```text
Met_PBLH 维度不是 (time,lat,lon)
```

应先检查是否使用了正确的 `GEOSChem.MLHourly` 文件，以及 02/03 是否基于同一批数据。

### 32.4 NetCDF lev 与 NPZ lev 不一致

说明归一化文件与当前数据网格不匹配。不能忽略，应重新选择正确 NPZ 或重新计算统计量。

### 32.5 too many open files

降低：

```text
num_workers
max_open_files
```

例如：

```bash
--num-workers 2 --max-open-files 4
```

### 32.6 DataLoader worker exited unexpectedly

先改为：

```text
num_workers=0
```

这样真实异常会直接显示在主进程。常见原因包括：

```text
文件缺失
时间下标越界
变量缺失
节点内存不足
HDF5/NetCDF 运行库问题
```

### 32.7 归一化输入出现极大值

先确认：

```text
原始值有限
使用的是训练 NPZ
变量顺序一致
单位未改变
```

结构无误后，再决定是否设置：

```bash
--input-clip 20
```

---

## 33. 与 06_model_rescnn.py 的接口约定

建议 06 的模型保持以下函数接口。

M1：

```python
prediction = model(state)
```

M2：

```python
prediction = model(state, met3d, met2d)
```

M3：

```python
prediction = model(
    state,
    met3d,
    met2d,
    emission3d,
    emission2d,
)
```

统一输出：

```text
[B,18,47,91,144]
```

表示：

```text
归一化的 delta_state
```

模型内部如何融合二维和三维场，由 06 决定；05 不预先限制。

---

## 34. 与 07_train_m1.py 的接口约定

`07_train_m1.py` 应创建：

```python
input_mode="m1"
target_kind="delta"
```

训练目标：

```python
prediction = model(batch["state"])
target = batch["target_delta"]
```

验证时应至少计算：

```text
归一化 RMSE
归一化 MAE
```

并与 04 的验证集持续性结果比较。

---

## 35. 与 08_train_m2_m3.py 的接口约定

M2：

```python
input_mode="m2"
```

M3：

```python
input_mode="m3"
```

建议 08 通过命令行参数切换：

```bash
--model-variant m2
--model-variant m3
```

并确保两者使用相同：

```text
训练/验证索引
归一化 NPZ
随机种子
优化器
学习率策略
损失定义
训练轮数
验证指标
```

这样才能公平评估气象和排放的增量贡献。

---

## 36. 与 09_rollout_evaluation.py 的接口约定

单步模型输出为归一化增量：

```text
delta_pred_norm
```

先反归一化：

```python
delta_pred_raw = normalization.decode_tensor(
    "delta_state",
    delta_pred_norm,
)
```

当前状态也反归一化：

```python
state_raw = normalization.decode_tensor(
    "state",
    state_norm,
)
```

得到：

```python
state_next_raw = state_raw + delta_pred_raw
```

下一步再次输入模型前，应使用状态统计重新归一化：

```python
state_next_norm = normalization.encode_tensor(
    "state",
    state_next_raw,
)
```

注意：rollout 中气象和排放必须推进到对应的新输入时刻，不能一直复用初始时刻强迫场。

---

## 37. 当前阶段的推荐验收顺序

### 37.1 单进程 M1

```text
2—4 个样本
num_workers=0
无异常
shape 正确
全部有限
```

### 37.2 单进程 M2

确认：

```text
met3d/met2d 正确出现
```

### 37.3 单进程 M3

确认：

```text
排放读取和 asinh 正常
```

### 37.4 多进程

确认：

```text
num_workers=2
连续读取多个 batch
没有 HDF5/NetCDF 句柄错误
```

### 37.5 train/val/test

使用同一个训练 NPZ 分别检查三个 split。

### 37.6 反归一化

至少对一个 batch 验证：

```python
state_next = normalization.reconstruct_next_state_tensor(
    batch["state"],
    batch["target_delta"],
)
```

与启用：

```text
return_raw_target=True
```

得到的 `raw_target_state` 一致。

---

## 38. 本阶段完成标准

进入 `06_model_rescnn.py` 前，建议确认：

```text
M1、M2、M3 均可初始化
train、val、test 均可读取
所有返回 Tensor 形状符合预期
所有训练输入和标签均为有限值
变量顺序与 NPZ 一致
跨日样本可正常读取
跨月样本可正常读取
M3 的 HEMCO 引用正确
排放变换与 02 一致
增量反归一化可以重建真实 X(t+1)
num_workers=0 正常
至少一个多 worker 配置正常
```

完成后即可进入：

```text
06_model_rescnn.py
```

第一版 06 应优先保证：

```text
输入输出形状正确
前向传播可运行
单 batch 反向传播可运行
模型输出为归一化 delta_state
```

然后再进入完整训练。

---

## 39. 参数汇总

查看：

```bash
python 05_geoschem_dataset.py --help
```

| 参数 | 作用 |
|---|---|
| `--index-csv` | 01 生成的样本索引 |
| `--data-dir` | 每日 NetCDF 根目录；省略时尝试读取 NPZ 记录 |
| `--normalization-npz` | 02 生成的训练归一化 NPZ |
| `--split` | train、val、test 或 all |
| `--input-mode` | m1、m2 或 m3 |
| `--target-kind` | delta、state 或 both |
| `--sample-stride` | 每隔多少个索引样本取一个 |
| `--max-samples` | 最多保留多少个样本 |
| `--max-open-files` | 每进程 NetCDF LRU 缓存上限 |
| `--missing-policy` | error 或 zero |
| `--input-clip` | 归一化输入对称裁剪阈值 |
| `--target-clip` | 归一化标签对称裁剪阈值 |
| `--batch-size` | 自检 DataLoader batch 大小 |
| `--num-workers` | 自检 DataLoader worker 数 |
| `--prefetch-factor` | 每个 worker 预取 batch 数 |
| `--pin-memory` | 启用 pinned memory |
| `--shuffle` | 自检时打乱样本 |
| `--benchmark-batches` | 实际读取多少个 batch |
| `--return-metadata` | 返回样本时间等信息 |
| `--return-raw-state` | 返回原始 X(t) |
| `--return-raw-target` | 返回原始 X(t+1) |
| `--no-validate-files` | 跳过全部引用文件存在性检查 |
| `--no-validate-schema` | 跳过首样本变量和网格结构检查 |
| `--summary-json` | 保存自检摘要 |
| `--seed` | DataLoader 随机种子 |
| `--verbose` | 输出详细日志 |

正式使用不建议关闭文件和 schema 检查，除非已经在同一数据版本上完成过严格验收，并且启动耗时确实成为问题。

# 05b/05c：GEOS-Chem NumPy Memmap 训练缓存

## 1. 目的

当前 `05_geoschem_dataset.py` 在每个训练 batch 中动态读取逐日 NetCDF：逐变量定位、HDF5/NetCDF 解压、堆叠、跨文件切换、归一化。该后端是权威数据源，适合质量控制和结果核验，但全年多 epoch 训练的 I/O 成本较高。

新增两个脚本：

- `05b_build_memmap_cache.py`：一次性把原始 NetCDF 转换为去重的 `.npy` 连续数组；
- `05c_memmap_dataset.py`：使用 `mmap_mode="r"` 按切片读取，并返回与 05 完全相同的 PyTorch 字典。

缓存不改变：

- 01 生成的 `t -> t+1` 样本配对；
- 02 生成的训练归一化统计；
- 变量顺序、单位和排放 `asinh` 变换；
- `target_delta = X(t+1)-X(t)` 定义；
- `float32` 模型输入和标签。

## 2. 缓存结构

推荐根目录：

```text
/home/jjxiong/GC_proxy_model/memmap_cache_m1/
├── train/
│   ├── manifest.json
│   ├── samples.csv
│   ├── refs_state.csv
│   ├── state.npy
│   ├── lev.npy
│   ├── lat.npy
│   └── lon.npy
├── val/
└── test/
```

M3 缓存还包含：

```text
met3d.npy
met2d.npy
emission3d.npy
emission2d.npy
```

`state.npy` 按唯一 `(NetCDF file, time_index)` 去重。相邻样本共享中间状态，因此不会为每个样本重复保存输入和目标状态。排放同样按唯一 HEMCO 引用去重，同一月排放不会逐小时重复保存。

## 3. 新的代码顺序

```text
01_build_sample_index.py
02_compute_normalization_stats.py
03_check_hourly_pairs.py
04_evaluate_persistence.py
05_geoschem_dataset.py
05b_build_memmap_cache.py       # 新增：一次性构建缓存
05c_memmap_dataset.py           # 新增：缓存 Dataset 与数值核验
06_model_rescnn.py
07_train_m1.py
08_train_m2_m3.py
09_rollout_evaluation.py
```

### 哪些代码仍需保留

- 01：必须保留。缓存映射完全依据样本索引。
- 02：必须保留。05c 仍使用训练集 normalization NPZ。
- 03：必须保留。它负责原始数据和时间链路质量控制。
- 04：必须保留。它是物理持续性基线，与缓存无冲突。
- 05：必须保留。它是权威 NetCDF 后端、05b 的读取基础和 05c 的数值对照。
- 06：不变。
- 07：不变，只切换 `--dataset-script` 和 `--data-dir`。
- 08/09：后续可用同样方式切换到 05c。

05b 只需在以下情况重新运行：原始 NetCDF、索引 CSV、normalization NPZ、变量集合或缓存格式发生变化。

## 4. 空间规划

在当前网格 `[18,47,91,144]`、float32 下，M1 状态缓存的近似规模为：

- train：约 270.6 GiB；
- val：约 30.7 GiB；
- test：约 59.5 GiB；
- 三个 split 合计约 361 GiB。

M3 train 缓存近似为 439 GiB，train+val+test 可能接近 0.6 TiB。实际值由 05b 的 `--dry-run` 计算，应以其输出为准。

如果当前只训练 M1，先构建 M1 缓存；后续进入 M2/M3 时，可建立另一套 `memmap_cache_m3`，不要覆盖已验证的 M1 缓存。

## 5. 第一步：空间预估，不写数据

```bash
conda activate DL
unset LD_LIBRARY_PATH
unset LD_PRELOAD

cd /home/jjxiong/GC_proxy_model/code

python -u 05b_build_memmap_cache.py \
  --dataset-script ./05_geoschem_dataset.py \
  --index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --data-dir /home/jjxiong/GC_proxy_model/ML_hourly_daily \
  --normalization-npz /home/jjxiong/GC_proxy_model/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split train \
  --input-mode m1 \
  --output-dir /home/jjxiong/GC_proxy_model/memmap_cache_m1/train \
  --dry-run
```

检查输出中的：

```text
预计缓存总大小
目标磁盘可用空间
state unique 数量
```

## 6. 第二步：先构建小缓存验证

先构建 168 个样本（约 7 天）：

```bash
python -u 05b_build_memmap_cache.py \
  --dataset-script ./05_geoschem_dataset.py \
  --index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --data-dir /home/jjxiong/GC_proxy_model/ML_hourly_daily \
  --normalization-npz /home/jjxiong/GC_proxy_model/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split train \
  --input-mode m1 \
  --max-samples 168 \
  --max-open-files 8 \
  --flush-every 8 \
  --log-interval 24 \
  --output-dir /home/jjxiong/GC_proxy_model/memmap_cache_test/train \
  --overwrite
```

## 7. 第三步：与 NetCDF 逐张量核验

```bash
python -u 05c_memmap_dataset.py \
  --index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --data-dir /home/jjxiong/GC_proxy_model/memmap_cache_test \
  --normalization-npz /home/jjxiong/GC_proxy_model/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split train \
  --input-mode m1 \
  --target-kind delta \
  --batch-size 4 \
  --num-workers 2 \
  --benchmark-batches 2 \
  --compare-netcdf-script ./05_geoschem_dataset.py \
  --netcdf-data-dir /home/jjxiong/GC_proxy_model/ML_hourly_daily \
  --compare-samples 100 \
  --compare-atol 1e-6
```

必须看到：

```text
数值一致性 : PASS
```

如果最大绝对差超过 `1e-6`，先不要正式训练。检查源 NetCDF 变量是否为 float64；必要时应扩展 05b 支持 float64 缓存，但磁盘占用会翻倍。

## 8. 第四步：构建完整 M1 train/val/test 缓存

### train

```bash
python -u 05b_build_memmap_cache.py \
  --dataset-script ./05_geoschem_dataset.py \
  --index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --data-dir /home/jjxiong/GC_proxy_model/ML_hourly_daily \
  --normalization-npz /home/jjxiong/GC_proxy_model/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split train \
  --input-mode m1 \
  --max-open-files 8 \
  --flush-every 8 \
  --log-interval 24 \
  --output-dir /home/jjxiong/GC_proxy_model/memmap_cache_m1/train \
  --overwrite
```

### val

```bash
python -u 05b_build_memmap_cache.py \
  --dataset-script ./05_geoschem_dataset.py \
  --index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_val.csv \
  --data-dir /home/jjxiong/GC_proxy_model/ML_hourly_daily \
  --normalization-npz /home/jjxiong/GC_proxy_model/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split val \
  --input-mode m1 \
  --max-open-files 8 \
  --flush-every 8 \
  --log-interval 24 \
  --output-dir /home/jjxiong/GC_proxy_model/memmap_cache_m1/val \
  --overwrite
```

### test

```bash
python -u 05b_build_memmap_cache.py \
  --dataset-script ./05_geoschem_dataset.py \
  --index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_test.csv \
  --data-dir /home/jjxiong/GC_proxy_model/ML_hourly_daily \
  --normalization-npz /home/jjxiong/GC_proxy_model/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --split test \
  --input-mode m1 \
  --max-open-files 8 \
  --flush-every 8 \
  --log-interval 24 \
  --output-dir /home/jjxiong/GC_proxy_model/memmap_cache_m1/test \
  --overwrite
```

训练 07 只需要 train 和 val；test 可以在 09 前再构建。

## 9. 使用缓存运行现有 07

先把你为顺序诊断临时改过的 07 恢复为：

```python
shuffle=True
```

当 `07_train_m1.py` 加载 `05c_memmap_dataset.py` 时，05c 会把训练端的 `shuffle=True` 解释为：

```text
随机打乱日期 + 日期内部逐小时顺序
```

即 day-block shuffle。验证端仍为顺序读取。

运行 100-step 缓存基准：

```bash
python -u 07_train_m1.py \
  --dataset-script ./05c_memmap_dataset.py \
  --train-index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --val-index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_val.csv \
  --data-dir /home/jjxiong/GC_proxy_model/memmap_cache_m1 \
  --normalization-npz /home/jjxiong/GC_proxy_model/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --output-dir /home/jjxiong/GC_proxy_model/outputs/m1_memmap_100step \
  --epochs 1 \
  --warmup-epochs 0 \
  --max-train-steps 100 \
  --max-val-steps 20 \
  --batch-size 4 \
  --val-batch-size 4 \
  --num-workers 2 \
  --val-num-workers 2 \
  --prefetch-factor 2 \
  --max-open-files 4 \
  --hidden-channels 32 \
  --num-blocks 6 \
  --loss huber \
  --amp \
  --allow-tf32 \
  --cudnn-benchmark \
  --log-interval 10 \
  --overwrite
```

`--max-open-files` 在 05c 后端中仅为兼容参数，不再控制 NetCDF 文件句柄。

对比此前 NetCDF 顺序读取约 `0.85 samples/s`。只有当 memmap 的长期吞吐有明确提升，才值得构建完整 M2/M3 缓存。

## 10. 可随时切回 NetCDF 后端

只需恢复：

```bash
--dataset-script ./05_geoschem_dataset.py
--data-dir /home/jjxiong/GC_proxy_model/ML_hourly_daily
```

模型、checkpoint、loss 和评价逻辑不变。因此 memmap 是可选的性能层，不是不可逆迁移。

## 11. M2/M3

如果决定一次构建完整 M3 缓存，把 05b 的参数改成：

```bash
--input-mode m3
--output-dir /home/jjxiong/GC_proxy_model/memmap_cache_m3/<split>
```

M3 缓存可以向下兼容 M1/M2；05c 在 `input_mode=m1` 时只打开 state，在 `input_mode=m2` 时只打开 state/met，在 `input_mode=m3` 时打开全部数组。

后续 `08_train_m2_m3.py` 应同样提供：

```bash
--dataset-script ./05c_memmap_dataset.py
--data-dir /home/jjxiong/GC_proxy_model/memmap_cache_m3
```

## 12. 已完成的代码级测试

05b/05c 已使用合成 NetCDF 执行：

- 同文件 `t -> t+1`；
- 跨日、跨文件 `t -> t+1`；
- state 去重；
- M1/M2/M3 全组缓存；
- HEMCO 排放去重；
- 多 worker DataLoader；
- NetCDF 与 memmap 的 state、target_delta、met3d、met2d、emission3d、emission2d 逐张量比较；
- 最大绝对差为 0；
- 现有 07 通过 `--dataset-script 05c_memmap_dataset.py` 完成前向、反向、验证和 checkpoint。

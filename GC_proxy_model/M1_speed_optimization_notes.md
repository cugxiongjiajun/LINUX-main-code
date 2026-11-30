# GEOS-Chem M1 训练提速检查与测试顺序

## 结论

当前流程尚未达到极致。主要瓶颈不在 01–04，而在 05c 的逐样本大数组处理、06 的全网格算子/布局复制，以及 07 每个 batch 的指标扫描与 CUDA 同步。

上传的最新版 `05c_memmap_dataset(2).py` 还存在初始化顺序错误：在创建 `self.normalization` 之前调用了 `_build_fast_norm_cache()`，且部分初始化代码被错误缩进进该方法。优化版已修复。

## 文件

- `05c_memmap_dataset_optimized.py`：修复初始化顺序；避免逐样本 pandas Series；使用单输出缓冲完成 z-score 和 delta 计算。
- `06_model_rescnn_optimized.py`：将逐层 1×1 Conv2d 改为数学等价的 1×1×1 Conv3d；将水平逐层 Conv2d 改为 `[1,k,k]` depthwise Conv3d；减少布局复制；RMSNorm 只执行一次 float32 转换。
- `07_train_m1_optimized.py`：指标在 GPU 累计并在 epoch 末同步；训练指标默认关闭；验证使用 inference mode；降低每 step 的同步次数。
- `benchmark_m1_pipeline.py`：分别测量 DataLoader、H2D、forward、完整训练步吞吐率。

## 测试顺序

不要一次同时替换所有文件。使用相同 100-step 设置逐项比较。

### A. 只替换 05c 和 07，保留原 06

```bash
python -u 07_train_m1_optimized.py \
  --dataset-script ./05c_memmap_dataset_optimized.py \
  --model-script ./06_model_rescnn.py \
  --train-index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --val-index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_val.csv \
  --data-dir /home/jjxiong/GC_proxy_model/memmap_cache_m1 \
  --normalization-npz /home/jjxiong/GC_proxy_model/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --output-dir /home/jjxiong/GC_proxy_model/outputs/m1_opt_loop_100step \
  --epochs 1 --warmup-epochs 0 \
  --max-train-steps 100 --max-val-steps 20 \
  --batch-size 4 --val-batch-size 4 \
  --num-workers 2 --val-num-workers 2 \
  --prefetch-factor 2 \
  --hidden-channels 32 --num-blocks 6 \
  --loss huber --amp --allow-tf32 --cudnn-benchmark \
  --train-metrics-every 0 --finite-check-interval 50 \
  --log-interval 10 --overwrite
```

### B. 再替换 06

把上面命令中的模型改为：

```bash
--model-script ./06_model_rescnn_optimized.py
```

该版本与原结构在数学上等价，但参数张量的卷积维度不同，旧 checkpoint 不能直接加载。应从头训练；当前 100-step checkpoint 可放弃。

### C. 测试 batch size

按顺序测试 `--batch-size 8`、`12`；验证 batch 可设为同值。观察显存峰值和 samples/s。A40 46 GB，而当前 batch 4 日志仅使用约 6.5 GB framebuffer，因此有明显测试空间，但实际峰值以 PyTorch 报告为准。

### D. 测试 DataLoader

固定 batch 后分别测试：

```text
num_workers/prefetch_factor = 1/2, 2/2, 4/1, 4/2
```

大 memmap 样本下 worker 不是越多越好；过多 worker 会争用内存带宽并扩大预取内存。

## 分阶段 benchmark

```bash
python -u benchmark_m1_pipeline.py \
  --dataset-script ./05c_memmap_dataset_optimized.py \
  --model-script ./06_model_rescnn_optimized.py \
  --train-index-csv /home/jjxiong/GC_proxy_model/ML_hourly_daily/sample_index_20190101_20191230_train.csv \
  --data-dir /home/jjxiong/GC_proxy_model/memmap_cache_m1 \
  --normalization-npz /home/jjxiong/GC_proxy_model/ML_hourly_daily/normalization/2019_Jan_Dec/normalization_stats_20190101_20191230_train.npz \
  --batch-size 4 --num-workers 2 --prefetch-factor 2 \
  --warmup-steps 5 --measure-steps 20 \
  --hidden-channels 32 --num-blocks 6 \
  --amp --allow-tf32 --cudnn-benchmark
```

重点比较：

- `DataLoader only` 很慢：05c/磁盘/CPU 归一化瓶颈。
- `DataLoader + H2D` 比 DataLoader 明显慢：PCIe/pin memory 瓶颈。
- `forward` 增量很大：06 算子瓶颈。
- `Full train, no metrics` 与原 07 差距很大：原训练指标和同步是主要开销。

## 建议的完整训练条件

完成以上 A/B/C/D 后，选择空闲 GPU，至少跑 3–5 个 epoch 再判断 loss。100 个 step 的单 batch loss 波动不能用于判定模型是否收敛；应观察 epoch 平均 train/val RMSE 和相对 persistence 的 skill。

import torch
import numpy as np

# 加载 .pt 文件
#checkpoint = torch.load('/home/jjxiong/transformer-test/GEOS-Transformer/GC-TF-v1/checkpoints/exp2/best_model_exp2_v19.pt', map_location='cpu')
checkpoint = torch.load('/data2/jjxiong/TF_GC_inputdata/train_var2/val_data_exp23.pt', map_location='cpu')
# 查看所有键（变量名）
print("所有变量名:")
for key in checkpoint.keys():
    print(f"- {key}")

# 查看每个变量的形状和类型
print("\n变量详细信息:")
for key, value in checkpoint.items():
    if torch.is_tensor(value):
        print(f"{key}: shape={value.shape}, dtype={value.dtype}")
    else:
        print(f"{key}: type={type(value)}")

data = checkpoint['lat'][:]
print(torch.max(data))
print(torch.min(data))
import numpy as np
import torch

def restore_target_shape(data):
    """
    将 (N, 23) 的 target 重新还原为原始 5D 结构 (days, 24, lon, lat, 23)
    data: 加载后的 train_data 或 val_data 字典
    """
    target = data["target"].cpu().numpy()  # (N,23)
    original_shape = data["original_shape"]  # (days, 24, lon, lat, 23)
    valid_mask = data["valid_mask"]  # (days*24*lon*lat,)

    # 创建一个 full NaN 的大矩阵
    restored = np.full(original_shape, np.nan, dtype=np.float32)

    # 写回有效位置
    restored.reshape(-1, original_shape[-1])[valid_mask] = target

    return restored
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
# 请确保这里引用的 v26 是你包含 LayerNorm 的那个最新版本
from model.ResidualPredictor_v26 import (
    ResidualPredictor_v2, 
    magnitude_weighted_loss,
    get_scheduler
)
import numpy as np
from tqdm import tqdm
import os
import copy
from sklearn.model_selection import KFold
import pandas as pd

# ==========================================
# 1. 空间交叉验证划分 (已修复 Flatten Bug)
# ==========================================
def create_pixel_aligned_cv_folds(data_dict, n_splits=5):
    """
    生成基于原生像素对齐的粗格子交叉验证索引。
    
    逻辑：
    1. 根据原生分辨率 (2.0 x 2.5)，将相邻的 2x2 个网格聚合为一个大的 Block。
       Block Size = 4.0度 (纬度) x 5.0度 (经度)。
    2. 提取所有唯一的 Block。
    3. 对 Block 进行随机 K-Fold 切分 (而不是对样本切分)。
    4. 将样本映射回对应的 Fold。
    
    返回：
    yield (train_idx, val_idx) 的生成器
    """
    
    # 1. 提取经纬度
    # 确保压扁为 1D 数组
    lat = data_dict['lat'].numpy().flatten()
    lon = data_dict['lon'].numpy().flatten()
    
    print(f"🌍 Generating {n_splits}-Fold Pixel-Aligned Spatial Blocks...")
    
    # ================= 配置参数 =================
    # 原生分辨率
    RES_LAT = 2.0
    RES_LON = 2.5
    
    # 聚合因子：2x2 个原生格子 = 1 个验证集 Block
    # 这样 Block 大小约为 400km x 500km，足以阻断大部分空间相关性
    BLOCK_FACTOR = 2 
    
    BLOCK_SIZE_LAT = RES_LAT * BLOCK_FACTOR # 4.0
    BLOCK_SIZE_LON = RES_LON * BLOCK_FACTOR # 5.0
    
    print(f"   Native Res: {RES_LAT}x{RES_LON}° -> Block Size: {BLOCK_SIZE_LAT}x{BLOCK_SIZE_LON}°")
    
    # ================= 2. 计算 Block 索引 =================
    # 向下取整，保证原生像素不会被切分到两个 Block 里
    lat_block_idx = np.floor(lat / BLOCK_SIZE_LAT).astype(int)
    lon_block_idx = np.floor(lon / BLOCK_SIZE_LON).astype(int)
    
    # 使用 Pandas 高效处理分组
    df = pd.DataFrame({
        'lat_block': lat_block_idx, 
        'lon_block': lon_block_idx,
        'original_index': np.arange(len(lat))
    })
    
    # ================= 3. 对 Block 进行 K-Fold =================
    # 提取唯一的 Block (去重)
    unique_blocks = df[['lat_block', 'lon_block']].drop_duplicates().reset_index(drop=True)
    n_blocks = len(unique_blocks)
    print(f"   Total Unique Blocks: {n_blocks}")
    
    # 初始化 KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # 这里的 split 是对 unique_blocks 进行切分
    for fold, (train_block_indices, val_block_indices) in enumerate(kf.split(unique_blocks)):
        
        # 获取当前折 验证集 所包含的 block (lat, lon) 组合
        # 使用 set 提高查找速度
        # val_block_indices 是 unique_blocks 的行号
        val_blocks_df = unique_blocks.iloc[val_block_indices]
        
        # 创建一个复合键用于快速匹配
        # 将 lat_block 和 lon_block 组合成字符串或元组
        val_keys = set(zip(val_blocks_df['lat_block'], val_blocks_df['lon_block']))
        
        # ================= 4. 映射回原始样本 =================
        # 判断原始数据的每一行是否属于验证集的 Block
        # 使用 apply + lookup (稍微慢一点但逻辑清晰) 或者 merge (更快)
        
        # 更快的方法：Merge
        # 给 unique_blocks 打上标记：是验证集=True
        unique_blocks['is_val'] = False
        unique_blocks.loc[val_block_indices, 'is_val'] = True
        
        # 将标记合并回原始 df
        # 注意：我们需要保留原始顺序，merge 可能会乱序，所以要小心
        merged_df = df.merge(unique_blocks, on=['lat_block', 'lon_block'], how='left')
        
        # 获取掩码
        is_val_mask = merged_df['is_val'].values
        
        train_idx = np.where(~is_val_mask)[0]
        val_idx = np.where(is_val_mask)[0]
        
        yield fold, train_idx, val_idx

# ==========================================
# 2. 数据集类 (已包含 Mask 修复)
# ==========================================
class GEOSDataset(Dataset):
    def __init__(self, data_dict, indices=None):
        super().__init__()
        self.data = data_dict
        self.indices = indices if indices is not None else np.arange(len(data_dict["x_profile"]))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        
        # 1. 获取原始 profile
        raw_profile = self.data["x_profile"][actual_idx]
        
        # 2. 生成 Mask
        is_nan = torch.isnan(raw_profile).any(dim=-1) 
        padding_mask = (~is_nan).float() 
        
        # 3. 填充 NaN 为 0.0
        clean_profile = torch.nan_to_num(raw_profile, nan=0.0)

        # 4. 获取其他数据
        required_keys = [
            "x_global", "target", "mask",
            "height_value", "height_id", "lat", "lon", 
            "daynight", "month"
        ]
        
        item = {k: self.data[k][actual_idx] for k in required_keys}
        
        # 手动加入处理后的数据
        item["x_profile"] = clean_profile
        item["padding_mask"] = padding_mask
        
        return item

# ==========================================
# 3. 归一化计算
# ==========================================
def compute_normalization_stats(dataset):
    all_targets = []
    # 抽样计算以加快速度 (如果是大数据集)
    # 这里为了准确性还是跑全量，反正数据量不大
    sample_indices = np.random.choice(len(dataset), min(len(dataset), 10000), replace=False)
    
    for i in sample_indices:
        sample = dataset[i]
        target = sample["target"]
        mask = sample["mask"]
        valid_mask = mask > 0
        if valid_mask.any():
            all_targets.append(target[valid_mask])
    
    if all_targets:
        all_targets = torch.cat(all_targets)
        mean_val = all_targets.mean().item()
        std_val = all_targets.std().item()
    else:
        mean_val = 0.0
        std_val = 1.0
        
    return mean_val, std_val

# ==========================================
# 4. 训练与验证函数
# ==========================================
def train_one_epoch(model, dataloader, optimizer, device, mean, std, scheduler=None, clip_norm=2):
    model.train()
    total_loss = 0.0
    all_pred, all_target, all_mask = [], [], []
    
    for batch in tqdm(dataloader, desc="Training", leave=False):
        x_profile = batch["x_profile"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        x_global = batch["x_global"].to(device)
        target = batch["target"].to(device)
        mask = batch["mask"].to(device)
        height_value = batch["height_value"].to(device)
        height_id = batch["height_id"].to(device)
        lat = batch["lat"].to(device)
        lon = batch["lon"].to(device)
        daynight = batch["daynight"].to(device)
        month = batch["month"].to(device)

        optimizer.zero_grad()
        pred, _ = model(x_profile, x_global,
                        height_value, height_id, lat, lon, daynight, month, mask=padding_mask)
        
        loss = magnitude_weighted_loss(pred, target, mask)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        if scheduler: scheduler.step()
        total_loss += loss.item()

        # Detach to save memory
        all_pred.append(pred.detach().cpu())
        all_target.append(target.detach().cpu())
        all_mask.append(mask.detach().cpu())

    all_pred = torch.cat(all_pred)
    all_target = torch.cat(all_target)
    all_mask = torch.cat(all_mask)

    # Flatten logic
    all_pred_flat = all_pred.flatten()
    all_target_flat = all_target.flatten()
    all_mask_flat = all_mask.flatten()

    valid_mask = (~torch.isnan(all_target_flat)) & (~torch.isnan(all_pred_flat)) & (all_mask_flat > 0)
    pred_valid = all_pred_flat[valid_mask]
    target_valid = all_target_flat[valid_mask]

    RMSE = torch.sqrt(((pred_valid - target_valid) ** 2).mean()).item()
    
    # 防止空数据报错
    if len(pred_valid) > 1:
        R = np.corrcoef(pred_valid.numpy(), target_valid.numpy())[0, 1]
    else:
        R = 0.0
    
    return total_loss / len(dataloader), RMSE, R

@torch.no_grad()
def validate(model, dataloader, device, mean, std):
    model.eval()
    total_loss = 0.0
    all_pred, all_target, all_mask = [], [], []
    
    for batch in tqdm(dataloader, desc="Validation", leave=False):
        x_profile = batch["x_profile"].to(device)
        padding_mask = batch["padding_mask"].to(device) # 🔥 Validate 也要 mask
        x_global = batch["x_global"].to(device)
        target = batch["target"].to(device) 
        mask = batch["mask"].to(device)
        height_value = batch["height_value"].to(device)
        height_id = batch["height_id"].to(device)
        lat = batch["lat"].to(device)
        lon = batch["lon"].to(device)
        daynight = batch["daynight"].to(device)
        month = batch["month"].to(device)

        pred, _ = model(x_profile, x_global,
                        height_value, height_id, lat, lon, daynight, month, mask=padding_mask)
        loss = magnitude_weighted_loss(pred, target, mask)
        total_loss += loss.item()

        all_pred.append(pred.detach().cpu())
        all_target.append(target.detach().cpu())
        all_mask.append(mask.detach().cpu())

    all_pred = torch.cat(all_pred)
    all_target = torch.cat(all_target)
    all_mask = torch.cat(all_mask)

    valid_mask = (~torch.isnan(all_target)) & (~torch.isnan(all_pred)) & (all_mask > 0)
    pred_valid = all_pred[valid_mask]
    target_valid = all_target[valid_mask]

    RMSE = torch.sqrt(((pred_valid - target_valid) ** 2).mean()).item()
    if len(pred_valid) > 1:
        R = np.corrcoef(pred_valid.numpy(), target_valid.numpy())[0, 1]
    else:
        R = 0.0

    return total_loss / len(dataloader), RMSE, R

def plot_loss_curves(train_losses, val_losses, fold, save_dir):
    """绘制训练和验证损失曲线 (支持动态保存)"""
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Training and Validation Loss (Fold {fold+1})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # 动态生成文件名，例如 loss_curve_fold0.png
    save_path = os.path.join(save_dir, f'loss_curve_v28_fold{fold}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close() # 关闭画布，防止内存泄露
    print(f"   📈 Loss curve saved to {save_path}")

# ==========================================
# 5. 主函数 (5-Fold CV)
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 128
    LR = 1e-4
    EPOCHS = 200 # 配合早停
    WARMUP_STEPS = 2000
    
    # 基础路径
    BASE_MODEL_DIR = "/home/jjxiong/transformer-test/GEOS-Transformer/GC-TF-v1/checkpoints/exp23_cv"
    os.makedirs(BASE_MODEL_DIR, exist_ok=True)

    print("📦 Loading data...")
    full_train_data = torch.load("/home/jjxiong/transformer-test/GEOS-Transformer/GC-TF-v1/data/exp23/train_data_exp23.pt")
    
    F_profile = full_train_data["x_profile"].shape[-1]
    F_global = full_train_data["x_global"].shape[-1]
    num_layers = full_train_data["x_profile"].shape[1]
    
    # 获取 CV 生成器
    n_folds = 5
    folds = create_pixel_aligned_cv_folds(full_train_data, n_splits=n_folds)
    
    cv_results = []

    for fold, train_idx, val_idx in folds:
        print(f"\n========================================")
        print(f"🔄 Starting Fold {fold+1}/{n_folds}")
        print(f"   Train samples: {len(train_idx)} | Val samples: {len(val_idx)}")
        print(f"========================================")

        train_losses, val_losses = [], [] # 列表初始化
        
        # 1. 构建 Dataset
        train_dataset = GEOSDataset(full_train_data, train_idx)
        val_dataset = GEOSDataset(full_train_data, val_idx)
        
        # 2. 归一化参数 (每折单独计算，防止泄露)
        mean_val, std_val = compute_normalization_stats(train_dataset)
        mean = torch.tensor(mean_val, dtype=torch.float32, device=device)
        std = torch.tensor(std_val, dtype=torch.float32, device=device)
        print(f"   Normalization: Mean={mean_val:.4f}, Std={std_val:.4f}")
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
        
        # 3. 初始化模型 (增加正则化)
        model = ResidualPredictor_v2(
            F_profile=F_profile, 
            F_global=F_global, 
            num_layers=num_layers,
            d_model=128, num_heads=8, d_ff=512, dropout=0.3 # Dropout 0.3
        ).to(device)
        
        # Weight Decay 1e-3
        optimizer = AdamW(model.parameters(), lr=LR, weight_decay=1e-3) 
        scheduler = get_scheduler(optimizer, warmup_steps=WARMUP_STEPS, total_steps=EPOCHS * len(train_loader))
        
        # 4. 训练
        best_val_loss = float('inf')
        best_metrics = {'rmse': 0, 'r': 0}
        patience = 40
        counter = 0
        
        fold_save_path = os.path.join(BASE_MODEL_DIR, f"best_model_v28_2019exp23_fold{fold}.pt")
        
        for epoch in range(EPOCHS):
            t_loss, t_rmse, t_r = train_one_epoch(model, train_loader, optimizer, device, mean, std, scheduler)
            v_loss, v_rmse, v_r = validate(model, val_loader, device, mean, std)
            
            # 记录历史
            train_losses.append(t_loss)
            val_losses.append(v_loss)

            print(f"   Ep {epoch+1}: T_Loss {t_loss:.5f} | T_R {t_r:.4f} | T_RMSE {t_rmse:.4f} | V_Loss {v_loss:.5f} | V_R {v_r:.4f} | V_RMSE {v_rmse:.4f} ")
            
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_metrics = {'rmse': v_rmse, 'r': v_r}
                torch.save(model.state_dict(), fold_save_path)
                print(f"     ✅ Saved (V_Loss {v_loss:.5f}) | T_R {t_r:.4f} | T_RMSE {t_rmse:.4f} | V_R {v_r:.4f} | V_RMSE {v_rmse:.4f}")
                counter = 0
            else:
                counter += 1
                
            if counter >= patience:
                print(f"   🛑 Early stopping at epoch {epoch+1}")
                break
        
        print(f"🎉 Fold {fold+1} Best: RMSE={best_metrics['rmse']:.4f}, R={best_metrics['r']:.4f}")
        cv_results.append({'fold': fold, 'rmse': best_metrics['rmse'], 'r': best_metrics['r']})
        
        # 🔥🔥🔥 新增：调用画图函数 🔥🔥🔥
        # BASE_MODEL_DIR 是你用来存模型的地方，图片也存这里方便找
        # 或者你可以专门定义一个 IMG_DIR
        plot_loss_curves(train_losses, val_losses, fold, BASE_MODEL_DIR)

        # 清理
        del model, optimizer, train_loader, val_loader
        torch.cuda.empty_cache()

    # 5. 总结
    print("\n🏆 Cross-Validation Results:")
    avg_rmse = np.mean([res['rmse'] for res in cv_results])
    avg_r = np.mean([res['r'] for res in cv_results])
    
    for res in cv_results:
        print(f"Fold {res['fold']+1}: RMSE={res['rmse']:.4f}, R={res['r']:.4f}")
    
    print(f"🔥 Average RMSE: {avg_rmse:.4f}")
    print(f"🔥 Average R: {avg_r:.4f}")

if __name__ == "__main__":
    main()
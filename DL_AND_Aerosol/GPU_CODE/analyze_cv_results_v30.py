import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import matplotlib.colors as colors
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import os
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# 引入你的模型和划分函数
from ResidualPredictor_v26 import ResidualPredictor_v2
# 假设你把新的划分函数放在了 utils.py 或者直接复制过来
# 这里为了独立运行，我再次贴一下关键的划分函数，确保一致性

plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 16
})

# ================= 配置区 =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "/data2/jjxiong/"
DATA_PATH = f"{BASE_DIR}/TF_GC_inputdata/train_var4/train_data_exp41.pt"
MODEL_DIR = f"{BASE_DIR}/TF_GC_outputdata/exp41_cv"  # 你的模型保存路径
SAVE_DIR = f"/home/jjxiong/figure/DL/exp41_cv/analysiz"
os.makedirs(SAVE_DIR, exist_ok=True)

# 你的划分参数 (必须与训练时完全一致)
N_SPLITS = 5
BLOCK_FACTOR_LAT = 2 
BLOCK_FACTOR_LON = 2
RES_LAT = 2.0
RES_LON = 2.5
BLOCK_SIZE_LAT = RES_LAT * BLOCK_FACTOR_LAT
BLOCK_SIZE_LON = RES_LON * BLOCK_FACTOR_LON

# ================= 辅助类与函数 =================
class GEOSDataset(Dataset):
    def __init__(self, data_dict, indices=None):
        self.data = data_dict
        self.indices = indices if indices is not None else np.arange(len(data_dict["x_profile"]))
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        raw_profile = self.data["x_profile"][actual_idx]
        is_nan = torch.isnan(raw_profile).any(dim=-1)
        padding_mask = (~is_nan).float()
        clean_profile = torch.nan_to_num(raw_profile, nan=0.0)
        
        required_keys = ["x_global", "target", "height_value", "height_id", "lat", "lon", "daynight", "month"]
        item = {k: self.data[k][actual_idx] for k in required_keys}
        item["x_profile"] = clean_profile
        item["padding_mask"] = padding_mask
        return item

def calc_metrics(pred, target):
    mse = mean_squared_error(target, pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(target, pred)
    # R: correlation coefficient
    r = np.corrcoef(pred.flatten(), target.flatten())[0, 1]
    return r, rmse, mae

def plot_density_scatter(pred, target, title, save_path, inputdata_type, xlim=(-1.5, 1.5), ylim=(-1.5, 1.5)):
    """绘制高颜值的密度散点图"""
    print(f"🎨 Plotting density scatter for {title}...")
    
    # 1. 计算密度 (Gaussian KDE)
    # 为了速度，如果点太多，可以先降采样画密度，或者用 mpl-scatter-density
    # 这里用简单的 histogram2d 做伪密度，速度快
    
    target_valid = target
    prediction_valid = pred

    #计算指标标在图上
    r_value, rmse, mae = calc_metrics(pred, target)
    stats_text = f"R = {r_value:.3f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}\nN = {len(target_valid)}"
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 方法1: 使用hist2d创建密度散点图（推荐）
    # 计算二维直方图
    h, xedges, yedges, img = ax.hist2d(target_valid, prediction_valid, 
                                      bins=100,  # 调整bins数量控制精度
                                      range=[xlim, ylim],
                                      cmap='rainbow',
                                      norm=colors.LogNorm(vmin=1, vmax=1e6),  # 使用对数标准化
                                      alpha=0.9)
    
    # 添加颜色条
    cbar = plt.colorbar(img, ax=ax, label='Point Density')
    cbar.set_label('Number of Points', fontsize=16, fontweight='bold')
    # 设置坐标轴范围
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    
    # 添加对角线 (y = x)
    ax.plot([xlim[0], xlim[1]], [xlim[0], xlim[1]], 
            'k--', linewidth=2, alpha=0.7, label='1:1 Line')
    
    # 计算并添加线性回归线（使用全部有效数据）
    slope, intercept, r_val, p_val, std_err = stats.linregress(target_valid, prediction_valid)
    regression_line = slope * np.array(xlim) + intercept
    ax.plot(xlim, regression_line, 
            'r-', linewidth=2, alpha=0.8, label=f'Regression Line (slope={slope:.3f})')
    
    # 设置坐标轴标签
    ax.set_xlabel('Observed', fontsize=18, fontweight='bold')
    ax.set_ylabel('Estimated', fontsize=18, fontweight='bold')
    
    # 设置标题
    ax.set_title(f'CV-{inputdata_type}-exp41-v30', 
                 fontsize=20, fontweight='bold', pad=20)
    
    # 在左上角添加统计信息框
    stats_text = f'R = {r_value:.4f}\nMAE = {mae:.4f}\nRMSE = {rmse:.4f}\nN = {len(target_valid):,}'
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
            fontsize=16, 
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, 
                     edgecolor='gray', linewidth=1),
            fontfamily='monospace')  # 使用等宽字体使数字对齐
    
    # 添加图例
    ax.legend(loc='lower right', fontsize=14, framealpha=0.8)
    
    # 设置网格
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # 调整布局
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

# ================= 主分析逻辑 =================
def analyze_cv():
    print("📦 Loading data...")
    full_data = torch.load(DATA_PATH)
    
    # 获取维度
    F_profile = full_data["x_profile"].shape[-1]
    F_global = full_data["x_global"].shape[-1]
    num_layers = full_data["x_profile"].shape[1]
    
    # 需要粘贴那个函数，或者 import
    # folds = create_pixel_aligned_cv_folds(full_data, n_splits=N_SPLITS)
    # ⚠️ 占位：假设你已经把划分函数放在这里了
    from train_v30_2017 import create_pixel_aligned_cv_folds 
    folds = create_pixel_aligned_cv_folds(full_data, n_splits=N_SPLITS)
    
    # 用于存储所有验证集的结果 (Stitched)
    all_val_preds = []
    all_val_targets = []

    all_train_preds = []
    all_train_targets = []

    for fold, train_idx, val_idx in folds:
        print(f"\n🔍 Analyzing Fold {fold+1}/{N_SPLITS}...")
        
        # 1. 准备数据
        val_dataset = GEOSDataset(full_data, val_idx)
        val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)

        train_sample_idx = np.random.choice(train_idx, size=int(len(train_idx)*1), replace=False)
        train_dataset = GEOSDataset(full_data, train_sample_idx)
        train_loader = DataLoader(train_dataset, batch_size=512, shuffle=False)


        
        # 2. 加载模型
        model_path = f"{MODEL_DIR}/best_model_v30_2017exp41_fold{fold}.pt"
        if not os.path.exists(model_path):
            print(f"❌ Model not found: {model_path}, skipping...")
            continue
            
        model = ResidualPredictor_v2(
            F_profile=F_profile, F_global=F_global, num_layers=num_layers,
            d_model=128, num_heads=8, d_ff=512, dropout=0.0 # 推理时 Dropout=0
        ).to(DEVICE)
        
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        
        # 3. 推理 (写一个通用函数)
        def run_inference(loader):
            preds, targets = [], []
            with torch.no_grad():
                for batch in tqdm(loader, leave=False):
                    x_profile = batch["x_profile"].to(DEVICE)
                    padding_mask = batch["padding_mask"].to(DEVICE)
                    x_global = batch["x_global"].to(DEVICE)
                    target = batch["target"].to(DEVICE)
                    height_value = batch["height_value"].to(DEVICE)
                    height_id = batch["height_id"].to(DEVICE)
                    lat = batch["lat"].to(DEVICE)
                    lon = batch["lon"].to(DEVICE)
                    daynight = batch["daynight"].to(DEVICE)
                    month = batch["month"].to(DEVICE)
                    
                    pred, _ = model(x_profile, x_global, height_value, height_id, 
                                    lat, lon, daynight, month, mask=padding_mask)
                    
                    p = pred.cpu().numpy().flatten()
                    t = target.cpu().numpy().flatten()
                    
                    valid_mask = ~np.isnan(t)
                    preds.append(p[valid_mask])
                    targets.append(t[valid_mask])
            return np.concatenate(preds), np.concatenate(targets)

        # 🔥 分别跑 Train 和 Val
        print("   -> Inferencing Validation Set...")
        fold_val_p, fold_val_t = run_inference(val_loader)
        
        print("   -> Inferencing Training Set (Sampled)...")
        fold_train_p, fold_train_t = run_inference(train_loader)
        
        # 存入列表
        all_val_preds.append(fold_val_p)
        all_val_targets.append(fold_val_t)
        
        all_train_preds.append(fold_train_p)
        all_train_targets.append(fold_train_t)

        # 计算指标
        r_val, rmse_val, mae_val = calc_metrics(fold_val_p, fold_val_t)
        r_train, rmse_train, mae_train = calc_metrics(fold_train_p, fold_train_t)
        
        print(f"   Fold {fold+1}: Val R={r_val:.3f} | Train R={r_train:.3f}")
        

    # ================= 汇总绘图 =================
    print("\n🏆 Plotting Final Results...")
    
    # 拼接
    final_val_p = np.concatenate(all_val_preds)
    final_val_t = np.concatenate(all_val_targets)
    
    final_train_p = np.concatenate(all_train_preds)
    final_train_t = np.concatenate(all_train_targets)
    
    # 绘图 1: 验证集 (Stitched)
    plot_density_scatter(
        final_val_p, final_val_t, 
        title=f"Validation Performance (Stitched 5-Fold)\nSpatial Blocking Strategy", 
        save_path=f"{SAVE_DIR}/scatter_val_stitched_v30.png", 
        inputdata_type = 'val',
    )
    
    # 绘图 2: 训练集 (Stitched Sampled)
    plot_density_scatter(
        final_train_p, final_train_t, 
        title=f"Training Performance (Stitched Sampled)\n(Check for Overfitting)", 
        save_path=f"{SAVE_DIR}/scatter_train_stitched_v30.png",
        inputdata_type = 'train'
    )

if __name__ == "__main__":
    analyze_cv()
import torch
import torch.nn as nn
import shap
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
# 确保路径正确
sys.path.append("/home/jjxiong/transformer-test/GEOS-Transformer/GC-TF-v1/")
from ResidualPredictor_v26 import ResidualPredictor_v2
from train_v28_2019 import GEOSDataset  # 确保能导入你的 Dataset 类

# -----------------------------------------------------------------------------
# 1. 保持你的 Wrapper 不变
# -----------------------------------------------------------------------------
class PhysicalFeatureSHAPWrapper(torch.nn.Module):
    def __init__(self, original_model, context_data, target_layer_idx=None):
        super().__init__()
        self.model = original_model
        self.target_layer_idx = target_layer_idx
        for key, tensor in context_data.items():
            self.register_buffer(key, tensor)

    def forward(self, x_profile, x_global):
        current_bs = x_profile.shape[0]
        def expand_tensor(t, batch_size):
            if t.shape[0] == 1:
                shape = [batch_size] + list(t.shape[1:])
                return t.expand(*shape)
            return t

        h_val = expand_tensor(self.height_value, current_bs)
        h_id = expand_tensor(self.height_id, current_bs)
        lat = expand_tensor(self.lat, current_bs)
        lon = expand_tensor(self.lon, current_bs)
        dn = expand_tensor(self.daynight, current_bs)
        mon = expand_tensor(self.month, current_bs)
        msk = expand_tensor(self.padding_mask, current_bs)

        pred, _ = self.model(
            x_profile, x_global, h_val, h_id, lat, lon, dn, mon, mask=msk
        )
        
        if self.target_layer_idx is not None:
            return pred[:, self.target_layer_idx].unsqueeze(-1)
        else:
            masked_pred = pred * msk
            valid_counts = msk.sum(dim=1) + 1e-6
            mean_pred = masked_pred.sum(dim=1) / valid_counts
            return mean_pred.unsqueeze(-1)

# -----------------------------------------------------------------------------
# 2. 新增：专门针对异常区域的筛选函数
# -----------------------------------------------------------------------------
def select_anomaly_region_samples(dataset, year=2019, month=1, lat_box=[22, 32], lon_box=[105, 115], n_max=50):
    """
    筛选特定时空的样本。
    注意：为了计算速度，DeepExplainer 最多只取 n_max 个样本，否则显存会爆。
    """
    print(f"🔍 Filtering samples for {year}-{month}, Box: Lat{lat_box} Lon{lon_box}...")
    
    candidates = []
    
    # 遍历数据集寻找符合条件的索引
    # 注意：这需要你的 dataset 里的 lat/lon 是未归一化的，或者你知道归一化前的范围
    # 这里假设 dataset 返回的 lat/lon 已经是 tensor，且可能是归一化过的。
    # 为了保险，我们直接用 dataset 里的原始值判断（如果是归一化过的，需要你反归一化，或者根据索引判断）
    
    # 假设 dataset.data_dict 里存了 meta 信息，或者我们可以遍历 dataset
    # 这种遍历比较慢，如果 dataset 很大，建议优化
    total_len = len(dataset)
    indices = np.random.choice(total_len, min(10000, total_len), replace=False) # 随机抽样检查，避免遍历全量太慢
    
    valid_indices = []
    
    for idx in indices:
        item = dataset[idx]
        
        # 获取该样本的经纬度和时间
        # 注意：这里的取值逻辑取决于你的数据预处理是如何存的
        # 假设 item['month'] 是 1-12 的整数 (或 tensor)
        # 假设 item['lat'] 是实际纬度 (或 tensor)
        
        # 转换 tensor 到数值
        i_mon = item['month'].item() if isinstance(item['month'], torch.Tensor) else item['month']
        
        # 你的代码里 lat/lon 是 (1,) 的 tensor
        i_lat = item['lat'].item() 
        i_lon = item['lon'].item()
        
        # 简单的时间筛选 (注意：如果你的month是归一化的，这里要改)
        # 这里假设 month 是 1.0, 2.0... 或者 0-11
        if int(i_mon) != month: 
            continue
            
        # 空间筛选
        if (lat_box[0] <= i_lat <= lat_box[1]) and (lon_box[0] <= i_lon <= lon_box[1]):
            valid_indices.append(idx)
            
        if len(valid_indices) >= n_max:
            break
    
    print(f"✅ Found {len(valid_indices)} samples in the anomaly region.")
    return valid_indices

# -----------------------------------------------------------------------------
# 3. 改进绘图：增加 Dependence Plot (关键！)
# -----------------------------------------------------------------------------
def plot_shap_dependence(shap_vals, feature_vals, feature_name, save_path):
    """
    绘制 SHAP Dependence Plot: x轴是特征值，y轴是SHAP值
    这能直接展示模型是否“过度依赖”该特征
    """
    plt.figure(figsize=(8, 6))
    plt.scatter(feature_vals, shap_vals, alpha=0.6, c=feature_vals, cmap='viridis')
    plt.xlabel(f"Feature Value: {feature_name}")
    plt.ylabel(f"SHAP Value for {feature_name}")
    plt.title(f"Dependence Plot: {feature_name}\n(Higher slope = Stronger reliance)")
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.colorbar(label='Feature Value')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_aggregated_importance(avg_shap, feature_names, title, save_path, top_k=15):
    """绘制聚合后的特征重要性条形图"""
    # === 修正：强制展平为一维，防止出现 (N, 1) 导致的绘图报错 ===
    if avg_shap.ndim > 1:
        avg_shap = avg_shap.flatten()
        
    indices = np.argsort(np.abs(avg_shap))[-top_k:]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), avg_shap[indices], color='#FF6B6B') 
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel("Average |SHAP Value| (Contribution Magnitude)")
    plt.title(title)
    plt.grid(True, axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

# -----------------------------------------------------------------------------
# 4. 主程序
# -----------------------------------------------------------------------------
def main_anomaly_analysis():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Device: {DEVICE}")
    
    # === 配置路径 ===
    DATA_PATH = "/home/jjxiong/transformer-test/GEOS-Transformer/GC-TF-v1/data/exp23/train_data_exp23.pt"
    MODEL_PATH = "/home/jjxiong/transformer-test/GEOS-Transformer/GC-TF-v1/checkpoints/exp23_cv/best_model_v28_2019exp23_fold0.pt"
    SAVE_DIR = "/home/jjxiong/figure/DL/exp23_cv/SHAP_Anomaly_Jan2019"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # === 加载数据与模型 ===
    print("📦 Loading Data...")
    full_data_dict = torch.load(DATA_PATH)
    dataset = GEOSDataset(full_data_dict)

    print("🤖 Loading Model...")
    model = ResidualPredictor_v2(
        F_profile=89, F_global=48, num_layers=23, 
        d_model=128, num_heads=8, d_ff=512, dropout=0.0
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # === 步骤 1: 筛选 2019年1月 华南异常区的样本 ===
    # 假设你的 lat/lon 已经在 dataset 里是正确的数值
    # 如果你的 lat/lon 被归一化了，请在这里手动调整 lat_box 的范围到 [0, 1] 或对应区间
    anomaly_indices = select_anomaly_region_samples(
        dataset, 
        year=2019, 
        month=1, 
        lat_box=[22, 32],  # 华南/华东
        lon_box=[105, 115], 
        n_max=50 # 选取50个点做平均即可，太多显存不够
    )
    
    if len(anomaly_indices) == 0:
        print("❌ No samples found in the anomaly region! Check your lat/lon/month filtering logic.")
        return

    # === 步骤 2: 准备背景数据 (Background) ===
    # 背景数据应该代表“正常情况”，所以我们从全量数据里随机抽 100 个
    print("🌍 Preparing Background Data...")
    bg_indices = np.random.choice(len(dataset), 100, replace=False)
    bg_x_profile = []
    bg_x_global = []
    for idx in bg_indices:
        item = dataset[idx]
        bg_x_profile.append(torch.nan_to_num(item['x_profile'], nan=0.0))
        bg_x_global.append(item['x_global'])
    
    background_inputs = [
        torch.stack(bg_x_profile).to(DEVICE),
        torch.stack(bg_x_global).to(DEVICE)
    ]

    # === 步骤 3: 批量计算 SHAP ===
    print(f"⚡ Calculating SHAP for {len(anomaly_indices)} anomaly samples...")
    
    # 用于存储所有样本的 SHAP 值和特征值
    all_shap_prof = []
    all_feat_prof = []
    
    # 这里定义特征名 (89个，请确保顺序正确，这里仅列出示例，你需要用你完整列表)
    # 注意：你的代码里写的是 88 个名字，但模型是 89 维？通常最后一维是 GC Target？
    # 请核对：ResidualPredictor_v2 的 input feature 维度。
    # 假设最后一维是 GEOS-Chem 模拟值，名字叫 'GEOS-Chem_EC'
    
    feature_names_prof = [
        'CLOUD', 'OPTDEPTH', 'QI', 'QL', 'TAUCLI', 'TAUCLW', 'DTRAIN', 'OMEGA', 
        'RH', 'U', 'V', 'DQRCU', 'DQRLSAN', 'REEVAPCN', 'REEVAPLS', 'CMFMC', 'PFICU',
        'PFILSAN', 'PFLCU', 'PFLLSAN', 'PV', 'QV', 'T',
        'AerMassSO4', 'AerMassBC', 'AerMassPOA', 'AerMassOPOA', 'AerMassNIT', 
        'AerMassNH4', 'AerMassSAL', 'AerMassLVOCOA', 'AerMassSOAIE', 'AerMassSOAGX', 
        'AerMassHMS', 'TotalOA', 'PM25', 'PM10', 
        'AerSurfAreaHyg_SO4', 'AerSurfAreaHyg_OCPI', 'AerSurfAreaHyg_BCPI', 'AerSurfAreaHyg_SALA',
        'AerHygroscopicGrowth_SO4', 'AerHygroscopicGrowth_OCPI', 'AerHygroscopicGrowth_SALA',
        'AODHyg532nm_SO4', 'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODHyg532nm_SALA', 'AODDust',
        'Chem_WetAeroRadiSULF', 'Chem_WetAeroRadiOC', 'Chem_WetAeroRadiBC',
        'Chem_WetAeroAreaSULF', 'Chem_WetAeroAreaOC', 'Chem_WetAeroAreaBC',
        'Chem_AeroRadiSULF', 'Chem_AeroRadiOC', 'Chem_AeroRadiBC', 'Chem_AeroRadiMDUST1',
        'Chem_AeroAreaSULF', 'Chem_AeroAreaOC', 'Chem_AeroAreaBC', 'Chem_AeroAreaMDUST1',
        'SpeciesConc_SO2', 'SpeciesConc_H2O2', 'SpeciesConc_O3', 'SpeciesConc_NO', 'SpeciesConc_NO2',
        'SpeciesConc_HNO3', 'SpeciesConc_NH3', 'SpeciesConc_CO', 'SpeciesConc_CH2O', 'SpeciesConc_HO2', 'SpeciesConc_OH',
        'SpeciesConc_ISOP', 'SpeciesConc_MVK', 'SpeciesConc_MACR', 'SpeciesConc_MTPA', 'SpeciesConc_LIMO',
        'SpeciesConc_TOLU', 'SpeciesConc_XYLE', 'SpeciesConc_BENZ', 'SpeciesConc_SOAGX', 'SpeciesConc_SOAS',
        'SpeciesConc_HMS', 'SpeciesConc_HCOOH', 'SpeciesConc_MSA', 'SpeciesConc_DMS', 
        'GEOS-Chem_EC' # <--- 关键特征：索引 -1
    ]

    for i, idx in enumerate(anomaly_indices):
        item = dataset[idx]
        
        # 构造单样本 Batch
        def to_dev(t): return t.unsqueeze(0).to(DEVICE)
        
        if 'padding_mask' in item:
            curr_mask = item['padding_mask'].float().unsqueeze(0).to(DEVICE)
        else:
            is_nan = torch.isnan(item["x_profile"]).any(dim=-1)
            curr_mask = (~is_nan).float().unsqueeze(0).to(DEVICE)

        context_data = {
            "height_value": to_dev(item["height_value"]),
            "height_id":    to_dev(item["height_id"]),
            "lat":          to_dev(item["lat"]),
            "lon":          to_dev(item["lon"]),
            "daynight":     to_dev(item["daynight"]),
            "month":        to_dev(item["month"]),
            "padding_mask": curr_mask
        }

        curr_x_profile = torch.nan_to_num(item["x_profile"], nan=0.0).unsqueeze(0).to(DEVICE)
        curr_x_global = item["x_global"].unsqueeze(0).to(DEVICE)

        # 包装模型
        wrapper = PhysicalFeatureSHAPWrapper(model, context_data).to(DEVICE)
        explainer = shap.DeepExplainer(wrapper, background_inputs)

        # 计算 SHAP
        shap_values = explainer.shap_values([curr_x_profile, curr_x_global], check_additivity=False)
        
        # === 核心修正点 ===
        s_prof = shap_values[0] # 可能 shape 是 (1, 23, 89) 或者 (1, 23, 89, 1)
        
        # 1. 先转 numpy (注意：不需要 .cpu() 因为已经是 numpy 了)
        s_prof = s_prof # (1, 23, 89, ...)
        x_prof = curr_x_profile.detach().cpu().numpy() # (1, 23, 89)

        # 2. 强制 Reshape 为 (23, 89)
        # -1 会自动处理剩下的特征维度 (89)，同时把 batch(1) 和 output(1) 都挤掉
        s_prof = s_prof.reshape(23, -1) 
        x_prof = x_prof.reshape(23, -1)
        
        # 3. 存入 list (对高度层求平均 -> 变成 (89,) 的一维向量)
        all_shap_prof.append(np.mean(s_prof, axis=0)) 
        all_feat_prof.append(np.mean(x_prof, axis=0)) 
        
        if (i+1) % 10 == 0: print(f"  Processed {i+1}/{len(anomaly_indices)} samples...")

    # === 步骤 4: 结果聚合与可视化 ===
    print("📊 Generating Aggregated Plots...")
    
    # 转换为 numpy 数组
    all_shap_prof = np.array(all_shap_prof) # (N_samples, 89)
    all_feat_prof = np.array(all_feat_prof) # (N_samples, 89)
    
    # A. 画平均特征重要性 (Top 20)
    avg_shap_abs = np.mean(np.abs(all_shap_prof), axis=0) # (89,)
    plot_aggregated_importance(
        avg_shap_abs, 
        feature_names_prof, 
        "Feature Importance in Jan 2019 Anomaly (South China)",
        os.path.join(SAVE_DIR, "Anomaly_Region_Feature_Importance.png")
    )
    
    # B. 画关键特征的 Dependence Plot
    # 1. 看看 GEOS-Chem 输入值 (index -1) 和 SHAP 值的关系
    # 如果是线性的，说明模型完全依赖它
    idx_gc = -1 
    plot_shap_dependence(
        all_shap_prof[:, idx_gc], 
        all_feat_prof[:, idx_gc], 
        "GEOS-Chem_EC_Input",
        os.path.join(SAVE_DIR, "Dependence_GC_EC.png")
    )
    
    # 2. 看看 RH (相对湿度) 的影响
    # 假设 RH 是第 8 个 (index 8, 对应 name 'RH')
    try:
        idx_rh = feature_names_prof.index('RH')
        plot_shap_dependence(
            all_shap_prof[:, idx_rh], # 或者是 all_shap_prof[:, idx_gc] 看 GC SHAP 随 RH 的变化
            all_feat_prof[:, idx_rh], 
            "Relative_Humidity",
            os.path.join(SAVE_DIR, "Dependence_RH.png")
        )
        
        # 高级图：看看 GC 的权重 (SHAP) 是否随 RH 变大而变大？
        # x轴: RH值, y轴: GC特征的SHAP值
        plt.figure(figsize=(8, 6))
        plt.scatter(all_feat_prof[:, idx_rh], all_shap_prof[:, idx_gc], alpha=0.6, c='purple')
        plt.xlabel("RH Value")
        plt.ylabel("SHAP Value of GEOS-Chem Input")
        plt.title("Interaction: Does High RH make model rely more on GC?")
        plt.grid(True)
        plt.savefig(os.path.join(SAVE_DIR, "Interaction_RH_vs_GC_SHAP.png"), dpi=300)
        plt.close()
        
    except ValueError:
        print("⚠️ 'RH' not found in feature names, skipping RH plots.")

    print(f"✅ Analysis Complete. Results saved to {SAVE_DIR}")

if __name__ == "__main__":
    main_anomaly_analysis()
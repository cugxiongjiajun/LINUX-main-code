import torch
import numpy as np
import xarray as xr
import os
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset

# 引入模型定义
from ResidualPredictor_v26 import ResidualPredictor_v2

# ================= 配置区 =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "/data2/jjxiong/TF_GC_outputdata/exp100_cv"
OUTPUT_DIR = f"{BASE_DIR}/final_products_v28_corrected" # 新的输出目录

os.makedirs(OUTPUT_DIR, exist_ok=True)
BATCH_SIZE = 512

# ================= 辅助类 (保持不变) =================
class GEOSDataset(Dataset):
    def __init__(self, data_dict):
        self.data = data_dict
        self.len = len(data_dict["x_profile"])
    
    def __len__(self): 
        return self.len
    
    def __getitem__(self, idx):
        raw_profile = self.data["x_profile"][idx]
        is_nan = torch.isnan(raw_profile).any(dim=-1)
        padding_mask = (~is_nan).float()
        clean_profile = torch.nan_to_num(raw_profile, nan=0.0)
        
        required_keys = ["x_global", "target", "mask", "height_value", "height_id", "lat", "lon", "daynight", "month"]
        item = {k: self.data[k][idx] for k in required_keys}
        item["x_profile"] = clean_profile
        item["padding_mask"] = padding_mask
        return item

# ================= 核心预测函数 (保持不变) =================
def predict_ensemble_and_save_nc(model_dir, data_path, output_nc_path):
    print(f"\n🚀 Processing Task: {os.path.basename(output_nc_path)}")
    
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        return

    # 加载数据
    data_dict = torch.load(data_path)
    dataset = GEOSDataset(data_dict)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    F_profile = data_dict["x_profile"].shape[-1]
    F_global = data_dict["x_global"].shape[-1]
    num_layers = data_dict["x_profile"].shape[1]

    # 集成推理
    ensemble_preds = None
    all_targets = []
    all_masks = []
    
    n_folds = 5
    models_loaded = 0
    
    for fold in range(n_folds):
        # 模糊匹配模型文件名
        try:
            # 搜索包含 fold{fold} 的文件
            model_files = [f for f in os.listdir(model_dir) if f"fold{fold}.pt" in f]
            if not model_files:
                print(f"   ⚠️ Fold {fold} model not found in {model_dir}")
                continue
            # 取第一个匹配的
            model_path = os.path.join(model_dir, model_files[0])
        except FileNotFoundError:
            print(f"   ❌ Directory not found: {model_dir}")
            return

        model = ResidualPredictor_v2(F_profile, F_global, num_layers, d_model=128, num_heads=8, d_ff=512, dropout=0.0).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        
        fold_preds = []
        
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"   Ensembling Fold {fold}", leave=False):
                x_profile = batch["x_profile"].to(DEVICE)
                padding_mask = batch["padding_mask"].to(DEVICE)
                x_global = batch["x_global"].to(DEVICE)
                height_value = batch["height_value"].to(DEVICE)
                height_id = batch["height_id"].to(DEVICE)
                lat = batch["lat"].to(DEVICE)
                lon = batch["lon"].to(DEVICE)
                daynight = batch["daynight"].to(DEVICE)
                month = batch["month"].to(DEVICE)

                pred, _ = model(x_profile, x_global, height_value, height_id, 
                                lat, lon, daynight, month, mask=padding_mask)
                
                fold_preds.append(pred.cpu())
                
                if fold == 0: 
                    all_targets.append(batch["target"].cpu())
                    all_masks.append(batch["mask"].cpu())
        
        fold_tensor = torch.cat(fold_preds, dim=0)
        
        if ensemble_preds is None:
            ensemble_preds = fold_tensor
        else:
            ensemble_preds += fold_tensor
            
        models_loaded += 1
        del model
        torch.cuda.empty_cache()

    if models_loaded == 0:
        print("❌ No models loaded!")
        return

    final_preds = (ensemble_preds / models_loaded).numpy()
    final_targets = torch.cat(all_targets, dim=0).numpy()
    final_masks = torch.cat(all_masks, dim=0).numpy()
    
    save_nc(final_preds, final_targets, final_masks, data_dict, output_nc_path)

def save_nc(preds, targets, masks, original_data, output_path):
    print("   💾 Saving to NetCDF...")
    n_samples, n_layers = preds.shape
    
    ds = xr.Dataset(
        data_vars={
            "prediction": (("sample", "layer"), preds, {"long_name": "Predicted Residual", "units": "km-1"}),
            "target": (("sample", "layer"), targets, {"long_name": "True Residual", "units": "km-1"}),
            "mask": (("sample", "layer"), masks, {"long_name": "Validity Mask"}),
            "lat": (("sample"), original_data["lat"].numpy().flatten()),
            "lon": (("sample"), original_data["lon"].numpy().flatten()),
            "month": (("sample"), original_data["month"].numpy().flatten()),
        },
        coords={"sample": np.arange(n_samples), "layer": np.arange(n_layers)}
    )
    if "height_value" in original_data:
        ds["height"] = (("layer"), original_data["height_value"][0, :, 0].numpy())
        
    ds.to_netcdf(output_path)
    print(f"   ✅ Saved: {output_path}")

# ================= 主任务调度 =================
if __name__ == "__main__":
    tasks = [
        # --- 2017 Correction (用 Exp 21 模型) ---
        # Exp 21: Train=18/19, Test=17
        #{
        #    "year": 2017,
        #    "data": f"{BASE_DIR}/data/exp21/val_data_exp21.pt", # 2017 数据 (即 Exp21 的 Test 集)
        #    "model": f"{BASE_DIR}/checkpoints/exp21_cv",
        #    "out": f"{OUTPUT_DIR}/correction_2017.nc"
        #},
        
        # --- 2018 Correction (用 Exp 22 模型) ---
        # Exp 22: Train=17/19, Test=18
        {
            "year": 2018,
            "data": f"/data2/jjxiong/TF_GC_inputdata/train_var2/NA_data_exp100.pt", # 2018 数据 (即 Exp22 的 Test 集)
            "model": f"/data2/jjxiong/TF_GC_outputdata/exp22_cv",
            "out": f"{OUTPUT_DIR}/correction_2018_NA2018.nc"
        },

        # --- 2019 Correction (用 Exp 23 模型) ---
        # Exp 23: Train=17/18, Test=19
        ##{
        #    "year": 2019,
        #    "data": f"{BASE_DIR}/data/exp23/val_data_exp23.pt", # 2019 数据 (即 Exp23 的 Test 集)
        #    "model": f"{BASE_DIR}/checkpoints/exp23_cv",
        #    "out": f"{OUTPUT_DIR}/correction_2019.nc"
        #}
    ]

    
    
    for task in tasks:
        predict_ensemble_and_save_nc(task["model"], task["data"], task["out"])
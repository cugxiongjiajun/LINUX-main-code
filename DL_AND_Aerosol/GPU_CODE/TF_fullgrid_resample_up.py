import torch
import numpy as np
import os
import netCDF4 as nc
from tqdm import tqdm
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from functools import partial

# 假设 ResidualPredictor_v2 在这里引入
from ResidualPredictor_v26 import ResidualPredictor_v2

# ================= 配置区 =================
YEAR = 2019
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 优化点1: 大幅增加 Batch Size (结构化数据通常占用显存小，建议 4096, 8192 甚至更大)
BATCH_SIZE = 8192  
NUM_WORKERS_IO = 8 # 优化点2: 用于写文件的并行进程数 (根据你的CPU核数调整)

DATA_PATH = "/data2/jjxiong/TF_GC_inputdata/train_var2/full_data_exp23.pt"
MODEL_DIR = "/data2/jjxiong/TF_GC_outputdata/exp23_cv"
OUTPUT_DIR = f"/data2/jjxiong/TF_GC_outputdata/exp23_cv/final_nc_{YEAR}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DIM_TIME = 24
DIM_LON = 33
DIM_LAT = 31
PIXELS_PER_DAY = DIM_TIME * DIM_LON * DIM_LAT  # 24552

# ================= 辅助函数 (IO部分) =================

def save_single_day_task(args):
    """
    为了多进程调用，将保存逻辑封装成一个独立的函数。
    args 是一个 tuple，包含所有需要的数据
    """
    save_path, ec_gc, ec_tf, al_val, lon_val, lat_val, date_str = args
    
    # 在子进程中导入 netCDF4 避免锁冲突
    import netCDF4 as nc 

    with nc.Dataset(save_path, 'w', format='NETCDF4') as f:
        f.title = f"GC-CAL-TF_{date_str}"
        f.createDimension('time', 24)
        f.createDimension('lon', 33)
        f.createDimension('lat', 31)
        f.createDimension('altitude', 23)
        
        v_lon = f.createVariable('lon', 'f4', ('lon', 'lat'))
        v_lon[:] = lon_val
        
        v_lat = f.createVariable('lat', 'f4', ('lon', 'lat'))
        v_lat[:] = lat_val
        
        v_al = f.createVariable('al', 'f4', ('altitude',))
        v_al[:] = al_val
        
        v_gc = f.createVariable('EC_gc', 'f4', ('time', 'lon', 'lat', 'altitude'))
        v_gc[:] = ec_gc
        
        v_tf = f.createVariable('EC_tf', 'f4', ('time', 'lon', 'lat', 'altitude'))
        v_tf[:] = ec_tf

# ================= 主程序 =================
if __name__ == "__main__":
    # --- 1. 极速加载与预处理 ---
    print("🚀 1. Loading Data & Vectorized Preprocessing...")
    data_dict = torch.load(DATA_PATH)
    
    # 原始 profile
    raw_profile = data_dict["x_profile"] # shape: [N, 23, 89]
    is_nan = torch.isnan(raw_profile).any(dim=-1)
    global_padding_mask = (~is_nan).float() 
    global_clean_profile = torch.nan_to_num(raw_profile, nan=0.0)
    
    # 提取其他 Tensor
    global_x_global = data_dict["x_global"]
    
    # ================== 修改开始 ==================
    
    # 修正 height_value (N, 47, 1) -> (N, 23, 1)
    global_height_val = data_dict["height_value"][:, 1:24, :] 
    
    # 修正 height_id (N, 47) -> (N, 23)
    global_height_id = data_dict["height_id"][:, 0:23]
    
    # 修正 mask (N, 47) -> (N, 23) (如果 mask 是用来后续计算 loss 或 attention 的)
    if "mask" in data_dict:
        # 如果 mask 是 47 层，也需要切片；如果是 bool 类型注意后续转 float 或 bool 保持一致
        # 根据你上面的报错信息，mask 也是传入模型的参数之一
        global_mask_full = data_dict["mask"] # shape (N, 47)
        global_padding_mask = global_mask_full[:, 1:24] # 覆盖掉上面基于 nan 生成的 mask，或者根据需要使用
    # ================== 修改结束 ==================

    global_lat = data_dict["lat"]
    global_lon = data_dict["lon"]
    global_dn = data_dict["daynight"]
    global_mon = data_dict["month"]
    
    # 确定 Target key
    target_key = "ec" if "ec" in data_dict else "target"
    global_ec_gc = data_dict[target_key][:,1:24] # 保持在 CPU，如果是 numpy 不需要动，如果是 tensor 也不用动

    # 获取维度信息
    num_samples = len(global_clean_profile)
    F_profile = global_clean_profile.shape[-1]
    F_global = global_x_global.shape[-1]
    num_layers = global_clean_profile.shape[1]

    # --- 2. 模型加载 ---
    print("🚀 2. Loading Ensemble Models...")
    models = []
    for fold in range(5):
        model_path = os.path.join(MODEL_DIR, f"best_model_v28_2019exp23_fold{fold}.pt")
        model = ResidualPredictor_v2(F_profile, F_global, num_layers, d_model=128, num_heads=8, d_ff=512, dropout=0.0).to(DEVICE)
        # 优化点4: 开启 PyTorch 2.0 编译模式 (如果你的环境是 torch 2.0+)
        # if hasattr(torch, "compile"):
        #     model = torch.compile(model) 
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        models.append(model)
    
    # --- 3. 极速推理 (Direct Slicing) ---
    print(f"🚀 3. Starting Inference (Batch Size: {BATCH_SIZE})...")
    
    # 预分配结果数组 (CPU)，避免 list append 的内存重分配开销
    final_preds = torch.zeros((num_samples, num_layers), dtype=torch.float32)
    
    # 计算 Batch 数量
    num_batches = (num_samples + BATCH_SIZE - 1) // BATCH_SIZE
    
    with torch.no_grad():
        for i in tqdm(range(num_batches), desc="Inferencing"):
            start = i * BATCH_SIZE
            end = min((i + 1) * BATCH_SIZE, num_samples)
            
            # 优化点5: 直接切片并通过非阻塞方式传输到 GPU
            b_x_prof = global_clean_profile[start:end].to(DEVICE, non_blocking=True)
            b_x_glob = global_x_global[start:end].to(DEVICE, non_blocking=True)
            b_h_val = global_height_val[start:end].to(DEVICE, non_blocking=True)
            b_h_id = global_height_id[start:end].to(DEVICE, non_blocking=True)
            b_lat = global_lat[start:end].to(DEVICE, non_blocking=True)
            b_lon = global_lon[start:end].to(DEVICE, non_blocking=True)
            b_dn = global_dn[start:end].to(DEVICE, non_blocking=True)
            b_mon = global_mon[start:end].to(DEVICE, non_blocking=True)
            b_mask = global_padding_mask[start:end].to(DEVICE, non_blocking=True)
            
            # Ensemble 平均
            batch_pred_sum = torch.zeros((end-start, num_layers), device=DEVICE)
            
            for model in models:
                p, _ = model(b_x_prof, b_x_glob, b_h_val, b_h_id, b_lat, b_lon, b_dn, b_mon, mask=b_mask)
                batch_pred_sum += p
            
            batch_pred_avg = batch_pred_sum / len(models)
            
            # 存入预分配的 CPU Tensor
            final_preds[start:end] = batch_pred_avg.cpu()

    # --- 4. 计算结果 ---
    print("🚀 4. Post-processing...")
    # 转为 numpy 进行后续计算
    final_preds_np = final_preds.numpy()
    
    # 确保 global_ec_gc 是 numpy
    if isinstance(global_ec_gc, torch.Tensor):
        global_ec_gc = global_ec_gc.numpy()
        
    final_ec_tf = global_ec_gc - final_preds_np
    final_ec_tf[final_ec_tf < 0] = 0.0
    
    # --- 5. 准备网格数据 ---
    raw_lon = data_dict["lon"][:DIM_LON*DIM_LAT].numpy()
    raw_lat = data_dict["lat"][:DIM_LON*DIM_LAT].numpy()
    grid_lon = raw_lon.reshape(DIM_LON, DIM_LAT)
    grid_lat = raw_lat.reshape(DIM_LON, DIM_LAT)
    
    # 高度 (取第一个样本)
    if isinstance(data_dict["height_value"], torch.Tensor):
        al_val = data_dict["height_value"][0, 1:24, 0].numpy()
    else:
        al_val = data_dict["height_value"][0, 1:24, 0]

    date_list = pd.date_range(start=f'{YEAR}-01-01', end=f'{YEAR}-12-31', freq='D')
    num_days = int(num_samples / PIXELS_PER_DAY)
    
    # --- 6. 并行保存 IO (核心提速点) ---
    print(f"🚀 5. Parallel Saving ({NUM_WORKERS_IO} workers)...")
    
    tasks = []
    
    for day_idx in range(num_days):
        start_idx = day_idx * PIXELS_PER_DAY
        end_idx = (day_idx + 1) * PIXELS_PER_DAY
        
        # 提取当前天的数据 (这步很快，因为是在内存切片)
        day_ec_gc = global_ec_gc[start_idx:end_idx].reshape(DIM_TIME, DIM_LON, DIM_LAT, num_layers)
        day_ec_tf = final_ec_tf[start_idx:end_idx].reshape(DIM_TIME, DIM_LON, DIM_LAT, num_layers)
        
        # 确定日期字符串
        if day_idx < len(date_list):
            curr_date = date_list[day_idx].strftime("%Y%m%d")
        else:
            curr_date = f"{YEAR}9999_Day{day_idx}"
            
        save_path = os.path.join(OUTPUT_DIR, f"GC-CAL-TF_{curr_date}.nc")
        
        # 打包任务
        # 注意：这里传递的是 numpy 数组副本，多进程会有一定的内存拷贝开销
        # 但相比于 IO 等待，这是值得的
        tasks.append((save_path, day_ec_gc, day_ec_tf, al_val, grid_lon, grid_lat, curr_date))
    
    # 使用多进程池并行写入
    with ProcessPoolExecutor(max_workers=NUM_WORKERS_IO) as executor:
        list(tqdm(executor.map(save_single_day_task, tasks), total=len(tasks), desc="Saving Files"))

    print(f"\n✅ All done! Results saved to {OUTPUT_DIR}")
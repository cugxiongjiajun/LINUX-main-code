import torch
import numpy as np
import xarray as xr
import os
import netCDF4 as nc
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import pandas as pd

from ResidualPredictor_v26 import ResidualPredictor_v2

# ================= 配置区 =================
YEAR = 2019  # 你处理的年份
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 1024  # 推理时Batch可以大一点

# 输入数据路径
DATA_PATH = "/data2/jjxiong/TF_GC_inputdata/train_var2/full_data_exp23.pt"

# 模型路径 (包含5个fold的文件夹)
MODEL_DIR = "/data2/jjxiong/TF_GC_outputdata/exp23_cv"

# 输出保存路径
OUTPUT_DIR = f"/data2/jjxiong/TF_GC_outputdata/exp23_cv/final_nc_{YEAR}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 网格维度信息 (必须与预处理时一致)
DIM_TIME = 24
DIM_LON = 33
DIM_LAT = 31
PIXELS_PER_DAY = DIM_TIME * DIM_LON * DIM_LAT  # 24 * 33 * 31 = 24552

# ================= 辅助类 =================
class GEOSDataset(Dataset):
    def __init__(self, data_dict):
        self.data = data_dict
        self.len = len(data_dict["x_profile"])
    
    def __len__(self): 
        return self.len
    
    def __getitem__(self, idx):
        # 处理 NaN (虽然全场数据预处理时应该已经处理过了)
        raw_profile = self.data["x_profile"][idx]
        is_nan = torch.isnan(raw_profile).any(dim=-1)
        padding_mask = (~is_nan).float()
        clean_profile = torch.nan_to_num(raw_profile, nan=0.0)
        
        # 注意：这里我们一定要读取 'ec' (即 EC_gc)
        # 预处理时我建议你把 ec 存进去了，如果 key 叫 'target' 就用 target
        target_key = "ec" if "ec" in self.data else "target"
        
        item = {
            "x_profile": clean_profile,
            "x_global": self.data["x_global"][idx],
            "padding_mask": padding_mask,
            "height_value": self.data["height_value"][idx],
            "height_id": self.data["height_id"][idx],
            "lat": self.data["lat"][idx],
            "lon": self.data["lon"][idx],
            "daynight": self.data["daynight"][idx],
            "month": self.data["month"][idx],
            "ec_gc": self.data[target_key][idx] # 原始 GC 数据
        }
        return item

# ================= 核心功能函数 =================

def load_ensemble_models(model_dir, num_folds=5):
    """加载所有 Folds 的模型"""
    models = []
    print(f"Loading {num_folds} models from {model_dir}...")
    
    # 获取特征维度 (硬编码或从数据获取，这里假设你记得参数)
    # 你的模型参数：d_model=128, num_heads=8...
    # 这里的 F_profile 和 F_global 需要与训练时一致，通常是 89 和 48
    # 我们稍后在主函数里从数据动态获取维度
    return models # 占位，在主循环里加载

def generate_date_list(year):
    """生成全年的日期列表"""
    dates = pd.date_range(start=f'{year}-01-01', end=f'{year}-12-31', freq='D')
    return dates

def save_daily_netcdf(save_path, data_block, date_str):
    """
    将单日数据保存为 NetCDF
    data_block 结构: {
        'ec_gc': (24, 33, 31, 23),
        'ec_tf': (24, 33, 31, 23),
        'al': (23,), # 或者 (24,33,31,23)
        'lon': (33, 31),
        'lat': (33, 31)
    }
    """
    # 准备维度数据
    lon_2d = data_block['lon'] # (33, 31)
    lat_2d = data_block['lat'] # (33, 31)
    
    # 如果 al 是 4D 的，取一个剖面即可（假设高度网格随时间地点变化不大，或者你依然存4D）
    # 通常 altitude 只需要 1D 数组，但为了兼容你的格式
    if data_block['al'].ndim > 1:
        al_1d = data_block['al'][0, 0, 0, :] # 取第一个点的廓线
    else:
        al_1d = data_block['al']

    # 创建 NetCDF
    with nc.Dataset(save_path, 'w', format='NETCDF4') as f:
        # 1. 定义属性
        f.title = f"GC-CAL-TF_{date_str}"
        f._NCProperties = "version=2,netcdf=4.9.4-development,hdf5=1.14.2"
        
        # 2. 定义维度
        f.createDimension('time', DIM_TIME)
        f.createDimension('lon', DIM_LON)
        f.createDimension('lat', DIM_LAT)
        f.createDimension('altitude', 23) # 假设23层
        
        # 3. 创建变量
        # float lon(lon, lat)
        v_lon = f.createVariable('lon', 'f4', ('lon', 'lat'))
        v_lon.units = "degrees_east"
        v_lon[:] = lon_2d
        
        # float lat(lon, lat)
        v_lat = f.createVariable('lat', 'f4', ('lon', 'lat'))
        v_lat.units = "degrees_north"
        v_lat[:] = lat_2d
        
        # float al(altitude)
        v_al = f.createVariable('al', 'f4', ('altitude',))
        v_al[:] = al_1d
        
        # float EC_gc(time, lon, lat, altitude)
        v_gc = f.createVariable('EC_gc', 'f4', ('time', 'lon', 'lat', 'altitude'))
        v_gc[:] = data_block['ec_gc']
        
        # float EC_tf(time, lon, lat, altitude)
        v_tf = f.createVariable('EC_tf', 'f4', ('time', 'lon', 'lat', 'altitude'))
        v_tf[:] = data_block['ec_tf']

# ================= 主程序 =================
if __name__ == "__main__":
    print("🚀 1. Loading Data...")
    data_dict = torch.load(DATA_PATH)
    
    dataset = GEOSDataset(data_dict)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    
    # 获取维度
    num_samples = len(dataset)
    F_profile = data_dict["x_profile"].shape[-1]
    F_global = data_dict["x_global"].shape[-1]
    num_layers = data_dict["x_profile"].shape[1]
    
    print(f"   Data Shape: {num_samples} samples, {num_layers} layers")
    print(f"   Expected Days: {num_samples / PIXELS_PER_DAY:.2f} days")
    
    # 2. 加载模型 (Ensemble)
    models = []
    for fold in range(5):
        model_path = os.path.join(MODEL_DIR, f"best_model_v28_2019exp23_fold{fold}.pt")
        model = ResidualPredictor_v2(F_profile, F_global, num_layers, d_model=128, num_heads=8, d_ff=512, dropout=0.0).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        models.append(model)
    print("   ✅ Models loaded.")

    # 3. 批量推理
    all_preds = []
    all_ec_gc = [] # 原始数据
    all_al = []
    
    # 由于我们需要重构经纬度，也需要把它们读出来（虽然它们应该是有规律的）
    # 为了保险起见，我们先全读出来，或者只读第一天的来构建网格
    # 这里为了内存考虑，我们只存 Prediction 和 EC_GC
    # 经纬度我们在后面 reshape 的时候直接从 tensor 里截取一小段即可
    
    print("🚀 2. Starting Inference...")
    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting"):
            x_profile = batch["x_profile"].to(DEVICE)
            x_global = batch["x_global"].to(DEVICE)
            height_value = batch["height_value"].to(DEVICE)
            height_id = batch["height_id"].to(DEVICE)
            lat = batch["lat"].to(DEVICE)
            lon = batch["lon"].to(DEVICE)
            dn = batch["daynight"].to(DEVICE)
            mon = batch["month"].to(DEVICE)
            padding_mask = batch["padding_mask"].to(DEVICE)
            
            # Ensemble Loop
            batch_preds = torch.zeros(x_profile.shape[0], num_layers).to(DEVICE)
            for model in models:
                pred, _ = model(x_profile, x_global, height_value, height_id, lat, lon, dn, mon, mask=padding_mask)
                batch_preds += pred
            batch_preds /= len(models)
            
            all_preds.append(batch_preds.cpu().numpy())
            all_ec_gc.append(batch["ec_gc"].cpu().numpy())
            
            # 只存高度用于后续写入
            if len(all_al) == 0: 
                 # 只拿第一个batch的高度做参考
                 all_al = batch["height_value"].cpu().numpy() 

    # 合并大数组
    # Shape: (Total_Samples, 23)
    final_preds = np.concatenate(all_preds, axis=0)
    final_ec_gc = np.concatenate(all_ec_gc, axis=0)
    
    # 4. 计算校正后的值 EC_tf
    # 假设 Residual = EC_gc - EC_cal  ==>  EC_cal (EC_tf) = EC_gc - Residual
    final_ec_tf = final_ec_gc - final_preds
    # 避免出现负值 (气溶胶消光系数不能为负)
    final_ec_tf[final_ec_tf < 0] = 0.0

    print("🚀 3. Reshaping and Saving...")
    
    # 获取经纬度网格 (从原始 tensor 中提取前 33*31 个数据来构建 2D 网格)
    # 假设数据是按 Time -> Lon -> Lat 排序的，或者 Time -> Lat -> Lon
    # 注意：这取决于你 make_data 时的 meshgrid 或 tile 顺序
    # 在之前的脚本中：lon_3d = tile(lon_2d), 所以顺序应该是 (Time, Lon, Lat)
    
    raw_lon = data_dict["lon"][:DIM_LON*DIM_LAT].numpy()
    raw_lat = data_dict["lat"][:DIM_LON*DIM_LAT].numpy()
    
    # 将 1D 的 raw_lon (1023,) 还原为 (33, 31)
    # 注意：之前的预处理中 lon_flat 是 lon_2d.reshape(-1) 得到的
    grid_lon = raw_lon.reshape(DIM_LON, DIM_LAT)
    grid_lat = raw_lat.reshape(DIM_LON, DIM_LAT)
    
    # 生成日期
    date_list = generate_date_list(YEAR)
    
    # 按天切分并保存
    num_days = int(num_samples / PIXELS_PER_DAY)
    
    if num_days != len(date_list):
        print(f"⚠️ Warning: Data implies {num_days} days, but year {YEAR} has {len(date_list)} days.")
        print("   Proceeding with available data indices.")

    for day_idx in tqdm(range(num_days), desc="Saving NC"):
        start_idx = day_idx * PIXELS_PER_DAY
        end_idx = (day_idx + 1) * PIXELS_PER_DAY
        
        # 切片
        day_ec_gc = final_ec_gc[start_idx:end_idx]
        day_ec_tf = final_ec_tf[start_idx:end_idx]
        
        # Reshape: (24552, 23) -> (24, 33, 31, 23)
        try:
            day_ec_gc_reshaped = day_ec_gc.reshape(DIM_TIME, DIM_LON, DIM_LAT, num_layers)
            day_ec_tf_reshaped = day_ec_tf.reshape(DIM_TIME, DIM_LON, DIM_LAT, num_layers)
        except ValueError:
            print(f"❌ Reshape error at day {day_idx}. Check dimensions.")
            break
            
        # 准备数据包
        data_block = {
            'ec_gc': day_ec_gc_reshaped,
            'ec_tf': day_ec_tf_reshaped,
            'al': data_dict["height_value"][0,:,0].numpy(), # 取一个样本的高度 (23,)
            'lon': grid_lon,
            'lat': grid_lat
        }
        
        # 确定文件名日期
        if day_idx < len(date_list):
            curr_date = date_list[day_idx].strftime("%Y%m%d")
        else:
            curr_date = f"{YEAR}9999_Day{day_idx}"
            
        save_name = os.path.join(OUTPUT_DIR, f"GC-CAL-TF_{curr_date}.nc")
        
        save_daily_netcdf(save_name, data_block, curr_date)

    print(f"\n✅ All done! Results saved to {OUTPUT_DIR}")
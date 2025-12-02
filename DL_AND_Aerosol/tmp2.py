import netCDF4 as nc
import numpy as np

# --- 1. 配置路径 ---
path_input = '/data2/jjxiong/TF_GC_outputdata/exp2/exp2_input_ec_Data.nc'
path_pred  = '/data2/jjxiong/TF_GC_outputdata/exp2/predictions_train_exp2_v19.nc'

ds_input = nc.Dataset(path_input)
ds_pred  = nc.Dataset(path_pred)

# --- 2. 读取数据 ---
print("正在读取数据...")
# 从 input 读取 GC 数据
gc_data = ds_input['GC_EC_train'][:]   # Shape: (N_samples, 23)

# 从 pred 读取经纬度 (用来定位)
# 注意：前提是 pred 和 input 的行是一一对应的 (通常是对应的)
lat = ds_pred['latitude'][:]           # Shape: (N_samples,)
lon = ds_pred['longitude'][:]          # Shape: (N_samples,)

# --- 3. 定义目标格点 (塔克拉玛干) ---
# 根据之前的网格定义: Lon start 70, step 2.5; Lat start 0, step 2.0
# Index [5, 20] -> Lon = 70 + 5*2.5 = 82.5, Lat = 0 + 20*2 = 40.0
target_lon = 82.5
target_lat = 40.0

print(f"目标查找: Lon {target_lon}, Lat {target_lat}")

# --- 4. 查找匹配的索引 ---
# 因为浮点数可能有微小误差，使用 np.isclose 或 差值<0.01
# 找到所有属于该格点的时间样本 (应该有多个，对应不同的时间)
indices = np.where(
    (np.abs(lat - target_lat) < 0.1) & 
    (np.abs(lon - target_lon) < 0.1)
)[0]

print(f"找到 {len(indices)} 个属于该格点的样本。")

if len(indices) > 0:
    # 提取该格点的数据
    target_gc_profiles = gc_data[indices, :] # Shape: (N_times, 23)
    
    # --- 5. 诊断统计 ---
    # A. 检查是否有 > 2.0 的值 (验证 threshold=20 是否生效)
    max_val = np.nanmax(target_gc_profiles)
    print(f"\n[阈值检查] 该格点最大 GC 值: {max_val}")
    if max_val > 2.0:
        print(">> 成功: 发现大于 2.0 的值，说明 threshold=20 已生效。")
    else:
        print(">> 警告: 没有发现大于 2.0 的值。可能是数据本身没那么大，或者过滤未解除。")
        
    # B. 检查底层 (第0层) 是否为 NaN (验证地形/遮挡问题)
    # 取出所有时间步的底层数据
    bottom_layer_data = target_gc_profiles[:, 0] 
    nan_count = np.sum(np.isnan(bottom_layer_data))
    total_count = len(bottom_layer_data)
    
    print(f"\n[底层检查 - Layer 0]")
    print(f"总样本数: {total_count}")
    print(f"底层为 NaN 的样本数: {nan_count}")
    print(f"底层有效值样本数: {total_count - nan_count}")
    
    if total_count - nan_count > 0:
        print(f"底层有效值的均值: {np.nanmean(bottom_layer_data)}")
        print(f"底层有效值的最大值: {np.nanmax(bottom_layer_data)}")
    else:
        print(">> 关键发现: 该格点所有样本的底层(Layer 0)全是 NaN！")
        print("   这证实了是【地形/海拔】原因导致 GC 模型在该层没有数据。")
        print("   (或者原始数据在该层就是无效的)")

    # C. 检查稍高一层 (例如 Layer 3, 约 0.5-1km 处)
    layer_3_data = target_gc_profiles[:, 3]
    print(f"\n[高层检查 - Layer 3]")
    print(f"Layer 3 有效值样本数: {len(layer_3_data) - np.sum(np.isnan(layer_3_data))}")
    
else:
    print("错误: 未能在数据中找到经纬度为 (82.5, 40.0) 的点。请检查 latitude/longitude 变量名或数值范围。")

ds_input.close()
ds_pred.close()
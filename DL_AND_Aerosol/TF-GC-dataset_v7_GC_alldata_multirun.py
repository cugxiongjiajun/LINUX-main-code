# ------------------------------------
# @ project     :make TF input data (Optimized)
# @ Author      :JJXiong (Optimized by Gemini)
# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import torch
import os
import multiprocessing
from functools import partial
from tqdm import tqdm


# ------------------------------------
# 辅助函数保持不变
# ------------------------------------
def replace_abnormal_values(data, threshold=2):
    data_clean = data.copy()
    data_clean[data_clean > threshold] = np.nan
    return data_clean

def calculate_residual_with_nan(ec_gc, ec_cal):
    ec_residual = ec_gc - ec_cal
    nan_mask = np.isnan(ec_gc) | np.isnan(ec_cal)
    ec_residual[nan_mask] = np.nan
    return ec_residual

def create_24h_daynight_grid_vectorized(lon):
    utc_hours = np.arange(24).reshape(24, 1, 1)
    local_hours = (utc_hours + lon / 15.0) % 24
    daynight_24h = ((local_hours >= 6) & (local_hours <= 18)).astype(int)
    return daynight_24h

# ------------------------------------
# 读取函数 (稍作调整以适应并行处理)
# ------------------------------------
def read_EC_data_day(EC_path, year, mon, day):
    # 补零处理，确保文件路径正确 (假设文件名为 20170101 格式)
    date_str = f"{year}{mon:02d}{day:02d}" 
    try:
        f = nc.Dataset(EC_path + f'TF-GC-inputdata-EC-{date_str}-ec_gc.nc', 'r')
        ec_cal = f['EC_cal'][:][:,:,:,:]
        ec_gc = f['EC_gc'][:][:,:,:,:]
        lon = f['lon'][:]
        lat = f['lat'][:]
        al = f['al'][:]
        f.close() # 记得关闭文件


        return lon, lat, ec_gc, al
    except FileNotFoundError:
        return None

def read_MERRA2_morelayer_data(MERRA2_path, GC_other_path, EC_path, year, mon, day):
    date_str = f"{year}{mon:02d}{day:02d}"
    try:
        f = nc.Dataset(MERRA2_path + f'resample-MERRA2-{date_str}.nc', 'r')
        f2 = nc.Dataset(GC_other_path + f'resample-GC-other-morelayer-{date_str}.nc', 'r')
        f3 = nc.Dataset(EC_path + f'TF-GC-inputdata-EC-{date_str}-ec_gc.nc', 'r')
        
        # 变量列表保持不变
        var_name = ['CLOUD', 'OPTDEPTH', 'QI', 'QL', 'TAUCLI', 'TAUCLW', 'DTRAIN', 'OMEGA', 'RH', 'U', 'V', 'DQRCU', 'DQRLSAN', 'REEVAPCN', 'REEVAPLS', 'CMFMC', 'PFICU', 'PFILSAN', 'PFLCU', 'PFLLSAN', 'PV', 'QV', 'T']
        var_name2 = ['AerMassSO4', 'AerMassBC', 'AerMassPOA', 'AerMassOPOA', 'AerMassNIT', 'AerMassNH4', 'AerMassSAL', 'AerMassLVOCOA', 'AerMassSOAIE', 'AerMassSOAGX', 'AerMassHMS', 'TotalOA', 'PM25', 'PM10', 'AerSurfAreaHyg_SO4', 'AerSurfAreaHyg_OCPI', 'AerSurfAreaHyg_BCPI', 'AerSurfAreaHyg_SALA', 'AerHygroscopicGrowth_SO4', 'AerHygroscopicGrowth_OCPI', 'AerHygroscopicGrowth_SALA', 'AODHyg532nm_SO4', 'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODHyg532nm_SALA', 'AODDust', 'Chem_WetAeroRadiSULF', 'Chem_WetAeroRadiOC', 'Chem_WetAeroRadiBC', 'Chem_WetAeroAreaSULF', 'Chem_WetAeroAreaOC', 'Chem_WetAeroAreaBC', 'Chem_AeroRadiSULF', 'Chem_AeroRadiOC', 'Chem_AeroRadiBC', 'Chem_AeroRadiMDUST1', 'Chem_AeroAreaSULF', 'Chem_AeroAreaOC', 'Chem_AeroAreaBC', 'Chem_AeroAreaMDUST1', 'SpeciesConc_SO2', 'SpeciesConc_H2O2', 'SpeciesConc_O3', 'SpeciesConc_NO', 'SpeciesConc_NO2', 'SpeciesConc_HNO3', 'SpeciesConc_NH3', 'SpeciesConc_CO', 'SpeciesConc_CH2O', 'SpeciesConc_HO2', 'SpeciesConc_OH', 'SpeciesConc_ISOP', 'SpeciesConc_MVK', 'SpeciesConc_MACR', 'SpeciesConc_MTPA', 'SpeciesConc_LIMO', 'SpeciesConc_TOLU', 'SpeciesConc_XYLE', 'SpeciesConc_BENZ', 'SpeciesConc_SOAGX', 'SpeciesConc_SOAS', 'SpeciesConc_HMS', 'SpeciesConc_HCOOH', 'SpeciesConc_MSA', 'SpeciesConc_DMS']

        MERRA2_ML_data = []
        for name in var_name: MERRA2_ML_data.append(f[name][:])
        for name2 in var_name2: MERRA2_ML_data.append(f2[name2][:])
        MERRA2_ML_data.append((f3['EC_gc'][:]).transpose(0, 3, 2, 1))
        
        f.close(); f2.close(); f3.close()
        return np.array(MERRA2_ML_data)
    except FileNotFoundError:
        return None

def read_MERRA2_singlelayer_data(MERRA2_path, year, mon, day):
    date_str = f"{year}{mon:02d}{day:02d}"
    try:
        f = nc.Dataset(MERRA2_path + f'resample-single-MERRA2-{date_str}.nc', 'r')
        var_name = ['PS', 'ALBEDO', 'CLDTOT', 'EFLUX', 'EVAP', 'FRSEAICE', 'FRSNO', 'GRN', 'GWETROOT', 'GWETTOP', 'HFLUX', 'LAI', 'LWI', 'LWGNT', 'LWTUP', 'PARDF', 'PARDR', 'PBLH', 'PRECANV', 'PRECCON', 'PRECLSC', 'PRECSNO', 'PRECTOT', 'QV2M', 'SEAICE00', 'SEAICE10', 'SEAICE20', 'SEAICE30', 'SEAICE40', 'SEAICE50', 'SEAICE60', 'SEAICE70', 'SEAICE80', 'SEAICE90', 'SLP', 'SNODP', 'SNOMAS', 'SWGDN', 'TO3', 'TROPPT', 'TS', 'T2M', 'U10M', 'USTAR', 'V10M', 'Z0M', 'T10M', 'Q850']
        
        MERRA2_SL_data = []
        for name in var_name: MERRA2_SL_data.append(f[name][:])
        f.close()
        return np.array(MERRA2_SL_data)
    except FileNotFoundError:
        return None

# ------------------------------------
# ★ 核心修改：单日处理 worker 函数
# ------------------------------------
def process_one_day_full_grid(date_info, EC_path, MERRA2_path, GC_other_path):
    year, mon, day = date_info
    
    # 1. 读取 Target 数据 (EC_gc: 23层)
    # 注意：即便没有 CALIOP (ec_cal)，EC文件里通常也有 ec_gc 的全场数据
    # 如果 ec_cal 全是 NaN 也没关系，我们只是需要 ec_gc 和经纬度网格
    ec_data = read_EC_data_day(EC_path, year, mon, day)
    if ec_data is None: return None
    lon, lat, ec_raw, al = ec_data
    
    # 2. 读取 Input 数据 (MERRA2等)
    ml_data = read_MERRA2_morelayer_data(MERRA2_path, GC_other_path, EC_path, year, mon, day)
    sl_data = read_MERRA2_singlelayer_data(MERRA2_path, year, mon, day)
    
    if ml_data is None or sl_data is None: return None

    # 3. 维度处理
    T, Lon_dim, Lat_dim, Lev_Target = ec_raw.shape 
    total_pixels = T * Lon_dim * Lat_dim

    lon_2d = lon 
    lat_2d = lat
    
    lon_3d = np.tile(lon_2d[np.newaxis, :, :], (T, 1, 1)) 
    lat_3d = np.tile(lat_2d[np.newaxis, :, :], (T, 1, 1))
    
    dn = create_24h_daynight_grid_vectorized(lon_2d)
    if dn.shape != (T, Lon_dim, Lat_dim): 
        dn = np.resize(dn, (T, Lon_dim, Lat_dim))
        
    mon_3d = np.full((T, Lon_dim, Lat_dim), mon)

    # Flatten
    ec_flat = ec_raw.reshape(-1, Lev_Target) # <--- 使用 ec_raw
    lon_flat = lon_3d.reshape(-1)
    lat_flat = lat_3d.reshape(-1)
    dn_flat  = dn.reshape(-1)
    mon_flat = mon_3d.reshape(-1)

    if al.size == Lev_Target:
        al_flat = np.tile(al.flatten(), (total_pixels, 1))
    elif al.size == ec_raw.size:
        al_flat = al.reshape(-1, Lev_Target)
    else:
        al_flat = np.resize(al, (total_pixels, Lev_Target))
    # ==================================================
    # ★ 核心修改点：掩码逻辑 (Mask Logic)
    # ==================================================
    
    # [旧逻辑]: 依靠 ec_flat (CALIOP) 是否有效来筛选
    # valid_mask_flat = ~np.all(np.isnan(ec_flat), axis=1) 

    # [新逻辑]: 依靠 Input 数据 (ml_data) 是否有效来筛选
    # 我们先处理 MERRA2 数据的维度，然后再生成 Mask
    
    # --- MERRA2 维度修复 ---
    try:
        # Raw: (Vars, Time, Lev, Lat, Lon) -> Transpose to (Time, Lon, Lat, Lev, Vars)
        ml_data = np.transpose(ml_data, (1, 4, 3, 2, 0)) 
        Lev_Input = ml_data.shape[3]
        ml_flat = ml_data.reshape(-1, Lev_Input, ml_data.shape[-1])
        
        # --- SL Data 处理 ---
        sl_data = np.transpose(sl_data, (1, 3, 2, 0))
        sl_flat = sl_data.reshape(-1, sl_data.shape[-1])
        
        # ★ 生成新 Mask: 只要输入数据(ml_flat)不是全NaN，就保留
        # 这样可以保留所有 GEOS-Chem 有值的点，无论是否有 CALIOP
        valid_mask_flat = ~np.all(np.isnan(ml_flat.reshape(ml_flat.shape[0], -1)), axis=1)
        
        # 也可以简单粗暴地保留所有点（如果你确定MERRA2没有缺测）：
        # valid_mask_flat = np.ones(total_pixels, dtype=bool)

    except Exception as e:
        print(f"Debug ML shape error: {e}")
        return None

    if np.sum(valid_mask_flat) == 0: return None

    # 应用 Mask
    # 注意：ec_filtered 在这里可能全是 NaN，这没关系，因为我们在预测时不用它
    ec_filtered = ec_flat[valid_mask_flat] 
    
    # 如果 ec_filtered 里有 NaN，PyTorch DataLoader 可能会报错，
    # 所以建议把 Target 的 NaN 替换为 0 (仅限 Target，Input 不要动)
    #ec_filtered = np.nan_to_num(ec_filtered, nan=0.0)

    ml_filtered = ml_flat[valid_mask_flat]
    sl_filtered = sl_flat[valid_mask_flat]
    lon_filtered = lon_flat[valid_mask_flat].reshape(-1, 1)
    lat_filtered = lat_flat[valid_mask_flat].reshape(-1, 1)
    dn_filtered = dn_flat[valid_mask_flat].reshape(-1, 1)
    mon_filtered = mon_flat[valid_mask_flat].reshape(-1, 1)
    al_filtered = al_flat[valid_mask_flat][:, :, np.newaxis]

    return {
        "ec": ec_filtered,  # 这里现在是全场数据（无观测处为0）
        "ml": ml_filtered[:,1:24,:], 
        "sl": sl_filtered, 
        "lon": lon_filtered,
        "lat": lat_filtered,
        "al": al_filtered,
        "dn": dn_filtered,
        "mon": mon_filtered
    }

# ------------------------------------
# 主程序
# ------------------------------------
def get_data_parallel(YEAR, EC_path, MERRA2_path, GC_other_path):
    # 1. 生成日期列表
    date_list = []
    for year in YEAR:
        for mon in range(1, 13):
            # 简单的日期计算
            if mon in [1, 3, 5, 7, 8, 10, 12]: daynum = 31
            elif mon in [4, 6, 9, 11]: daynum = 30
            else: daynum = 29 if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0) else 28
            
            for day in range(1, daynum + 1):
                date_list.append((year, mon, day))
    
    print(f"准备处理 {len(date_list)} 天的数据...")

    # 2. 并行处理
    # 调整 processes 数量，如果是 64核服务器建议设为 16-20，避免IO堵塞
    # 如果是普通电脑，设为 os.cpu_count() - 2
    num_workers = min(30, os.cpu_count()) 
    
    pool = multiprocessing.Pool(processes=num_workers)
    func = partial(process_one_day_full_grid, EC_path=EC_path, MERRA2_path=MERRA2_path, GC_other_path=GC_other_path)
    
    # 结果容器
    results = {
        "ec": [], "ml": [], "sl": [], 
        "lon": [], "lat": [], "al": [], 
        "dn": [], "mon": []
    }
    
    valid_days_count = 0
    
    # === ★这里添加进度条★ ===
    # total=len(date_list) 让进度条知道总共有多少天
    # desc="处理进度" 是进度条左边的文字
    # pbar 是进度条对象，我们可以动态更新它
    pbar = tqdm(pool.imap(func, date_list), total=len(date_list), desc="正在处理", unit="day")


    # 使用 imap_unordered 加快速度（顺序不重要的话），如果顺序重要用 imap
    for res in pool.imap(func, date_list):
        if res is not None:
            results["ec"].append(res["ec"])
            results["ml"].append(res["ml"])
            results["sl"].append(res["sl"])
            results["lon"].append(res["lon"])
            results["lat"].append(res["lat"])
            results["al"].append(res["al"])
            results["dn"].append(res["dn"])
            results["mon"].append(res["mon"])
            valid_days_count += 1
            
            if valid_days_count % 10 == 0:
                # 实时更新进度条后面显示的有效天数
                pbar.set_postfix({"有效数据": f"{valid_days_count}天"})

    pool.close()
    pool.join()
    print("\n所有天处理完毕，开始合并数组（这可能需要一些内存）...")

    # 3. 合并数组 (Concatenate)
    # 这里我们只合并已经过滤好的小数组，内存占用会比原来小很多
    final_data = {}
    for key in results:
        final_data[key] = np.concatenate(results[key], axis=0)
        # 清空 list 释放内存
        results[key] = None 
    
    print("数组合并完成！")
    return final_data

if __name__ == "__main__":

    # 路径配置
    EC_path = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC_elevation/'
    MERRA2_path = '/data2/jjxiong/MERRA2_resample_v2_elevation/'
    GC_other_path = '/data2/jjxiong/GC/jjxiong-GC-other-elevation/'
    # --- 验证代码 Start ---
    #print("🔍 正在进行快速数据验证...")
    ## 只测一天
    #test_date = (2019, 1, 1) 
    #test_res = process_one_day_full_grid(test_date, EC_path, MERRA2_path, GC_other_path)
#
    #if test_res is not None:
    #    ec_sample = test_res['ec'][:,1:24]
    #    nan_count = np.sum(np.isnan(ec_sample))
    #    print(f"NaN数量: {nan_count}")
    #    print(f"数据形状: {ec_sample.shape}")
    #    print(f"最大值: {np.nanmax(ec_sample):.4f}")
    #    print(f"最小值: {np.nanmin(ec_sample):.4f}")
    #    print(f"均值:   {np.nanmean(ec_sample):.4f}")
#
    #    # 关键判断标准
    #    if np.min(ec_sample) < -0.01: # 允许一点点浮点误差，但不能是大的负数
    #        print("❌ 警告：检测到明显的负值！数据可能仍然是残差！")
    #    elif np.max(ec_sample) < 0.0001:
    #        print("❌ 警告：数据过小，可能全是 0？")
    #    else:
    #        print("✅ 通过：数据范围正常，看起来是原始 GEOS-Chem 数据。")
    #else:
    #    print("❌ 警告：测试日期没有读取到数据。")

    # 确认无误后再取消下面的注释运行全量
    # exit()


    
    
    # --- 训练集 ---
    YEAR = [2019]
    print("开始处理训练集...")
    data_dict = get_data_parallel(YEAR, EC_path, MERRA2_path, GC_other_path)
    
    # 获取维度信息
    num_samples = data_dict["ec"].shape[0]
    target_layers = data_dict["ec"].shape[1]    # 应该是 23
    input_layers = data_dict["ml"].shape[1]     # 应该是 47
    
    print(f"\n[Check] 样本数: {num_samples}")
    print(f"[Check] Input层数: {input_layers}, Target层数: {target_layers}")
    
    # 注意：height_id 和 mask 通常对应于 Target (预测目标)
    # 如果你的模型需要对 Target 做 Mask，就用 23
    mask_tensor = (~np.isnan(data_dict["ec"])).astype(np.int32)
    height_id_tensor = torch.arange(target_layers).repeat(num_samples, 1)

    train_data = {
        "x_profile": torch.from_numpy(data_dict["ml"]).float(),   # [N, 47, 89]
        "x_global": torch.from_numpy(data_dict["sl"]).float(),    # [N, 48]
        "target": torch.from_numpy(data_dict["ec"]).float(),      # [N, 23]
        "mask": torch.from_numpy(mask_tensor).bool(),                                      # [N, 23]
        "height_value": torch.from_numpy(data_dict["al"]).float(),# [N, 23, 1]
        "height_id": height_id_tensor.long(),                     # [N, 23]
        "lat": torch.from_numpy(data_dict["lat"]).float(),
        "lon": torch.from_numpy(data_dict["lon"]).float(),
        "daynight": torch.from_numpy(data_dict["dn"]).long(),
        "month": torch.from_numpy(data_dict["mon"]).long(),
    }

    save_path = "/data2/jjxiong/TF_GC_inputdata/train_var2/full_data_exp23.pt"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"正在保存到 {save_path} ...")
    torch.save(train_data, save_path)
    print("✅ 训练数据保存完成！")
    
    # 清理内存
    del train_data, data_dict

    # --- 验证集 ---
    #YEAR_VAL = [2017]
    #print("\n开始处理验证集...")
    #data_dict_val = get_data_parallel(YEAR_VAL, EC_path, MERRA2_path, GC_other_path)
    #
    #num_samples_val = data_dict_val["ec"].shape[0]
    #
    #mask_tensor_val = (~np.isnan(data_dict_val["ec"])).astype(np.int32)
    #height_id_tensor_val = torch.arange(target_layers).repeat(num_samples_val, 1)

    #val_data = {
    #    "x_profile": torch.from_numpy(data_dict_val["ml"]).float(),
    #    "x_global": torch.from_numpy(data_dict_val["sl"]).float(),
    #    "target": torch.from_numpy(data_dict_val["ec"]).float(),
    #    "mask": torch.from_numpy(mask_tensor_val).bool(),
    #    "height_value": torch.from_numpy(data_dict_val["al"]).float(),
    #    "height_id": height_id_tensor_val.long(),
    #    "lat": torch.from_numpy(data_dict_val["lat"]).float(),
    #    "lon": torch.from_numpy(data_dict_val["lon"]).float(),
    #    "daynight": torch.from_numpy(data_dict_val["dn"]).long(),
    #    "month": torch.from_numpy(data_dict_val["mon"]).long(),
    #}
    #
    #val_save_path = "/data2/jjxiong/TF_GC_inputdata/train_var2/val_data_exp21.pt"
    #torch.save(val_data, val_save_path)
    #print("✅ 验证数据保存完成！")
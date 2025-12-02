# ------------------------------------
# @ project     :make TF input data (height resample all + elevation) - Optimized
# @ Author      :JJXiong (Optimized by Assistant)
# @ EndTime     :2025/12/02
# ------------------------------------

import netCDF4 as nc
import numpy as np
import torch
from datetime import datetime, date
import os
import multiprocessing
from functools import partial
import tqdm

# 将变量列表提取到全局，避免重复创建
VAR_NAME_ML = [
    'CLOUD', 'OPTDEPTH', 'QI', 'QL', 'TAUCLI', 'TAUCLW', 'DTRAIN', 'OMEGA', 
    'RH', 'U', 'V', 'DQRCU', 'DQRLSAN', 'REEVAPCN', 'REEVAPLS', 'CMFMC', 'PFICU',
    'PFILSAN', 'PFLCU', 'PFLLSAN', 'PV', 'QV', 'T'
]

VAR_NAME_ML_2 = [
    'AerMassSO4', 'AerMassBC', 'AerMassPOA', 'AerMassOPOA', 'AerMassNIT', 
    'AerMassNH4', 'AerMassSAL', 'AerMassLVOCOA', 'AerMassSOAIE', 'AerMassSOAGX', 
    'AerMassHMS', 'TotalOA', 'PM25', 'PM10', 'AerSurfAreaHyg_SO4', 
    'AerSurfAreaHyg_OCPI', 'AerSurfAreaHyg_BCPI', 'AerSurfAreaHyg_SALA', 
    'AerHygroscopicGrowth_SO4', 'AerHygroscopicGrowth_OCPI', 
    'AerHygroscopicGrowth_SALA', 'AODHyg532nm_SO4', 'AODHyg532nm_OCPI', 
    'AODHyg532nm_BCPI', 'AODHyg532nm_SALA', 'AODDust', 'Chem_WetAeroRadiSULF', 
    'Chem_WetAeroRadiOC', 'Chem_WetAeroRadiBC', 'Chem_WetAeroAreaSULF', 
    'Chem_WetAeroAreaOC', 'Chem_WetAeroAreaBC', 'Chem_AeroRadiSULF', 
    'Chem_AeroRadiOC', 'Chem_AeroRadiBC', 'Chem_AeroRadiMDUST1', 
    'Chem_AeroAreaSULF', 'Chem_AeroAreaOC', 'Chem_AeroAreaBC', 
    'Chem_AeroAreaMDUST1', 'SpeciesConc_SO2', 'SpeciesConc_H2O2', 'SpeciesConc_O3', 
    'SpeciesConc_NO', 'SpeciesConc_NO2', 'SpeciesConc_HNO3', 'SpeciesConc_NH3', 
    'SpeciesConc_CO', 'SpeciesConc_CH2O', 'SpeciesConc_HO2', 'SpeciesConc_OH', 
    'SpeciesConc_ISOP', 'SpeciesConc_MVK', 'SpeciesConc_MACR', 'SpeciesConc_MTPA', 
    'SpeciesConc_LIMO', 'SpeciesConc_TOLU', 'SpeciesConc_XYLE', 'SpeciesConc_BENZ', 
    'SpeciesConc_SOAGX', 'SpeciesConc_SOAS', 'SpeciesConc_HMS', 'SpeciesConc_HCOOH', 
    'SpeciesConc_MSA', 'SpeciesConc_DMS'
]

VAR_NAME_SL = [
    'PS', 'ALBEDO', 'CLDTOT', 'EFLUX', 'EVAP', 'FRSEAICE', 'FRSNO', 'GRN', 
    'GWETROOT', 'GWETTOP', 'HFLUX', 'LAI', 'LWI', 'LWGNT', 'LWTUP', 'PARDF', 
    'PARDR', 'PBLH', 'PRECANV', 'PRECCON', 'PRECLSC', 'PRECSNO', 'PRECTOT', 
    'QV2M', 'SEAICE00', 'SEAICE10', 'SEAICE20', 'SEAICE30', 'SEAICE40', 
    'SEAICE50', 'SEAICE60', 'SEAICE70', 'SEAICE80', 'SEAICE90', 'SLP', 
    'SNODP', 'SNOMAS', 'SWGDN', 'TO3', 'TROPPT', 'TS', 'T2M', 'U10M', 
    'USTAR', 'V10M', 'Z0M', 'T10M', 'Q850'
]

# ------------------------------------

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

def process_one_day(date_info, EC_path, MERRA2_path, GC_other_path):
    """
    处理单天数据的函数，用于多进程调用
    """
    year, mon, day = date_info
    date_str = f"{year}{mon:02d}{day:02d}"  # 优化字符串格式化
    
    try:
        # 1. Read EC Data
        with nc.Dataset(os.path.join(EC_path, f'TF-GC-inputdata-EC-{date_str}-ec_gc_nan.nc'), 'r') as f:
            ec_cal = f['EC_cal'][:] # [time, lon, lat, height] check dims
            ec_gc = f['EC_gc'][:]
            lon = f['lon'][:]
            lat = f['lat'][:]
            al = f['al'][:]
        
        ec_residual = calculate_residual_with_nan(ec_gc, ec_cal)

        # 2. Read MERRA2 More Layer
        MERRA2_ML_data = []
        with nc.Dataset(os.path.join(MERRA2_path, f'resample-MERRA2-{date_str}.nc'), 'r') as f, \
             nc.Dataset(os.path.join(GC_other_path, f'resample-GC-other-morelayer-{date_str}.nc'), 'r') as f2, \
             nc.Dataset(os.path.join(EC_path, f'TF-GC-inputdata-EC-{date_str}-ec_gc.nc'), 'r') as f3:
            
            # 使用列表推导式加速读取
            MERRA2_ML_data.extend([f[name][:] for name in VAR_NAME_ML])
            MERRA2_ML_data.extend([f2[name][:] for name in VAR_NAME_ML_2])
            
            # 注意：这里维持你原本的 transpose 逻辑
            # f3['EC_gc'] shape usually (T, Lon, Lat, Lev)? 需要确认你的原始维度顺序
            # 假设原始是 (Time, Lon, Lat, Level)，你做 transpose(0,3,2,1) -> (Time, Level, Lat, Lon)
            # 请确保这里的 transpose 逻辑是你想要的
            ec_gc_f3 = f3['EC_gc'][:]
            MERRA2_ML_data.append(ec_gc_f3.transpose(0, 3, 2, 1))

        MERRA2_ML_data = np.array(MERRA2_ML_data)

        # 3. Read MERRA2 Single Layer
        with nc.Dataset(os.path.join(MERRA2_path, f'resample-single-MERRA2-{date_str}.nc'), 'r') as f:
            MERRA2_SL_data = np.array([f[name][:] for name in VAR_NAME_SL])

        # 4. Data Expansion (Tile) & Calculation
        # 计算昼夜
        dn = create_24h_daynight_grid_vectorized(lon)
        
        # 扩展维度以匹配 ec_residual
        # ec_residual shape: (Time, Lon, Lat, Level) ? 或者是 (Time, Lat, Lon, Level)? 
        # 你代码里的 tile 逻辑是：
        # lon_new = np.tile(lon,(ec_residual.shape[0],1,1))
        # 这意味着 lon 原始是 (Lat, Lon) 或类似的 2D? 还是 1D?
        # 假设 lon 是 (Lon, Lat) 2D 网格
        
        T_dim = ec_residual.shape[0]
        
        lon_new = np.tile(lon, (T_dim, 1, 1))
        lat_new = np.tile(lat, (T_dim, 1, 1))
        al_new = np.tile(al, (T_dim, ec_residual.shape[1], ec_residual.shape[2])) # 注意这里维度的匹配
        
        # 返回这一天的数据包
        return {
            "ec_residual": ec_residual,
            "lon": lon_new,
            "lat": lat_new,
            "al": al_new,
            "mon": mon,
            "dn": dn,
            "MERRA2_ML": MERRA2_ML_data,
            "MERRA2_SL": MERRA2_SL_data,
            "success": True
        }

    except FileNotFoundError:
        print(f"File not found for date: {date_str}")
        return {"success": False}
    except Exception as e:
        print(f"Error processing {date_str}: {e}")
        return {"success": False}

def get_data_parallel(YEAR, EC_path, MERRA2_path, GC_other_path):
    # 1. 生成所有需要处理的日期任务列表
    date_tasks = []
    for year in YEAR:
        # 使用 calendar 库或简单的逻辑生成日期，这里沿用你的逻辑简化版
        for mon in range(1, 13):
            # 简单的月份天数判断 (不依赖 calendar 库以减少依赖)
            if mon in [1, 3, 5, 7, 8, 10, 12]: daynum = 31
            elif mon in [4, 6, 9, 11]: daynum = 30
            else:
                if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0): daynum = 29
                else: daynum = 28
            
            for day in range(1, daynum + 1):
                date_tasks.append((year, mon, day))
    
    print(f"Total days to process: {len(date_tasks)}")

    # 2. 多进程并行处理
    # 使用 CPU 核心数 - 2 既能保证速度，又不会卡死系统
    num_workers = max(1, multiprocessing.cpu_count() - 2) 
    print(f"Using {num_workers} processes...")

    # 固定路径参数
    worker_func = partial(process_one_day, EC_path=EC_path, MERRA2_path=MERRA2_path, GC_other_path=GC_other_path)

    results = []
    # 使用 imap_unordered 可能更快，但我用 list 保持顺序方便 debug，
    # 若内存不够大，建议分批处理，但针对你的数据量一次性读应该还可以（只要内存>64G）
    with multiprocessing.Pool(num_workers) as pool:
        # 使用 tqdm 显示进度条（如果安装了的话），没有则直接 map
        try:
            from tqdm import tqdm
            results = list(tqdm(pool.imap(worker_func, date_tasks), total=len(date_tasks)))
        except ImportError:
            results = pool.map(worker_func, date_tasks)

    # 3. 聚合数据
    # 过滤失败的数据
    valid_results = [r for r in results if r['success']]
    
    if not valid_results:
        raise ValueError("No valid data found!")

    print("Concatenating data...")
    
    # 提取各个变量并堆叠
    # 注意：这里使用 list comprehension + np.concatenate/stack
    
    train_ec_rd = np.array([r['ec_residual'] for r in valid_results])
    train_lon = np.array([r['lon'] for r in valid_results])
    train_lat = np.array([r['lat'] for r in valid_results])
    train_al = np.array([r['al'] for r in valid_results])
    train_dn = np.array([r['dn'] for r in valid_results])
    
    # ML data 原始维度: (N_days, N_vars, D1, D2, D3, D4) -> 需要 transpose
    train_MERRA2_ML_data = np.array([r['MERRA2_ML'] for r in valid_results])
    # 你的原始 transpose: (0, 2, 5, 4, 3, 1) -> (Days, Vars, Time, Lon, Lat, Level) ???
    # 在原代码里: append 后做了 np.transpose(..., (0, 2, 5, 4, 3, 1))
    # 这里 train_MERRA2_ML_data 形状是 (Days, Vars, D2, D3, D4, D5)
    # 我们需要在最后统一做 transpose
    
    train_MERRA2_SL_data = np.array([r['MERRA2_SL'] for r in valid_results])
    
    train_mon = np.array([r['mon'] for r in valid_results])

    # ---------------------------------------------------------
    # 以下是你原来的后处理逻辑 (Reshape & Filter)
    # ---------------------------------------------------------

    # 这里的 transpose 参数你需要根据你的数据维度仔细核对
    # 原代码: np.transpose(np.array(train_MERRA2_ML_data),(0, 2, 5, 4, 3, 1))
    # 现在的 train_MERRA2_ML_data 第一维是 Days (0)，第二维是 Vars (1)，后面是单天的维度
    train_MERRA2_ML_data = np.transpose(train_MERRA2_ML_data, (0, 2, 5, 4, 3, 1))
    train_MERRA2_SL_data = np.transpose(train_MERRA2_SL_data, (0, 2, 4, 3, 1))

    # Month tiling
    train_mon = np.tile(
        train_mon.reshape(-1, 1, 1, 1),  
        (1, train_ec_rd.shape[1], train_ec_rd.shape[2], train_ec_rd.shape[3])
    )

    # Flatten / Reshape to 2D
    train_ec_rd_2d = train_ec_rd.reshape(-1, 23)
    train_lon_2d = train_lon.reshape(-1)
    train_lat_2d = train_lat.reshape(-1)
    train_al_2d = train_al.reshape(-1, 23)
    train_mon_2d = train_mon.reshape(-1)
    train_dn_2d = train_dn.reshape(-1)
    
    # 这里的 reshape 参数也要注意
    train_MERRA2_ML_data_2d = train_MERRA2_ML_data.reshape(-1, 23, train_MERRA2_ML_data.shape[5])
    train_MERRA2_SL_data_2d = train_MERRA2_SL_data.reshape(-1, train_MERRA2_SL_data.shape[4])

    # Filtering NaNs (Vectorized filtering is fast)
    print("Filtering NaNs...")
    valid_indices = ~np.all(np.isnan(train_ec_rd_2d), axis=1) # Boolean mask
    
    filtered_train_ec_rd_2d = train_ec_rd_2d[valid_indices]
    filtered_train_lon_2d   = train_lon_2d[valid_indices].reshape(-1,1)
    filtered_train_lat_2d   = train_lat_2d[valid_indices].reshape(-1,1)
    filtered_train_al_2d    = train_al_2d[valid_indices][:,:, np.newaxis]
    filtered_train_mon_2d   = train_mon_2d[valid_indices].reshape(-1,1)
    filtered_train_dn_2d    = train_dn_2d[valid_indices].reshape(-1,1)
    filtered_train_MERRA2_ML_data_2d = train_MERRA2_ML_data_2d[valid_indices]
    filtered_train_MERRA2_SL_data_2d = train_MERRA2_SL_data_2d[valid_indices]

    height_id = torch.arange(filtered_train_ec_rd_2d.shape[1]).repeat(filtered_train_ec_rd_2d.shape[0],1)
    mask = (~np.isnan(filtered_train_ec_rd_2d)).astype(np.int32)

    original_shape = train_ec_rd.shape
    valid_mask = valid_indices 

    return (filtered_train_MERRA2_ML_data_2d, 
            filtered_train_MERRA2_SL_data_2d, 
            filtered_train_ec_rd_2d, 
            mask, 
            filtered_train_al_2d, 
            height_id, 
            filtered_train_lat_2d, 
            filtered_train_lon_2d, 
            filtered_train_dn_2d, 
            filtered_train_mon_2d,
            original_shape, 
            valid_mask)

if __name__=="__main__":
    # Windows下必须加这行，Linux下建议加
    multiprocessing.set_start_method('spawn', force=True)

    EC_path = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC_elevation/'
    MERRA2_path = '/data2/jjxiong/MERRA2_resample_v2_elevation/'
    GC_other_path = '/data2/jjxiong/GC/jjxiong-GC-other-elevation/'
    
    # ##########################-------train----------#######################
    print("Starting Training Data Processing...")
    YEAR = [2017, 2018]
    data_tuple = get_data_parallel(YEAR, EC_path, MERRA2_path, GC_other_path)
    
    (x_profile, x_global, target, mask, height_value, height_id, 
     lat, lon, daynight, month, original_shape, valid_mask) = data_tuple

    print("Converting to Tensors...")
    train_data = {
        "x_profile": torch.from_numpy(x_profile).float(),
        "x_global": torch.from_numpy(x_global).float(),
        "target": torch.from_numpy(target).float(),
        "mask": torch.from_numpy(mask).bool(),
        "height_value": torch.from_numpy(height_value).float(),
        "height_id": height_id.long(),
        "lat": torch.from_numpy(lat).float(),
        "lon": torch.from_numpy(lon).float(),
        "daynight": torch.from_numpy(daynight).long(),
        "month": torch.from_numpy(month).long(),
        "original_shape": original_shape,
        "valid_mask": valid_mask
    }
    
    save_dir = "/data2/jjxiong/TF_GC_inputdata/train_var2"
    os.makedirs(save_dir, exist_ok=True)
    torch.save(train_data, os.path.join(save_dir, "train_data_exp23.pt"))
    print("✅ 训练数据已保存完成！")

    # ##########################-------val----------#######################
    print("Starting Validation Data Processing...")
    YEAR = [2019]
    # 清理内存 (Optional, python GC usually handles it but explicit del helps)
    del train_data, x_profile, x_global, target, mask
    import gc
    gc.collect()

    data_tuple_val = get_data_parallel(YEAR, EC_path, MERRA2_path, GC_other_path)
    (x_profile1, x_global1, target1, mask1, height_value1, height_id1, 
     lat1, lon1, daynight1, month1, original_shape1, valid_mask1) = data_tuple_val

    val_data = {
        "x_profile": torch.from_numpy(x_profile1).float(),
        "x_global": torch.from_numpy(x_global1).float(),
        "target": torch.from_numpy(target1).float(),
        "mask": torch.from_numpy(mask1).bool(),
        "height_value": torch.from_numpy(height_value1).float(),
        "height_id": height_id1.long(),
        "lat": torch.from_numpy(lat1).float(),
        "lon": torch.from_numpy(lon1).float(),
        "daynight": torch.from_numpy(daynight1).long(),
        "month": torch.from_numpy(month1).long(),
        "original_shape": original_shape1,
        "valid_mask": valid_mask1
    }
    torch.save(val_data, os.path.join(save_dir, "val_data_exp23.pt"))
    print("✅ 验证数据已保存完成！")
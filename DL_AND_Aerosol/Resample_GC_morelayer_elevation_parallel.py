# ------------------------------------

# @ project     :Resample_GC
# @ Author      :JJXiong
# @ EndTime     :2025/12/01
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import traceback

# ------------------------------------

def get_v_grid():
    # 确保路径正确
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel47.txt","r",encoding="gbk") as f:
        data=f.readlines()
    edg=data[::2]
    cen=data[1::2]
    EDG=[]
    CEN=[]
    for i in edg:
        i=i[35:41]
        EDG.append(float(i))
    for i in cen:
        i=i[35:41]
        CEN.append(float(i))
    # 确保返回的是从小到大的高度序列 (Surface -> TOA)
    return np.array(EDG[::-1]), np.array(CEN[::-1])

def get_mod_day_altitude_AGL(year, mon, day, path):
    """
    计算相对地面高度 (AGL)
    """
    timen = f"{year}-{mon}-{day}"
    date = datetime.strptime(timen, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    filename = f"GEOSChem.StateMet.{c[0]}{c[1]}{c[2]}_0000z.nc4"
    
    with nc.Dataset(path + filename, "r") as data:
        T = np.array(data["Met_T"])
        pressure = np.array(data["Met_PMID"])
        surface_pressure = np.array(data["Met_PSC2WET"])
        sur_t = np.array(data["Met_TS"])
        
    altitude = np.zeros_like(pressure)
    
    # 1. 计算第一层高度 (AGL)
    altitude[:,0,:,:] = (sur_t/0.0065)*(1-(pressure[:,0,:,:]/surface_pressure)**((0.0065*287)/9.80665))
    
    # 2. 累加后续层
    for i in range(1, 47):
        tem = (T[:,i-1,:,:]/0.0065)*(1-(pressure[:,i,:,:]/pressure[:,i-1,:,:])**((0.0065*287)/9.80665))
        altitude[:,i,:,:] = altitude[:,i-1,:,:] + tem
        
    # [关键] 纯 AGL 高度，不加 Surface Height
    return np.array(altitude) / 1000

def get_latlon_indices(lat, lon, lat_range, lon_range):
    """
    预先计算经纬度索引，避免读取整个文件
    """
    lon_min, lon_max = lon_range
    if lon_max < lon_min:
        lon_mask = (lon >= lon_min) | (lon <= lon_max)
    else:
        lon_mask = (lon >= lon_min) & (lon <= lon_max)
    
    lat_mask = (lat >= lat_range[0]) & (lat <= lat_range[1])
    
    if not np.any(lat_mask) or not np.any(lon_mask):
        raise ValueError(f"No data in range Lat:{lat_range} Lon:{lon_range}")
    
    lat_indices = np.where(lat_mask)[0]
    lon_indices = np.where(lon_mask)[0]
    
    return lat_indices, lon_indices

def get_GC_var_day(PATH, year, mon, day, lat_range=(26, 54), lon_range=(-130, -70)):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')

    var_mapping = {
        "AerosolMass": ['AerMassSO4', 'AerMassBC', 'AerMassPOA', 'AerMassOPOA', 'AerMassNIT', 'AerMassNH4', 'AerMassSAL', 'AerMassLVOCOA', 'AerMassSOAIE', 'AerMassSOAGX', 'AerMassHMS', 'TotalOA', 'PM25', 'PM10'],
        "Aerosols": ['AerSurfAreaHyg_SO4', 'AerSurfAreaHyg_OCPI', 'AerSurfAreaHyg_BCPI', 'AerSurfAreaHyg_SALA', 'AerHygroscopicGrowth_SO4', 'AerHygroscopicGrowth_OCPI', 'AerHygroscopicGrowth_SALA', 'AODHyg532nm_SO4', 'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODHyg532nm_SALA', 'AODDust', 'Chem_WetAeroRadiSULF', 'Chem_WetAeroRadiOC', 'Chem_WetAeroRadiBC', 'Chem_WetAeroAreaSULF', 'Chem_WetAeroAreaOC', 'Chem_WetAeroAreaBC', 'Chem_AeroRadiSULF', 'Chem_AeroRadiOC', 'Chem_AeroRadiBC', 'Chem_AeroRadiMDUST1', 'Chem_AeroAreaSULF', 'Chem_AeroAreaOC', 'Chem_AeroAreaBC', 'Chem_AeroAreaMDUST1'],
        "SpeciesConc": ['SpeciesConc_SO2', 'SpeciesConc_H2O2', 'SpeciesConc_O3', 'SpeciesConc_NO', 'SpeciesConc_NO2', 'SpeciesConc_HNO3', 'SpeciesConc_NH3', 'SpeciesConc_CO', 'SpeciesConc_CH2O', 'SpeciesConc_HO2', 'SpeciesConc_OH', 'SpeciesConc_ISOP', 'SpeciesConc_MVK', 'SpeciesConc_MACR', 'SpeciesConc_MTPA', 'SpeciesConc_LIMO', 'SpeciesConc_TOLU', 'SpeciesConc_XYLE', 'SpeciesConc_BENZ', 'SpeciesConc_SOAGX', 'SpeciesConc_SOAS', 'SpeciesConc_HMS', 'SpeciesConc_HCOOH', 'SpeciesConc_MSA', 'SpeciesConc_DMS']
    }

    variables = {}
    lat_subset, lon_subset = None, None
    
    # 1. 先读取一次坐标，确定切片索引
    sample_file = PATH + f'GEOSChem.AerosolMass.{c[0]}{c[1]}{c[2]}_0000z.nc4'
    with nc.Dataset(sample_file, 'r') as f:
        lat = f["lat"][:]
        lon = f["lon"][:]
        lat_idx, lon_idx = get_latlon_indices(lat, lon, lat_range, lon_range)
        
        # 保存切片后的坐标
        lat_subset = lat[lat_idx]
        lon_subset = lon[lon_idx]
        
        # 创建切片对象 (slice object)，用于高效读取
        # 假设维度顺序是 (time, lev, lat, lon)
        # 注意: 你的代码里有些是 [:][:, 1:24, :, :]，这里我们统一读取所有层，后续重采样处理
        lat_s, lat_e = lat_idx[0], lat_idx[-1] + 1
        lon_s, lon_e = lon_idx[0], lon_idx[-1] + 1

    # 2. 按需读取变量 (Memory Efficient)
    for kind, var_list in var_mapping.items():
        file_path = PATH + f'GEOSChem.{kind}.{c[0]}{c[1]}{c[2]}_0000z.nc4'
        with nc.Dataset(file_path, 'r') as f:
            for var_name in var_list:
                # 只读取特定区域，极大地节省内存
                # 注意：这里假设文件维度是 (time, lev, lat, lon)
                # 你的原代码里跳过了第0层 ([:, 1:24])，这里建议读全部层交给重采样逻辑去分箱
                # 如果你确定只需要 1:24，可以在这里改，但为了匹配全层高度，建议读全部
                variables[var_name] = f[var_name][:, :, lat_s:lat_e, lon_s:lon_e]

    # 获取高度网格中心用于占位 (虽然实际输出不用它)
    _, altitule = get_v_grid()
    
    return (
        lat_subset, 
        lon_subset, 
        altitule,
        # 按顺序解包
        *[variables[var] for var in var_mapping["AerosolMass"]],
        *[variables[var] for var in var_mapping["Aerosols"]],
        *[variables[var] for var in var_mapping["SpeciesConc"]]
    )

def resample_multiple_vars(year, mon, day, path, var_dict, lat_subset, lon_subset, target_edg):
    """
    向量化重采样，速度极大提升
    """
    # 1. 获取全球高度场 (AGL)
    full_al = get_mod_day_altitude_AGL(year, mon, day, path) # (24, 47, global_lat, global_lon)
    
    # 2. 裁剪高度场 (必须和变量的裁剪范围完全一致)
    sample_file = path + f"GEOSChem.StateMet.{year}{mon:02d}{day:02d}_0000z.nc4"
    with nc.Dataset(sample_file) as f:
        lat = f['lat'][:]
        lon = f['lon'][:]
        lat_idx, lon_idx = get_latlon_indices(lat, lon, lat_range=(26, 54), lon_range=(-130, -70))
        lat_s, lat_e = lat_idx[0], lat_idx[-1] + 1
        lon_s, lon_e = lon_idx[0], lon_idx[-1] + 1
        
    al_subset = full_al[:, :, lat_s:lat_e, lon_s:lon_e] # (24, 47, n_lat, n_lon)

    # 3. 准备输出容器
    target_lev_num = len(target_edg) - 1
    shape = al_subset.shape 
    n_time, n_lev_src, n_lat, n_lon = shape
    
    # 初始化
    resampled_vars = {name: np.zeros((n_time, target_lev_num, n_lat, n_lon), dtype=np.float32) 
                      for name in var_dict.keys()}
    count = np.zeros((n_time, target_lev_num, n_lat, n_lon), dtype=np.float32)

    print(f"正在重采样 {len(var_dict)} 个变量 (Vectorized)...")
    
    # 4. 向量化分箱 (Vectorized Binning)
    # 利用 np.searchsorted 快速找到每个点所属的目标层索引
    # target_edg 必须是单调递增的
    
    # 遍历原始层 (src_k)
    for k in range(n_lev_src):
        h = al_subset[:, k, :, :] # 当前层的高度场 (time, lat, lon)
        
        # 找到 h 在 target_edg 中的插入位置
        # indices = 0 说明 h < edg[0] (地下/错误)
        # indices = 1 说明 edg[0] <= h < edg[1] (属于第0层)
        # indices = N 说明 h >= edg[N] (超出最高层)
        inds = np.searchsorted(target_edg, h, side='right')
        
        # 我们只关心落在 1 到 target_lev_num 之间的索引
        # 对应的目标层索引是 inds - 1
        valid_mask = (inds > 0) & (inds <= target_lev_num)
        
        # 获取有效的目标层索引
        target_indices = inds[valid_mask] - 1
        
        # 对应的 Time, Lat, Lon 坐标
        # 使用 np.where 获取 valid_mask 为 True 的坐标
        t_idx, lat_idx, lon_idx = np.where(valid_mask)
        
        # 累加数据
        # 注意：这里利用了高级索引 (Advanced Indexing)
        count[t_idx, target_indices, lat_idx, lon_idx] += 1
        
        for name, data in var_dict.items():
            # data[:, k, :, :] 是原始第 k 层的数据
            src_values = data[:, k, :, :][valid_mask]
            resampled_vars[name][t_idx, target_indices, lat_idx, lon_idx] += src_values

    # 5. 平均
    with np.errstate(divide='ignore', invalid='ignore'):
        c_masked = count
        c_masked[c_masked == 0] = np.nan # 防止除0
        
        for name in resampled_vars.keys():
            resampled_vars[name] = resampled_vars[name] / c_masked
            # 如果需要填充0而不是nan，取消下面注释
            # resampled_vars[name] = np.nan_to_num(resampled_vars[name], nan=0.0)

    return resampled_vars

def save_resample_GC(path, outpath, year, mon, day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    # ... (前面的 mapping 定义保持不变) ...
    # 为了节省篇幅，这里直接调用修改后的 get_GC_var_day
    
    # 1. 获取数据
    result = get_GC_var_day(path, year, mon, day)
    lat_subset, lon_subset, _ = result[:3] # 这里不需要原来的 altitule 了
    all_vars = result[3:]
    
    # 重建 var_dict
    var_dict = {}
    
    # 重新定义 mapping 列表 (必须与 get_GC_var_day 顺序完全一致)
    aerosolmass_vars = ['AerMassSO4', 'AerMassBC', 'AerMassPOA', 'AerMassOPOA', 'AerMassNIT', 'AerMassNH4', 'AerMassSAL', 'AerMassLVOCOA', 'AerMassSOAIE', 'AerMassSOAGX', 'AerMassHMS', 'TotalOA', 'PM25', 'PM10']
    aerosols_vars = ['AerSurfAreaHyg_SO4', 'AerSurfAreaHyg_OCPI', 'AerSurfAreaHyg_BCPI', 'AerSurfAreaHyg_SALA', 'AerHygroscopicGrowth_SO4', 'AerHygroscopicGrowth_OCPI', 'AerHygroscopicGrowth_SALA', 'AODHyg532nm_SO4', 'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODHyg532nm_SALA', 'AODDust', 'Chem_WetAeroRadiSULF', 'Chem_WetAeroRadiOC', 'Chem_WetAeroRadiBC', 'Chem_WetAeroAreaSULF', 'Chem_WetAeroAreaOC', 'Chem_WetAeroAreaBC', 'Chem_AeroRadiSULF', 'Chem_AeroRadiOC', 'Chem_AeroRadiBC', 'Chem_AeroRadiMDUST1', 'Chem_AeroAreaSULF', 'Chem_AeroAreaOC', 'Chem_AeroAreaBC', 'Chem_AeroAreaMDUST1']
    speciesconc_vars = ['SpeciesConc_SO2', 'SpeciesConc_H2O2', 'SpeciesConc_O3', 'SpeciesConc_NO', 'SpeciesConc_NO2', 'SpeciesConc_HNO3', 'SpeciesConc_NH3', 'SpeciesConc_CO', 'SpeciesConc_CH2O', 'SpeciesConc_HO2', 'SpeciesConc_OH', 'SpeciesConc_ISOP', 'SpeciesConc_MVK', 'SpeciesConc_MACR', 'SpeciesConc_MTPA', 'SpeciesConc_LIMO', 'SpeciesConc_TOLU', 'SpeciesConc_XYLE', 'SpeciesConc_BENZ', 'SpeciesConc_SOAGX', 'SpeciesConc_SOAS', 'SpeciesConc_HMS', 'SpeciesConc_HCOOH', 'SpeciesConc_MSA', 'SpeciesConc_DMS']
    
    all_names = aerosolmass_vars + aerosols_vars + speciesconc_vars
    for i, name in enumerate(all_names):
        var_dict[name] = all_vars[i]

    # 2. 获取目标网格
    target_edg, target_cen = get_v_grid()
    
    # 3. 重采样
    resampled_data_dict = resample_multiple_vars(
        year, mon, day, path, 
        var_dict, 
        lat_subset, lon_subset, 
        target_edg
    )
    
    # 4. 保存
    f = nc.Dataset(outpath + f'resample-GC-other-morelayer-{c[0]}{c[1]}{c[2]}' + '.nc', 'w', format='NETCDF4')
    
    # 维度定义 - [关键修改] 使用真实数据的 shape，而不是 txt 文件的长度
    # 这样更安全
    sample_data = next(iter(resampled_data_dict.values()))
    n_time, n_alt, n_lat, n_lon = sample_data.shape
    
    f.createDimension('lon', n_lon)
    f.createDimension('lat', n_lat)
    f.createDimension('altitude', n_alt) # 这里由数据决定，通常是 47
    f.createDimension('time', n_time)

    # 坐标
    lon_var = f.createVariable('lon', 'f4', dimensions='lon')
    lat_var = f.createVariable('lat', 'f4', dimensions='lat')
    al_var = f.createVariable('al', 'f4', dimensions='altitude')
    
    lon_var[:] = lon_subset
    lat_var[:] = lat_subset
    # 保存对应的中心高度
    # 注意：如果 target_cen 长度与 n_alt 不一致，说明 txt 文件定义和实际分箱结果不一致，这里做个切片保护
    al_var[:] = target_cen[:n_alt] 

    # 变量
    for var_name in all_names:
        var_data = resampled_data_dict[var_name]
        nc_var = f.createVariable(var_name, 'f4', dimensions=('time', 'altitude', 'lat', 'lon'))
        nc_var[:] = var_data
    
    f.close()

def process_single_day(args):
    """
    处理单日数据的函数，用于并行化
    """
    path, outpath, year, mon, day = args
    try:
        save_resample_GC(path, outpath, year, mon, day)
        return f"SUCCESS: {year}-{mon:02d}-{day:02d} saved successfully"
    except Exception as e:
        error_msg = f"ERROR: {year}-{mon:02d}-{day:02d} failed - {str(e)}"
        print(error_msg)
        # 打印详细错误信息用于调试
        traceback.print_exc()
        return error_msg

def generate_date_tasks(path, outpath, years):
    """
    生成所有要处理的任务列表
    """
    tasks = []
    for year in years:
        for mon in range(1, 13):
            if mon in [1, 3, 5, 7, 8, 10, 12]:
                daynum = 31
            elif mon in [4, 6, 9, 11]:
                daynum = 30
            else:
                # 修正闰年判断逻辑
                if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0):
                    daynum = 29
                else:
                    daynum = 28
            for day in range(1, daynum + 1):
                tasks.append((path, outpath, year, mon, day))
    return tasks

def main_parallel():
    """
    并行处理主函数
    """
    path = '/data3/jjxiong/GEOS-OUTPUT/'
    outpath = '/data2/jjxiong/GC/jjxiong-GC-other-elevation-NA/'
    years = [2018]  # 可以扩展为多个年份
    
    # 生成所有任务
    tasks = generate_date_tasks(path, outpath, years)
    total_tasks = len(tasks)
    
    print(f"开始并行处理 {total_tasks} 天的数据...")
    print(f"输入路径: {path}")
    print(f"输出路径: {outpath}")
    print(f"处理年份: {years}")
    
    # 根据CPU核心数设置进程数，留出一些资源给系统
    max_workers = min(os.cpu_count() - 2, 20)  # 限制最大进程数，避免资源耗尽
    if max_workers < 1:
        max_workers = 1
    
    print(f"使用 {max_workers} 个进程并行处理")
    
    success_count = 0
    error_count = 0
    
    # 使用进程池并行处理
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_task = {executor.submit(process_single_day, task): task for task in tasks}
        
        # 实时显示处理进度
        for i, future in enumerate(as_completed(future_to_task), 1):
            task = future_to_task[future]
            result = future.result()
            
            if result.startswith("SUCCESS"):
                success_count += 1
                status = "✓"
            else:
                error_count += 1
                status = "✗"
            
            # 显示进度
            progress = f"[{i}/{total_tasks}] {status} {result}"
            print(progress)
    
    # 输出统计信息
    print('\n' + '='*50)
    print(f"处理完成!")
    print(f"成功: {success_count} 天")
    print(f"失败: {error_count} 天")
    print(f"总计: {total_tasks} 天")
    print('----------!!!resample completed!!!----------')

def main_serial():
    """
    串行处理版本（备用）
    """
    path = '/data3/jjxiong/GEOS-OUTPUT/'
    outpath = '/data2/jjxiong/GC/jjxiong-GC-other-elevation/'
    
    save_resample_GC(path, outpath, 2017, 1, 1)
    #for year in [2017]:
    #    for mon in range(1,13):
    #        if mon in [1, 3, 5, 7, 8, 10, 12]:
    #            daynum = 31
    #        elif mon in [4, 6, 9, 11]:
    #            daynum = 30
    #        else:
    #            # 修正闰年判断逻辑
    #            if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0):
    #                daynum = 29
    #            else:
    #                daynum = 28
    #        for day in range(1,daynum+1):
    #            try:
    #                save_resample_GC(path, outpath, year, mon, day)
    #                print(f"{year}-{mon:02d}-{day:02d}" + ' saved successfully')
    #            except Exception as e:
    #                print(f"{year}-{mon:02d}-{day:02d} failed: {e}")
    #                continue
                   
    print('----------!!!resample completed!!!----------')

if __name__=="__main__":
    # 选择并行版本（推荐）或串行版本
    main_parallel()  # 使用并行处理
    
    # 如果需要使用串行版本，取消下面的注释
    #main_serial()
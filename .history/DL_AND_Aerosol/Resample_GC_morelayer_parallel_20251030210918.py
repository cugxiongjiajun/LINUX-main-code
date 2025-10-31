# ------------------------------------

# @ project     :Resample_GC
# @ Author      :JJXiong
# @ EndTime     :2025/10/30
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
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel72.txt","r",encoding="gbk") as f:
        lev_al = f.readlines()
    edg=lev_al[::2]
    cen=lev_al[1::2]
    EDG=[]
    CEN=[]
    for i in edg:
        i=i[35:41]
        EDG.append(float(i))
    for i in cen:
        i=i[35:41]
        CEN.append(float(i))
    return np.array(CEN[::-1])

def extract_var_by_latlon_robust(lat, lon, var, lat_range, lon_range, return_indices=False):
    """
    更健壮的版本，处理各种边界情况
    """
    
    # 处理经度环绕（如果经度范围跨越 180°）
    lon_min, lon_max = lon_range
    if lon_max < lon_min:
        # 处理如 (170, -170) 的情况
        lon_mask = (lon >= lon_min) | (lon <= lon_max)
    else:
        lon_mask = (lon >= lon_min) & (lon <= lon_max)
    
    lat_mask = (lat >= lat_range[0]) & (lat <= lat_range[1])
    
    # 检查是否有数据在范围内
    if not np.any(lat_mask) or not np.any(lon_mask):
        raise ValueError(f"在纬度范围 {lat_range} 和经度范围 {lon_range} 内没有找到数据")
    
    # 提取连续的区域（避免布尔索引产生不连续切片）
    lat_indices = np.where(lat_mask)[0]
    lon_indices = np.where(lon_mask)[0]
    
    # 确保索引是连续的
    if len(lat_indices) > 0 and len(lon_indices) > 0:
        lat_start, lat_end = lat_indices[0], lat_indices[-1] + 1
        lon_start, lon_end = lon_indices[0], lon_indices[-1] + 1
        
        var_subset = var[:, :, lat_start:lat_end, lon_start:lon_end]
        lat_subset = lat[lat_start:lat_end]
        lon_subset = lon[lon_start:lon_end]
    else:
        var_subset = np.array([])
        lat_subset = np.array([])
        lon_subset = np.array([])
    
    if return_indices:
        return var_subset, lat_subset, lon_subset, (lat_start, lat_end), (lon_start, lon_end)
    else:
        return var_subset, lat_subset, lon_subset

def get_GC_var_day(PATH,year,mon,day,lat_range = (0, 60), lon_range= (70, 150)):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')

    var_mapping = {
    "AerosolMass": [
        # --- 主要气溶胶质量组分 ---
        'AerMassSO4',     # 硫酸盐气溶胶质量浓度
        'AerMassBC',      # 黑碳
        'AerMassPOA',     # 一次有机碳
        'AerMassOPOA',    # 氧化有机碳
        'AerMassNIT',     # 硝酸盐
        'AerMassNH4',     # 铵盐
        'AerMassSAL',     # 海盐
        'AerMassLVOCOA',  # 长链挥发有机物氧化物
        'AerMassSOAIE',   # 异戊二烯SOA
        'AerMassSOAGX',   # 萜烯/芳香族SOA
        'AerMassHMS',     # 含硫羟甲磺酸盐
        'TotalOA',        # 总有机气溶胶
        'PM25',           # PM2.5质量浓度
        'PM10'            # PM10质量浓度
    ],

    "Aerosols": [
        # --- 表面积和吸湿性质 ---
        'AerSurfAreaHyg_SO4',
        'AerSurfAreaHyg_OCPI',
        'AerSurfAreaHyg_BCPI',
        'AerSurfAreaHyg_SALA',
        'AerHygroscopicGrowth_SO4',
        'AerHygroscopicGrowth_OCPI',
        'AerHygroscopicGrowth_SALA',

        # --- 光学性质 ---
        'AODHyg532nm_SO4',
        'AODHyg532nm_OCPI',
        'AODHyg532nm_BCPI',
        'AODHyg532nm_SALA',
        'AODDust',

        # --- 湿气溶胶辐射和面积效应（关键层过程）---
        'Chem_WetAeroRadiSULF',
        'Chem_WetAeroRadiOC',
        'Chem_WetAeroRadiBC',
        'Chem_WetAeroAreaSULF',
        'Chem_WetAeroAreaOC',
        'Chem_WetAeroAreaBC',

        # --- 干气溶胶辐射性质 ---
        'Chem_AeroRadiSULF',
        'Chem_AeroRadiOC',
        'Chem_AeroRadiBC',
        'Chem_AeroRadiMDUST1',
        'Chem_AeroAreaSULF',
        'Chem_AeroAreaOC',
        'Chem_AeroAreaBC',
        'Chem_AeroAreaMDUST1'
    ],

    "SpeciesConc": [
        # --- 核心无机气体组分 ---
        'SpeciesConc_SO2',     # 氧化硫前体
        'SpeciesConc_H2O2',    # 主要氧化剂之一
        'SpeciesConc_O3',      # 臭氧（气相氧化关键）
        'SpeciesConc_NO',      # 氮氧化物
        'SpeciesConc_NO2',
        'SpeciesConc_HNO3',    # 硝酸
        'SpeciesConc_NH3',     # 氨
        'SpeciesConc_CO',      # CO（间接氧化能力代理）
        'SpeciesConc_CH2O',    # 甲醛（光化学活性代理）
        'SpeciesConc_HO2',
        'SpeciesConc_OH',

        # --- 二次有机气溶胶（SOA）前体 ---
        'SpeciesConc_ISOP',    # 异戊二烯
        'SpeciesConc_MVK',     # 异戊二烯氧化物
        'SpeciesConc_MACR',
        'SpeciesConc_MTPA',    # 单萜类产物
        'SpeciesConc_LIMO',    # 萜烯类产物
        'SpeciesConc_TOLU',    # 芳香族前体
        'SpeciesConc_XYLE',    # 二甲苯等芳香族
        'SpeciesConc_BENZ',    # 苯
        'SpeciesConc_SOAGX',   # 模拟萜烯SOA组分
        'SpeciesConc_SOAS',    # 模拟萜烯/芳香族SOA组分

        # --- 特殊含硫/含氧溶解性组分 ---
        'SpeciesConc_HMS',     # 羟甲磺酸盐（云内反应重要）
        'SpeciesConc_HCOOH',   # 甲酸（湿化学重要）
        'SpeciesConc_MSA',     # 甲磺酸（DMS氧化链）
        'SpeciesConc_DMS'      # 海洋源SO₂前体
    ]
}

    variables = {}
    lat, lon = None, None

    for kind, var_list in var_mapping.items():
        file_path = PATH + f'GEOSChem.{kind}.{c[0]}{c[1]}{c[2]}_0000z.nc4'
        with nc.Dataset(file_path, 'r') as f:
            if lat is None:
                altitule = get_v_grid()
                lat = f["lat"][:]
                lon = f["lon"][:]

            for var_name in var_list:
                variables[var_name] = f[var_name][:][:, 1:24, :, :]

    processed_vars = {}
    for var_name, data in variables.items():
        processed_vars[var_name], lat_subset, lon_subset = extract_var_by_latlon_robust(
            lat, lon, data, lat_range, lon_range
        )
    
    return (
        lat_subset, 
        lon_subset, 
        altitule,
        # AerosolMass变量
        *[processed_vars[var] for var in var_mapping["AerosolMass"]],
        # Aerosols变量
        *[processed_vars[var] for var in var_mapping["Aerosols"]],
        # SpeciesConc变量
        *[processed_vars[var] for var in var_mapping["SpeciesConc"]]
    )

def save_resample_GC(path, outpath, year, mon, day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    
    # 获取GC数据 - 现在返回所有变量
    lat_subset, lon_subset, altitule, *all_vars = get_GC_var_day(path, year, mon, day)
    
    # 创建变量字典
    var_dict = {}
    start_idx = 0
    
    # AerosolMass变量
    aerosolmass_vars = [
        # --- 主要气溶胶质量组分 ---
        'AerMassSO4',     # 硫酸盐气溶胶质量浓度
        'AerMassBC',      # 黑碳
        'AerMassPOA',     # 一次有机碳
        'AerMassOPOA',    # 氧化有机碳
        'AerMassNIT',     # 硝酸盐
        'AerMassNH4',     # 铵盐
        'AerMassSAL',     # 海盐
        'AerMassLVOCOA',  # 长链挥发有机物氧化物
        'AerMassSOAIE',   # 异戊二烯SOA
        'AerMassSOAGX',   # 萜烯/芳香族SOA
        'AerMassHMS',     # 含硫羟甲磺酸盐
        'TotalOA',        # 总有机气溶胶
        'PM25',           # PM2.5质量浓度
        'PM10'            # PM10质量浓度
    ]
    for i, var_name in enumerate(aerosolmass_vars):
        var_dict[var_name] = all_vars[start_idx + i]
    start_idx += len(aerosolmass_vars)
    
    # Aerosols变量
    aerosols_vars = [
        # --- 表面积和吸湿性质 ---
        'AerSurfAreaHyg_SO4',
        'AerSurfAreaHyg_OCPI',
        'AerSurfAreaHyg_BCPI',
        'AerSurfAreaHyg_SALA',
        'AerHygroscopicGrowth_SO4',
        'AerHygroscopicGrowth_OCPI',
        'AerHygroscopicGrowth_SALA',

        # --- 光学性质 ---
        'AODHyg532nm_SO4',
        'AODHyg532nm_OCPI',
        'AODHyg532nm_BCPI',
        'AODHyg532nm_SALA',
        'AODDust',

        # --- 湿气溶胶辐射和面积效应（关键层过程）---
        'Chem_WetAeroRadiSULF',
        'Chem_WetAeroRadiOC',
        'Chem_WetAeroRadiBC',
        'Chem_WetAeroAreaSULF',
        'Chem_WetAeroAreaOC',
        'Chem_WetAeroAreaBC',

        # --- 干气溶胶辐射性质 ---
        'Chem_AeroRadiSULF',
        'Chem_AeroRadiOC',
        'Chem_AeroRadiBC',
        'Chem_AeroRadiMDUST1',
        'Chem_AeroAreaSULF',
        'Chem_AeroAreaOC',
        'Chem_AeroAreaBC',
        'Chem_AeroAreaMDUST1'
    ]
    for i, var_name in enumerate(aerosols_vars):
        var_dict[var_name] = all_vars[start_idx + i]
    start_idx += len(aerosols_vars)
    
    # SpeciesConc变量
    speciesconc_vars = [
        # --- 核心无机气体组分 ---
        'SpeciesConc_SO2',     # 氧化硫前体
        'SpeciesConc_H2O2',    # 主要氧化剂之一
        'SpeciesConc_O3',      # 臭氧（气相氧化关键）
        'SpeciesConc_NO',      # 氮氧化物
        'SpeciesConc_NO2',
        'SpeciesConc_HNO3',    # 硝酸
        'SpeciesConc_NH3',     # 氨
        'SpeciesConc_CO',      # CO（间接氧化能力代理）
        'SpeciesConc_CH2O',    # 甲醛（光化学活性代理）
        'SpeciesConc_HO2',
        'SpeciesConc_OH',

        # --- 二次有机气溶胶（SOA）前体 ---
        'SpeciesConc_ISOP',    # 异戊二烯
        'SpeciesConc_MVK',     # 异戊二烯氧化物
        'SpeciesConc_MACR',
        'SpeciesConc_MTPA',    # 单萜类产物
        'SpeciesConc_LIMO',    # 萜烯类产物
        'SpeciesConc_TOLU',    # 芳香族前体
        'SpeciesConc_XYLE',    # 二甲苯等芳香族
        'SpeciesConc_BENZ',    # 苯
        'SpeciesConc_SOAGX',   # 模拟萜烯SOA组分
        'SpeciesConc_SOAS',    # 模拟萜烯/芳香族SOA组分

        # --- 特殊含硫/含氧溶解性组分 ---
        'SpeciesConc_HMS',     # 羟甲磺酸盐（云内反应重要）
        'SpeciesConc_HCOOH',   # 甲酸（湿化学重要）
        'SpeciesConc_MSA',     # 甲磺酸（DMS氧化链）
        'SpeciesConc_DMS'      # 海洋源SO₂前体
    ]
    for i, var_name in enumerate(speciesconc_vars):
        var_dict[var_name] = all_vars[start_idx + i]

    # 创建NetCDF文件
    f = nc.Dataset(outpath + f'resample-GC-other-morelayer-{c[0]}{c[1]}{c[2]}' + '.nc', 'w', format='NETCDF4')
    f.title = f'GEOSChem_2°*2.5°_0-6km-resample'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 创建维度
    f.createDimension('lon', len(lon_subset))
    f.createDimension('lat', len(lat_subset))
    f.createDimension('altitude', len(altitule[1:24]))
    f.createDimension('time', 24)

    # 创建坐标变量
    lon_var = f.createVariable('lon', 'f4', dimensions='lon')
    lat_var = f.createVariable('lat', 'f4', dimensions='lat')
    al_var = f.createVariable('al', 'f4', dimensions='altitude')
    time_var = f.createVariable('time', 'f4', dimensions='time')

    # 写入坐标数据
    lon_var[:] = lon_subset
    lat_var[:] = lat_subset
    al_var[:] = altitule[1:24]
    time_var[:] = np.arange(24)  # 24小时

    # 设置坐标变量属性
    lon_var.units = '°'
    lat_var.units = '°'
    al_var.units = 'km'
    time_var.units = f'hours since {c[0]}-{c[1]}-{c[2]} 00:00:00'
    al_var.long_name = "Altitude"
    lon_var.long_name = "Longitude"
    lat_var.long_name = "Latitude"
    time_var.long_name = "Time"

    # 保存所有数据变量
    all_data_vars = aerosolmass_vars + aerosols_vars + speciesconc_vars
    for var_name in all_data_vars:
        var_data = var_dict[var_name]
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
    outpath = '/data2/jjxiong/GC/jjxiong-GC-other/'
    years = [2018]  # 可以扩展为多个年份
    
    # 生成所有任务
    tasks = generate_date_tasks(path, outpath, years)
    total_tasks = len(tasks)
    
    print(f"开始并行处理 {total_tasks} 天的数据...")
    print(f"输入路径: {path}")
    print(f"输出路径: {outpath}")
    print(f"处理年份: {years}")
    
    # 根据CPU核心数设置进程数，留出一些资源给系统
    max_workers = min(os.cpu_count() - 2, 108)  # 限制最大进程数，避免资源耗尽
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
    outpath = '/data2/jjxiong/GC/jjxiong-GC-other/'
    
    for year in [2018]:
        for mon in range(1,13):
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
            for day in range(1,daynum+1):
                try:
                    save_resample_GC(path, outpath, year, mon, day)
                    print(f"{year}-{mon:02d}-{day:02d}" + ' saved successfully')
                except Exception as e:
                    print(f"{year}-{mon:02d}-{day:02d} failed: {e}")
                    continue
                   
    print('----------!!!resample completed!!!----------')

if __name__=="__main__":
    # 选择并行版本（推荐）或串行版本
    main_parallel()  # 使用并行处理
    
    # 如果需要使用串行版本，取消下面的注释
    # main_serial()
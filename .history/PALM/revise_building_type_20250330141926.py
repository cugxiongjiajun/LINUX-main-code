import netCDF4 as nc
import numpy as np

# 定义要处理的变量及其对应的填充值
variables_to_process = {
    'building_id': -9999,
    'building_type': -127,
    'buildings_2d': -9999.0,
    'pavement_type': 3,
    'water_type': -127,
    'vegetation_type': -127,
    'soil_type': 2
}

target_coordinates = [(0, 29), (0, 251)]  # 可扩展更多坐标点

file_path = '/data2/jjxiong/PALM/palm/current_version_new3/JOBS/chem_wuhan2/INPUT/chem_wuhan2_static'
with nc.Dataset(file_path, 'r+') as dataset:
    for var_name, fill_value in variables_to_process.items():
        if var_name not in dataset.variables:
            print(f"警告：变量 {var_name} 不存在于文件中，跳过处理。")
            continue
        var = dataset.variables[var_name]
        
        # 检查变量维度
        if var.ndim != 2 or var.shape != (500, 500):
            print(f"警告：变量 {var_name} 的维度不是(500,500)，跳过处理。")
            continue
        
        # 获取数据副本
        data = var[:].copy()
        
        # 转换填充值类型
        try:
            fill_value_converted = var.dtype.type(fill_value)
        except OverflowError:
            print(f"错误：变量 {var_name} 的填充值 {fill_value} 超出其数据类型 {var.dtype} 的范围，跳过处理。")
            continue
        
        # ------------------- 核心修改部分 -------------------
        # 遍历所有目标坐标点并赋值
        for (row, col) in target_coordinates:
            if row >= data.shape[0] or col >= data.shape[1]:
                print(f"警告：坐标 ({row}, {col}) 超出变量 {var_name} 的维度范围，跳过该点。")
                continue
            data[row, col] = fill_value_converted
        # --------------------------------------------------
        
        # 写回数据
        var[:] = data[:]
        print(f"变量 {var_name} 处理完成。")

print("所有指定变量处理完毕。")
import netCDF4 as nc
import numpy as np

# 定义要处理的变量及其对应的填充值
variables_to_process = {
    'building_id': -9999,
    'building_type': -127,
    'buildings_2d': -9999.0,
    'pavement_type': -127,
    'water_type': -127,
    'vegetation_type': 15,
    'soil_type': 2
}

# 打开NetCDF文件
file_path = '/data2/jjxiong/PALM/palm/current_version_new3/JOBS/chem_wuhan2/INPUT/chem_wuhan2_static'
with nc.Dataset(file_path, 'r+') as dataset:  # 使用'r+'模式以读写方式打开
    for var_name, fill_value in variables_to_process.items():
        if var_name not in dataset.variables:
            print(f"警告：变量 {var_name} 不存在于文件中，跳过处理。")
            continue
        var = dataset.variables[var_name]
        
        # 检查变量是否是二维的，且尺寸为(500,500)
        if var.ndim != 2 or var.shape != (500, 500):
            print(f"警告：变量 {var_name} 的维度不是(500,500)，跳过处理。")
            continue
        
        # 获取数据副本，避免直接修改可能导致的问题
        data = var[:].copy()
        
        try:
            # 转换填充值为变量的数据类型
            fill_value_converted = var.dtype.type(fill_value)
        except OverflowError as e:
            print(f"错误：变量 {var_name} 的填充值 {fill_value} 超出其数据类型 {var.dtype} 的范围，跳过处理。")
            continue
        
        # 设置最外围一圈的值
        data[0:3, :] = fill_value_converted    # 第一行
        data[-3, :] = fill_value_converted   # 最后一行
        data[:, 0:3] = fill_value_converted    # 第一列
        data[:, -3] = fill_value_converted   # 最后一列
        
        # 将修改后的数据写回变量
        var[:] = data[:]
        
        print(f"变量 {var_name} 处理完成。")

print("所有指定变量处理完毕。")
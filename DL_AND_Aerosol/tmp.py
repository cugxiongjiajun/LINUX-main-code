import netCDF4 as nc

def count_nc_variables_netcdf4(nc_file_path):
    """
    使用netCDF4库计算变量数量
    """
    # 打开NetCDF文件
    dataset = nc.Dataset(nc_file_path, 'r')
    
    # 获取所有变量
    variables = dataset.variables
    variable_count = len(variables)
    
    print(f"📊 NetCDF文件: {nc_file_path}")
    print(f"📈 变量总数: {variable_count}")
    print(f"📋 变量列表: {list(variables.keys())}")
    
    print("\n🔍 变量详细信息:")
    for var_name, var in variables.items():
        print(f"  {var_name}:")
        print(f"    形状: {var.shape}")
        print(f"    维度: {var.dimensions}")
        print(f"    数据类型: {var.dtype}")
        # 获取属性
        if hasattr(var, 'units'):
            print(f"    单位: {var.units}")
        if hasattr(var, 'long_name'):
            print(f"    描述: {var.long_name}")
        print()
    
    dataset.close()
    return variable_count, list(variables.keys())

# 使用示例
count, names = count_nc_variables_netcdf4('/data2/jjxiong/GC/jjxiong-GC-other/resample-GC-other-morelayer-20191223.nc')
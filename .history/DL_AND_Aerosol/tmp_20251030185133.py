import netCDF4 as nc

# 打开NetCDF文件
file_path = '/data3/jjxiong/GEOS-OUTPUT/GEOSChem.SpeciesConc.20170319_0000z.nc4'
dataset = nc.Dataset(file_path, 'r')  # 'r'表示以只读模式打开[citation:6]

# 获取所有变量名
all_variables = dataset.variables.keys()

# 筛选以SpeciesConc开头的变量名
species_conc_vars = [var_name for var_name in all_variables if var_name.startswith('SpeciesConc')]

# 输出结果
print("以'SpeciesConc'开头的变量有：")
for var in species_conc_vars:
    print(var)

# 关闭文件[citation:3][citation:8]
dataset.close()
import netCDF4 as nc

# 打开NetCDF文件
file_path = '/data3/jjxiong/GEOS-OUTPUT/GEOSChem.SpeciesConc.20170319_0000z.nc4'
dataset = nc.Dataset(file_path, 'r')

# 获取所有以SpeciesConc开头的变量名
species_conc_vars = [var_name for var_name in dataset.variables.keys() 
                    if var_name.startswith('SpeciesConc')]

# 以列表格式输出
print(species_conc_vars)

# 关闭文件
dataset.close()
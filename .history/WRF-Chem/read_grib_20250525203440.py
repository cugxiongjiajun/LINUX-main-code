import cfgrib

# 读取 GRIB2 文件
ds = cfgrib.open_dataset('/data3/jjxiong/WRF-Chem/data/fnl_2012/fnl_20120629_06_00.grib2')

# 显示所有变量
print(ds)

# 获取变量名称列表
print(ds.variables.keys())
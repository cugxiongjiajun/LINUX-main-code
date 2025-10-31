import netCDF4 as nc

# 步骤1: 打开NetCDF文件（读写模式）
file_path = "/data2/jjxiong/PALM/palm/current_version_new3/JOBS/chem_wuhan2/INPUT/chem_wuhan2_static"  # 替换为你的nc文件路径
with nc.Dataset(file_path, 'r+') as ds:  # 'r+' 表示读写模式
    # 步骤2: 获取 building_type 变量
    building_type = ds.variables['building_type']
    
    # 步骤3: 修改指定位置的值 (假设维度顺序为 [y, x] 或 [lat, lon])
    # 注意：索引从0开始！如果用户给定的坐标是1-based，需减1
    # 示例直接使用用户描述的坐标 (1,2) 和 (1,251)，假设为0-based索引
    building_type[1, 2] = 3   # 修改 (i=1, j=2)
    building_type[1, 251] = 3 # 修改 (i=1, j=251)
    
    # 步骤4: 强制将数据写入磁盘（通常with语句会自动同步，但显式调用更安全）
    ds.sync()

print("修改完成！")

# 可选验证步骤：重新打开文件检查修改是否成功
with nc.Dataset(file_path, 'r') as ds:
    print("检查 (1,2) 的值:", ds.variables['building_type'][1, 2])
    print("检查 (1,251) 的值:", ds.variables['building_type'][1, 251])
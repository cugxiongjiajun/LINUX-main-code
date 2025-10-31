import netCDF4 as nc
import numpy as np

# 文件路径
file_path = "/data2/jjxiong/PALM/palm/current_version_new3/JOBS/chem_wuhan2/INPUT/chem_wuhan2_static"  # 替换为你的文件路径

# 需要修改的坐标列表（假设为0-based索引）
target_coords = [
    (0, 29),    # 第一个坐标 (y=1, x=2)
    (0, 251)   # 第二个坐标 (y=1, x=251)
]

with nc.Dataset(file_path, 'r+') as ds:  # 读写模式打开文件
    # -------------------------------
    # 修改 building_id (设为 -9999)
    # -------------------------------
    if 'building_id' in ds.variables:
        var_id = ds.variables['building_id']
        fill_value = np.int32(-9999)
        for y, x in target_coords:
            var_id[y, x] = fill_value
    else:
        raise KeyError("变量 building_id 不存在")

    # -------------------------------
    # 修改 building_type (设为 -127B)
    # -------------------------------
    if 'building_type' in ds.variables:
        var_type = ds.variables['building_type']
        fill_value = np.int8(-127)
        for y, x in target_coords:
            var_type[y, x] = fill_value
    else:
        raise KeyError("变量 building_type 不存在")

    # -------------------------------
    # 修改 buildings_2d (设为 -9999.0f)
    # -------------------------------
    if 'buildings_2d' in ds.variables:
        var_2d = ds.variables['buildings_2d']
        fill_value = np.float32(-9999.0)
        for y, x in target_coords:
            var_2d[y, x] = fill_value
    else:
        raise KeyError("变量 buildings_2d 不存在")

    # -------------------------------
    # 新增: 修改 vegetation_type (设为 15)
    # -------------------------------
    if 'vegetation_type' in ds.variables:
        var_veg = ds.variables['vegetation_type']
        # 假设 vegetation_type 是 int16 类型（常见分类变量类型）
        fill_value = 15  # 根据实际数据类型调整
        for y, x in target_coords:
            var_veg[y, x] = fill_value
    else:
        raise KeyError("变量 vegetation_type 不存在")

    ds.sync()

print("修改完成！")

# 验证修改结果
with nc.Dataset(file_path, 'r') as ds:
    for y, x in target_coords:
        print(f"坐标 ({y}, {x}) 验证:")
        print(f"  building_id: {ds['building_id'][y, x]}")
        print(f"  building_type: {ds['building_type'][y, x]}")
        print(f"  buildings_2d: {ds['buildings_2d'][y, x]}")
        print(f"  vegetation_type: {ds['vegetation_type'][y, x]}")  # 新增验证
# ------------------------------------

# @ project     :PALM_chemistry
# @ Author      :JJXiong
# @ StateTime   :2025/3/27
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
import pandas as pd
import os
from datetime import datetime

# ------------------------------------

''''''

#———————————————————————————————————————————

def validate_building_data(buildings_id, buildings_type):
    # 检查数组形状是否一致
    if buildings_id.shape != buildings_type.shape:
        raise ValueError("buildings_id 和 buildings_type 的形状不一致！")
    
    # 定义空值常量
    ID_EMPTY = -9999
    TYPE_EMPTY = -127  # 对应 int8 类型的 -127B

    # 条件1：存在 building_id 但缺失 building_type 的位置
    missing_type_mask = (buildings_id != ID_EMPTY) & (buildings_type == TYPE_EMPTY)
    # 条件2：存在 building_type 但缺失 building_id 的位置
    missing_id_mask = (buildings_type != TYPE_EMPTY) & (buildings_id == ID_EMPTY)

    # 收集错误坐标
    errors = []
    if np.any(missing_type_mask):
        rows, cols = np.where(missing_type_mask)
        errors.extend([(i, j, "缺失 building_type") for i, j in zip(rows, cols)])
    if np.any(missing_id_mask):
        rows, cols = np.where(missing_id_mask)
        errors.extend([(i, j, "缺失 building_id") for i, j in zip(rows, cols)])

    # 输出错误报告
    if errors:
        print(f"发现 {len(errors)} 处不一致：")
        for i, j, msg in errors[:10]:  # 最多打印前10个错误
            print(f"位置 (i={i}, j={j}): {msg}")
        if len(errors) > 10:
            print(f"...（共 {len(errors)} 处错误）")
        raise ValueError("数据不一致：存在缺失的 building_id 或 building_type！")
    else:
        print("数据验证通过：所有 building_id 和 building_type 均匹配！")

    return True

#print(timestamp)
if __name__ == "__main__":
    data2 = nc.Dataset("/data2/jjxiong/PALM/palm/current_version_new4/JOBS/chem_wuhan2/INPUT/chem_wuhan2_static")
    building_type = data2.variables['building_type'][497,124]
    building_id = data2.variables['building_id'][497,124]
    buildings_2d = data2.variables['buildings_2d'][497,124]
    vegetation_type = data2.variables['vegetation_type'][497,124]
    pavement_type = data2.variables['pavement_type'][497,124]
    water_type = data2.variables['water_type'][497,124]
    dem = data2.variables['zt'][497,124]
    print(building_type,building_id,buildings_2d)
    print(vegetation_type,pavement_type,water_type)
    print(dem)


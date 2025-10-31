import os
import pygrib
import numpy as np
from pathlib import Path

# 配置路径
input_dir = "/data2/jjxiong/PALM/data/wuhan_mete/2020postvar"  # 输入文件夹路径
output_dir = "/data2/jjxiong/PALM/data/wuhan_mete/2020postvar_sp"  # 输出文件夹路径
os.makedirs(output_dir, exist_ok=True)  # 自动创建输出目录

# 遍历所有 GRIB2 文件
for file in Path(input_dir).glob("*.grb2"):
    input_path = str(file)
    output_path = os.path.join(output_dir, file.name)  # 保持原文件名
    
    try:
        # 读取文件
        grbs = pygrib.open(input_path)
        modified_grbs = []
        
        # 遍历所有变量
        for grb in grbs:
            if grb.name == "Surface pressure":
                # 修改数值并关闭自动缩放
                data = grb.values * 100
                grb.scaleFactor = 0  # 禁用缩放
                grb.values = data
            modified_grbs.append(grb.tostring())  # 保存修改后的消息
        
        # 写入新文件
        with open(output_path, 'wb') as fout:
            fout.write(b''.join(modified_grbs))
        
        print(f"Processed: {file.name}")
        
    except Exception as e:
        print(f"Failed to process {file.name}: {str(e)}")
        continue  # 跳过错误文件

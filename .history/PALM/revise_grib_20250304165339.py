import os
import glob
import ecgrib
import numpy as np

# 输入文件夹路径
input_folder = '/data2/jjxiong/PALM/data/wuhan_mete/2020postvar'
# 输出文件夹路径
output_folder = '/data2/jjxiong/PALM/data/wuhan_mete/2020postvar_sp'

# 确保输出文件夹存在
os.makedirs(output_folder, exist_ok=True)

# 查找所有 .grib2 文件
files = glob.glob(os.path.join(input_folder, '*.grib2'))

for file in files:
    # 打开 GRIB 文件
    with ecgrib.open(file) as f:
        # 遍历所有消息
        for message in f:
            # 检查变量名称是否为 "Surface pressure"
            if message['name'] == 'Surface pressure':
                # 将值乘以 100
                message['values'] = message['values'] * 100
            # 写入新的 GRIB 文件
            message.write(os.path.join(output_folder, os.path.basename(file)))

print("处理完成！")
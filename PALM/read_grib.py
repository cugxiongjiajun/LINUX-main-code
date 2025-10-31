# ------------------------------------

# @ project     :PALM-read-grib
# @ Author      :JJXiong
# @ EndTime     :2025/3/4
# @ Email       :2361657963@qq.com

# ------------------------------------

import pygrib

# ------------------------------------

# 打开 GRIB2 文件
filename = '/data2/jjxiong/PALM/data/wuhan_mete/20200704/postvar202007040000001.grib'
grbs = pygrib.open(filename)

# 设置输出文件路径
output_file = '/data2/jjxiong/PALM/data/wuhan_mete/post_grib001.txt'

# 打开文件进行写入
with open(output_file, 'w') as f:
    # 遍历所有消息（变量/层次）
    for grb in grbs:
        f.write(f"变量名: {grb.name}\n")
        f.write(f"短名: {grb.shortName}\n")
        f.write(f"描述: {grb.parameterName}\n")
        f.write(f"单位: {grb.units}\n")
        f.write(f"类型/层次: {grb.typeOfLevel} ({grb.level})\n")
        f.write(f"数据时间: {grb.dataDate} {grb.dataTime}\n")
        f.write("-" * 50 + "\n")

# 关闭 grbs 文件
grbs.close()



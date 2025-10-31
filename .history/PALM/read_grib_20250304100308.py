# ------------------------------------

# @ project     :PALM-read-grib
# @ Author      :JJXiong
# @ EndTime     :2025/3/4
# @ Email       :2361657963@qq.com

# ------------------------------------

import pygrib

# ------------------------------------

# 打开 GRIB2 文件
filename = '/data2/jjxiong/PALM/data/wuhan_mete/20200704/postvar202007040000000.grib'
grbs = pygrib.open(filename)

# 遍历所有消息（变量/层次）
for grb in grbs:
    print(f"变量名: {grb.name}")
    print(f"短名: {grb.shortName}")
    print(f"描述: {grb.parameterName}")
    print(f"单位: {grb.units}")
    print(f"类型/层次: {grb.typeOfLevel} ({grb.level})")
    print(f"数据时间: {grb.dataDate} {grb.dataTime}")
    print("-" * 50)

grbs.close()





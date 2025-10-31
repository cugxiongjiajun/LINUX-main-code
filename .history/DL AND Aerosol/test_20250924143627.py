import datetime
import numpy as np

def decode_utc_time(utc_float):
    """
    将yymmdd.ffffffff格式的浮点数转换为datetime对象
    """
    # 提取整数部分和小数部分
    integer_part = int(utc_float)
    fractional_part = utc_float - integer_part
    
    # 解析日期部分
    date_str = str(integer_part).zfill(6)  # 确保是6位数字
    yy = int(date_str[0:2])
    mm = int(date_str[2:4])
    dd = int(date_str[4:6])
    
    # 处理年份（假设2000年之后）
    year = 2000 + yy if yy < 50 else 1900 + yy
    
    # 计算时间（从小数部分）
    total_seconds = fractional_part * 24 * 3600
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = total_seconds % 60
    
    return datetime.datetime(year, mm, dd, hours, minutes, int(seconds))

# 示例
utc_value = 230615.12500000  # 2023年6月15日 3:00:00
decoded_time = decode_utc_time(utc_value)
print(f"原始值: {utc_value}")
print(f"解码后: {decoded_time}")
print(decoded_time[3])
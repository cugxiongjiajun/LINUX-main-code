from datetime import datetime

# 定义起始日期 2000年3月1日
start_date = datetime(2000, 3, 1)

# 定义天数值
days_since = 6151

# 计算目标日期
target_date = start_date +(days=days_since)

# 打印结果
print("目标日期是:", target_date.strftime("%Y-%m-%d"))
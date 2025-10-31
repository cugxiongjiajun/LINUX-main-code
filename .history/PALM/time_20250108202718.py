from datetime import datetime,

# 基准日期：2000-03-01 00:00:00
base_date = datetime(2000, 3, 1)

# 天数
days_since = 6151

# 计算目标日期
target_date = base_date +(days=days_since)

# 输出结果
print("目标日期是:", target_date.strftime("%Y-%m-%d %H:%M:%S"))

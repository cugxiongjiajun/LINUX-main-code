import datetime

date1 = datetime.date(2000, 3, 1)
date2 = datetime.date(2017, 1, 1)
delta = date2 - date1
days = delta.days
print(days)  # 输出 31
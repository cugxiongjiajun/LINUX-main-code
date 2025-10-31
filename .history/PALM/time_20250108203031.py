import datetime

date1 = datetime.date(2022, 1, 1)
date2 = datetime.date(2022, 2, 1)
delta = date2 - date1
days = delta.days
print(days)  # 输出 31
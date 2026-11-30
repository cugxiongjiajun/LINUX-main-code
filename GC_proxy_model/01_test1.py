
import pandas as pd

path = (
    "/data2/jjxiong/GC/ML_hourly_daily/"
    "sample_index_20180101_20180531.csv"
)

df = pd.read_csv(path)

cols = [
    "split",
    "input_time_utc",
    "target_time_utc",
    "input_file",
    "input_time_index",
    "target_file",
    "target_time_index",
]

print(df[df["is_cross_day"] == 1][cols].head(10).to_string(index=False))


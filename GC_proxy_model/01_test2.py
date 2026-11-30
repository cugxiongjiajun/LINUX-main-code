import pandas as pd

path = (
    "/data2/jjxiong/GC/ML_hourly_daily/"
    "sample_index_20180101_20180531.csv"
)

df = pd.read_csv(path)

boundary_times = [
    "2018-03-31T23:30:00",
    "2018-04-30T23:30:00",
]

result = df[df["input_time_utc"].isin(boundary_times)][
    ["split", "input_time_utc", "target_time_utc"]
]

print(result)

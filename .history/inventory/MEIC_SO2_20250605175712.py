import os
import re
from netCDF4 import Dataset
from typing import List, Tuple, Dict
import numpy as np


def read_nc_files(
    root_dir: str,
    code_list: List[str],
    start: str,
    end: str,
    lon_range: Tuple[float, float],
    lat_range: Tuple[float, float]
) -> Dict[str, Dict[str, List[float]]]:

    dir_pattern = re.compile(r'^([a-zA-Z]{3})_(\d{6})$')
    result = {code.lower(): {} for code in code_list}

    for dirname in os.listdir(root_dir):
        match = dir_pattern.match(dirname)
        if not match:
            continue

        code, yyyymm = match.group(1).lower(), match.group(2)
        if code not in [c.lower() for c in code_list]:
            continue
        if not (start <= yyyymm <= end):
            continue

        dir_path = os.path.join(root_dir, dirname)
        if not os.path.isdir(dir_path):
            continue

        for filename in os.listdir(dir_path):
            if filename.endswith('.nc'):
                file_path = os.path.join(dir_path, filename)
                try:
                    nc = Dataset(file_path, 'r')

                    lon = nc.variables['lon'][:]
                    lat = nc.variables['lat'][:]
                    so2 = nc.variables['SO2'][:]  # (time, lat, lon)

                    lon_mask = (lon >= lon_range[0]) & (lon <= lon_range[1])
                    lat_mask = (lat >= lat_range[0]) & (lat <= lat_range[1])  
                    lon_indices = np.where(lon_mask)[0]
                    lat_indices = np.where(lat_mask)[0]

                    sub_so2 = so2[0, lat_indices.min():lat_indices.max()+1,
                                     lon_indices.min():lon_indices.max()+1]

                    mean_val = np.nanmean(sub_so2)
                    nc.close()

                    if yyyymm not in result[code]:
                        result[code][yyyymm] = []
                    result[code][yyyymm].append(mean_val)

                except Exception as e:
                    print(f"Can't read: {file_path}, error: {e}")

    return result


if __name__ == "__main__":
    root = '/data/jjxiong/MEIC'
    codes = ['act', 'pwr', 'idt', 'rdt', 'tpt']
    start_month = '202001'
    end_month = '202012'
    lon_range = (114.0, 119.0)
    lat_range = (36.0, 41.0)

    print("=== MONTH MEAN ===")

    nc_dict = read_nc_files(root, codes, start_month, end_month, lon_range, lat_range)

    year_totals = {}

    for code in nc_dict:
        year_total = 0
        for month in sorted(nc_dict[code]):
            monthly_avg = np.nanmean(nc_dict[code][month])
            year_total += monthly_avg
            print(f"{code.upper()} - {month}: {monthly_avg:.3f}")
        year_totals[code] = year_total

    print("\n=== TOTAL YEAR (sum month mean) ===")
    for code, total in year_totals.items():
        # print(f"{code.upper()}: {total:.3f}")
        print(f"{total:.3f}")
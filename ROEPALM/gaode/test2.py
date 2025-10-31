#!/usr/bin/python3
# -*- coding: utf-8 -*-

import os, sys, time, string
import urllib
import json, requests, math
from datetime import datetime, timedelta

import LocaDiv
import coordTrans

path = '/data2/jjxiong/ROE/gaode'  ## 输出路径
apikey = '113a3d4788bba823785a72850b86ffbd'  ### 高德API Key
citycode = '420100'    ## 城市编码
target_area = '114.20,30.55,114.35,30.65'  # 目标区域坐标

print("Begin!")
start_time_total = time.time()

# 定义时间范围（2023-01-05 08:00 到 2023-01-08 08:00）
start = datetime(2023, 1, 5, 8, 0, 0)
end = datetime(2023, 1, 8, 8, 0, 0)
current = start

# 输出文件配置
output_file = os.path.join(path, 'traffic_segment_historical.csv')
if not os.path.exists(output_file):
    with open(output_file, 'w', encoding='utf-8-sig') as f:
        f.write('time,rname,rdirection,rangle,rspeed,x_s,y_s,x_e,y_e\n')

# 初始化地理分区
loc = LocaDiv.LocaDiv(target_area)
locs = loc.ls_row()
locs = [target_area] if not locs else locs

while current <= end:
    loop_start = time.time()
    timestamp = int(current.timestamp())
    print(f"\nProcessing: {current.strftime('%Y-%m-%d %H:%M:%S')}")
    
    for loc in locs:
        loca = f"{loc.split(',')[0]},{loc.split(',')[1]};{loc.split(',')[2]},{loc.split(',')[3]}"
        url = (f'https://restapi.amap.com/v4/traffic/status/rectangle?key={apikey}'
               f'&rectangle={loca}&adcode={citycode}&extensions=all'
               f'&output=json&time={timestamp}')
        
        try:
            response = requests.get(url, timeout=30)
            data = response.json()
            
            if data.get('errcode') != 0:
                print(f"API Error: {data.get('errmsg')}")
                continue
                
            roads = data.get('data', {}).get('roads', [])
            if not roads:
                print("No road data available")
                continue
                
            with open(output_file, 'a', encoding='utf-8-sig') as f3:
                for road in roads:
                    # 解析道路信息
                    rname = road.get('name', 'NaN')
                    rdirection = road.get('direction', 'NaN')
                    rangle = road.get('angle', 'NaN')
                    rspeed = road.get('speed', 'NaN')
                    polyline = road.get('polyline', 'NaN')
                    
                    if polyline == 'NaN':
                        continue
                        
                    points = polyline.split(';')
                    prev_x, prev_y = None, None
                    
                    for point in points:
                        try:
                            x, y = point.split(',')
                            x = float(x.strip())
                            y = float(y.strip())
                            # 坐标转换（GCJ02转WGS84）
                            x_wgs, y_wgs = coordTrans.gcj02_to_wgs84(x, y)
                            
                            if prev_x is not None:
                                line = (
                                    f'"{current}",{rname},{rdirection},{rangle},{rspeed},'
                                    f'{prev_x},{prev_y},{x_wgs},{y_wgs}\n'
                                )
                                f3.write(line)
                                
                            prev_x, prev_y = x_wgs, y_wgs
                        except Exception as e:
                            print(f"坐标解析失败: {e}")
        
        except Exception as e:
            print(f"请求异常: {str(e)}")
            continue
    
    print(f"完成本小时处理，耗时: {time.time()-loop_start:.2f}s")
    current += timedelta(hours=1)
    time.sleep(3)  # 控制请求频率

print(f"\n全部处理完成! 总耗时: {time.time()-start_time_total:.2f}s")
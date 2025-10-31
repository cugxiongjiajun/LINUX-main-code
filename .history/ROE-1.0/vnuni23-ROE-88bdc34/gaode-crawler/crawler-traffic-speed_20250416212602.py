#!/usr/bin/python3
# -*- coding: utf-8 -*-

import os, sys, time, string
import urllib
import json, requests, math
from datetime import datetime

import LocaDiv
import coordTrans

path = '/data2/jjxiong/ROE/gaode'
apikey = '32ea0ee8542fde4c8aa6d626f3e272a7'
citycode = '420101'
target_area = '114.20,30.55,114.35,30.65'

print("Begin!")
start_time = time.time()

loc = LocaDiv.LocaDiv(target_area)
locs = loc.ls_row() or [target_area]

catch_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
output_file = open(f'{path}/traffic_segment_{catch_time}.csv', 'a', encoding='utf-8')
output_file.write('rname,rdirection,rangle,rspeed,x_s,y_s,x_e,y_e\n')

count = 0

for loc in locs:
    loca = f"{loc.split(',')[0]},{loc.split(',')[1]};{loc.split(',')[2]},{loc.split(',')[3]}"
    print(f'Processing area: {loca}')
    
    url = f'https://restapi.amap.com/v3/traffic/status/rectangle?key={apikey}&rectangle={loca}&adcode={citycode}&extensions=all&output=json'
    response = requests.get(url)
    
    if response.status_code != 200:
        print(f"请求失败，状态码：{response.status_code}")
        continue
    
    try:
        data = response.json()
    except json.JSONDecodeError:
        print("响应内容不是有效的JSON格式")
        continue
    
    # 检查API返回状态码
    if data.get('infocode') != '10000':
        print(f"API请求错误：{data.get('info', '未知错误')}")
        continue
    
    # 检查是否存在trafficinfo字段
    traffic_info = data.get('trafficinfo', {})
    roads = traffic_info.get('roads', [])
    
    if not roads:
        print("该区域无交通数据")
        continue
    
    for road in roads:
        count += 1
        try:
            rname = road.get('name', 'NaN')
            rdirection = road.get('direction', 'NaN')
            rangle = road.get('angle', 'NaN')
            rspeed = road.get('speed', 'NaN')
            polyline = road.get('polyline', '').split(';')
        except AttributeError:
            continue
        
        if not polyline:
            continue
        
        prev_x, prev_y = None, None
        for point in polyline:
            if ',' not in point:
                continue
            try:
                x, y = map(float, point.split(','))
                x_wgs, y_wgs = coordTrans.gcj02_to_wgs84(x, y)
            except (ValueError, IndexError):
                continue
            
            if prev_x is not None and prev_y is not None:
                segment = f'{rname},{rdirection},{rangle},{rspeed},{prev_x},{prev_y},{x_wgs},{y_wgs}\n'
                output_file.write(segment)
            
            prev_x, prev_y = x_wgs, y_wgs

output_file.close()
print(f"处理完成！共处理{count}条道路数据，耗时：{time.time() - start_time:.2f}秒")
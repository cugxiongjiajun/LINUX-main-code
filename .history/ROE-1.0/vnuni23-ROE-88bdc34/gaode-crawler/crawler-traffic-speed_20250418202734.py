#!/usr/bin/python3
# -*- coding: utf-8 -*-

import os, sys, time, string
import urllib
import json, requests, math

import LocaDiv
import coordTrans
import datetime

####### 
path = '/data2/jjxiong/ROE/gaode'  ## 输出路径
apikey = '113a3d4788bba823785a72850b86ffbd'  ### 高德地图API Key
citycode = '420100'  ## 城市编码
target_area = '113.41,29.58,115.05,31.22'  # 目标区域：左下/右上坐标
#######

print("Begin!")
start_time = time.time()

loc = LocaDiv.LocaDiv(target_area)
locs = loc.ls_row()

if not locs:
    locs = [target_area]

catch_time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
print(catch_time)

f3 = open(path + '/traffic_segment_' + catch_time + '.csv', 'a', encoding='utf-8-sig')
f3.write('rname,rdirection,rangle,rspeed,x_s,y_s,x_e,y_e\n')

count = 0

for loc in locs:
    loca = f"{loc.split(',')[0]},{loc.split(',')[1]};{loc.split(',')[2]},{loc.split(',')[3]}"
    print(f'Processing area: {loca}')
    
    url = (f'https://restapi.amap.com/v3/traffic/status/rectangle?key={apikey}'
           f'&rectangle={loca}&adcode={citycode}&extensions=all&output=json')
    
    try:
        response = requests.get(url, timeout=10)
        data = response.json()
    except Exception as e:
        print(f"请求失败: {str(e)}")
        continue
    
    # 检查API响应状态
    if data.get('infocode') != '10000':
        print(f"Error: API请求失败 - {data.get('info', '未知错误')} (infocode: {data.get('infocode')})")
        continue
    
    # 检查是否存在交通信息
    if 'trafficinfo' not in data or 'roads' not in data['trafficinfo']:
        print("警告: 响应中无交通信息")
        continue
    
    # 处理道路数据
    for road in data['trafficinfo']['roads']:
        count += 1
        try:
            # 提取道路信息
            rname = road.get('name', 'NaN')
            rdirection = road.get('direction', 'NaN')
            rangle = road.get('angle', 'NaN')
            rspeed = road.get('speed', 'NaN')
            polyline = road.get('polyline', '').split(';')
            
            # 处理坐标点
            for i in range(1, len(polyline)):
                # 转换起点坐标
                x_s, y_s = map(float, polyline[i-1].split(','))
                x_s_wgs, y_s_wgs = coordTrans.gcj02_to_wgs84(x_s, y_s)
                
                # 转换终点坐标
                x_e, y_e = map(float, polyline[i].split(','))
                x_e_wgs, y_e_wgs = coordTrans.gcj02_to_wgs84(x_e, y_e)
                
                # 写入CSV
                line = f'"{rname}","{rdirection}",{rangle},{rspeed},{x_s_wgs},{y_s_wgs},{x_e_wgs},{y_e_wgs}\n'
                f3.write(line)
                
        except Exception as e:
            print(f"处理道路数据时出错: {str(e)}")
            continue

f3.close()
print(f"完成！共处理{count}条道路数据，耗时: {time.time()-start_time:.2f}秒")
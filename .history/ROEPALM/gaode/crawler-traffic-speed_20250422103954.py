#!/usr/bin/python3
# -*- coding: utf-8 -*-

import os, sys, time
import urllib
import json, requests
from datetime import datetime

import LocaDiv
import coordTrans

####### 
path = '/data2/jjxiong/ROE/gaode'  # 输出路径
apikey = '113a3d4788bba823785a72850b86ffbd'  # 高德API Key
citycode = '420100'  # 城市编码
#target_area = '114.15,30.45,114.55,30.75'  # 目标区域
target_area = '114.20,30.55,114.35,30.65'  # 目标区域
#######

def collect_data():
    """执行数据采集并保存到带时间戳的文件"""
    # 区域划分
    loc = LocaDiv.LocaDiv(target_area)
    locs = loc.ls_row() or [target_area]
    
    # 生成文件名
    catch_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    output_file = os.path.join(path, f'traffic_segment_{catch_time}.csv')
    
    with open(output_file, 'w', encoding='utf-8-sig') as f3:
        f3.write('rname,rdirection,rangle,rspeed,x_s,y_s,x_e,y_e\n')
        
        for loc_str in locs:
            # 构造请求参数
            loca = f"{loc_str.split(',')[0]},{loc_str.split(',')[1]};{loc_str.split(',')[2]},{loc_str.split(',')[3]}"
            url = (f'https://restapi.amap.com/v3/traffic/status/rectangle?key={apikey}'
                   f'&rectangle={loca}&adcode={citycode}&extensions=all&output=json')
            
            # 发送请求
            try:
                response = requests.get(url, timeout=10)
                data = response.json()
                if data.get('infocode') != '10000':
                    print(f"Error: {data.get('info')}")
                    continue
            except Exception as e:
                print(f"Request failed: {e}")
                continue
            
            # 处理道路数据
            for road in data.get('trafficinfo', {}).get('roads', []):
                # 解析字段
                rname = road.get('name', 'NaN')
                rdirection = road.get('direction', 'NaN')
                rangle = road.get('angle', 'NaN')
                rspeed = road.get('speed', 'NaN')
                polyline = road.get('polyline', '').split(';')
                
                # 坐标转换并写入
                prev_x, prev_y = None, None
                for point in polyline:
                    if not point: continue
                    lng, lat = map(float, point.split(','))
                    # 坐标转换（GCJ02转WGS84）
                    x, y = coordTrans.gcj02_to_wgs84(lng, lat)
                    if prev_x is not None:
                        line = (f'"{rname}","{rdirection}",{rangle},{rspeed},'
                                f'{prev_x},{prev_y},{x},{y}\n')
                        f3.write(line)
                    prev_x, prev_y = x, y

def wait_until_next_run():
    """计算到下一个15分钟整点的时间并休眠"""
    now = datetime.now()
    current_minute = now.minute
    target_minutes = [0, 15, 30, 45]
    
    # 计算下一个目标分钟
    next_min = next((m for m in target_minutes if m > current_minute), None)
    if next_min is None:  # 下一个小时
        next_time = now.replace(hour=now.hour+1, minute=0, second=0, microsecond=0)
    else:
        next_time = now.replace(minute=next_min, second=0, microsecond=0)
    
    delta = (next_time - now).total_seconds()
    if delta < 0:  # 处理跨天
        delta += 86400
    print(f"Next run at {next_time.strftime('%H:%M:%S')}, sleeping {delta:.1f}s")
    time.sleep(delta)

if __name__ == '__main__':
    print("Service started. Data will be collected at :00, :15, :30, :45 every hour.")
    while True:
        try:
            wait_until_next_run()
            print(f"\n--- Collecting data at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---")
            collect_data()
        except KeyboardInterrupt:
            print("\nService stopped by user.")
            break
        except Exception as e:
            print(f"Critical error: {e}")
            time.sleep(60)  # 错误后等待1分钟再重试
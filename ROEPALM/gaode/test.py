#!/usr/bin/python3
# -*- coding: utf-8 -*-

import os, sys, time, math
import json, requests, datetime

# 修改后的LocaDiv增强类
class EnhancedLocaDiv:
    def __init__(self, loc_all):
        self.original_loc = loc_all
        self.x1 = float(loc_all.split(',')[0])
        self.y1 = float(loc_all.split(',')[1])
        self.x2 = float(loc_all.split(',')[2])
        self.y2 = float(loc_all.split(',')[3])
        
    def _calc_division(self, max_km=9):
        """动态计算分割次数确保每个网格<10km"""
        # 1度≈111km，保守取0.09度≈10km
        x_degree = max(0.05, (self.x2 - self.x1)/math.ceil((self.x2 - self.x1)/0.09))
        y_degree = max(0.05, (self.y2 - self.y1)/math.ceil((self.y2 - self.y1)/0.09))
        return x_degree, y_degree

    def generate_grids(self):
        """生成符合API要求的网格坐标"""
        x_step, y_step = self._calc_division()
        
        x_current = self.x1
        while x_current < self.x2:
            y_current = self.y1
            while y_current < self.y2:
                next_x = min(x_current + x_step, self.x2)
                next_y = min(y_current + y_step, self.y2)
                yield f"{x_current:.6f},{y_current:.6f},{next_x:.6f},{next_y:.6f}"
                y_current += y_step
            x_current += x_step

# 增强请求处理器
class APIClient:
    def __init__(self, api_key):
        self.api_key = api_key
        self.interval = 1.2  # 初始请求间隔
        self.last_request = 0
        self.error_log = open('api_errors.log', 'a')
    
    def safe_request(self, url):
        """带流量控制的请求"""
        try:
            # 流量控制
            elapsed = time.time() - self.last_request
            if elapsed < self.interval:
                time.sleep(self.interval - elapsed)
                
            response = requests.get(url, timeout=15)
            self.last_request = time.time()
            
            if response.status_code == 200:
                return response.json()
            return {'infocode': 'HTTP_ERROR', 'info': f'HTTP {response.status_code}'}
            
        except Exception as e:
            self.error_log.write(f"{datetime.datetime.now()} - {url} - {str(e)}\n")
            return None

# 主处理流程
def main():
    api_key = '113a3d4788bba823785a72850b86ffbd'
    city_code = '420100'
    target_area = '113.41,29.58,115.05,31.22'
    
    # 初始化组件
    loc_div = EnhancedLocaDiv(target_area)
    client = APIClient(api_key)
    
    # 创建输出文件
    catch_time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    with open(f'traffic_segment_{catch_time}.csv', 'w', encoding='utf-8-sig') as f3:
        f3.write('rname,rdirection,rangle,rspeed,x_s,y_s,x_e,y_e\n')
        
        for grid in loc_div.generate_grids():
            print(f"Processing: {grid}")
            loca = f"{grid.split(',')[0]},{grid.split(',')[1]};{grid.split(',')[2]},{grid.split(',')[3]}"
            
            # 构建请求URL
            url = (f'https://restapi.amap.com/v3/traffic/status/rectangle?'
                  f'key={api_key}&rectangle={loca}&adcode={city_code}'
                  f'&extensions=all&output=json')
            
            # 带重试机制的请求
            max_retries = 3
            for attempt in range(max_retries):
                data = client.safe_request(url)
                if not data:
                    continue
                    
                # 处理API响应
                if data.get('infocode') == '10000':
                    process_data(data, f3)
                    break
                else:
                    handle_api_error(data, grid, client)
                    if data.get('infocode') == '10021':
                        time.sleep(2 ** attempt)  # 指数退避
                    elif data.get('infocode') == '20003':
                        subdivide_and_retry(grid)  # 分割异常区域
                        break
            else:
                print(f"Failed after {max_retries} retries: {grid}")

def process_data(data, file):
    """处理有效数据"""
    try:
        for road in data['trafficinfo']['roads']:
            rname = road.get('name', 'NaN').replace('"', '""')
            rdirection = road.get('direction', 'NaN')
            rangle = road.get('angle', 'NaN')
            rspeed = road.get('speed', 'NaN')
            polyline = road.get('polyline', '').split(';')
            
            # 处理线段
            for i in range(1, len(polyline)):
                try:
                    # 坐标转换
                    x1, y1 = map(float, polyline[i-1].split(','))
                    x2, y2 = map(float, polyline[i].split(','))
                    x1_wgs, y1_wgs = coordTrans.gcj02_to_wgs84(x1, y1)
                    x2_wgs, y2_wgs = coordTrans.gcj02_to_wgs84(x2, y2)
                    
                    # 写入文件
                    line = f'"{rname}",{rdirection},{rangle},{rspeed},'
                    line += f'{x1_wgs:.6f},{y1_wgs:.6f},{x2_wgs:.6f},{y2_wgs:.6f}\n'
                    file.write(line)
                except Exception as e:
                    print(f"坐标转换失败: {str(e)}")
    except KeyError:
        pass

def handle_api_error(data, grid, client):
    """错误处理"""
    error_code = data.get('infocode')
    error_msg = {
        'timestamp': datetime.datetime.now().isoformat(),
        'grid': grid,
        'code': error_code,
        'message': data.get('info')
    }
    client.error_log.write(json.dumps(error_msg) + '\n')
    
    # 动态调整请求间隔
    if error_code == '10021':
        client.interval = min(5.0, client.interval * 1.5)
        print(f"QPS超限，新间隔: {client.interval:.2f}s")

def subdivide_and_retry(grid):
    """对问题区域进行二次分割"""
    print(f"二次分割区域: {grid}")
    sub_div = EnhancedLocaDiv(grid)
    for sub_grid in sub_div.generate_grids():
        main.process_grid(sub_grid)  # 需要实现网格队列管理

if __name__ == '__main__':
    main()
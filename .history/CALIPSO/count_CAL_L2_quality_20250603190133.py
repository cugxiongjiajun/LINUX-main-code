import numpy as np
import glob
import os
import csv
from datetime import datetime, timedelta
from pyhdf.SD import SD, SDC
from tqdm import tqdm
import calendar

def read_calipso_l2_day(year, mon, day, t='*'):
    """读取CALIOP L2一天的数据"""
    try:
        d = datetime(int(year), int(mon), int(day))
        c = d.strftime("%Y-%m-%d").split('-')
        pattern = f"/data2/jjxiong/CAL_L2_AP_4.51_110_120_35_45/CAL_LID_L2_05kmAPro-Standard-V4-51.{c[0]}-{c[1]}-{c[2]}*{t}_Subset.hdf"
        filelist = glob.glob(pattern)
        
        if not filelist:
            return None
        
        # 初始化变量
        lon, lat, time, surface_altitude = [], [], [], []
        T = EC = ECU = EQF = AVD = CAD = CF = IGBP = None
        sat_altitude = None
        total_profiles = 0
        
        for filename in filelist:
            try:
                data = SD(filename, SDC.READ)
                
                # 首次读取时获取卫星高度
                if sat_altitude is None:
                    sat_altitude = np.array(data.select("Lidar_Data_Altitudes").get())
                
                # 读取数据
                file_lon = np.array(data.select("Longitude").get())[:, 1]
                file_lat = np.array(data.select("Latitude").get())[:, 1]
                lon.append(file_lon)
                lat.append(file_lat)
                time.append(np.array(data.select("Profile_Time").get())[:, 1])
                surface_altitude.append(np.array(data.select("Surface_Elevation_Statistics").get())[:, 2])
                
                total_profiles += len(file_lon)
                
                # 处理多维数据
                if EC is None:
                    EC = np.array(data.select("Extinction_Coefficient_532").get())
                else:
                    EC = np.vstack((EC, np.array(data.select("Extinction_Coefficient_532").get())))
                
                if ECU is None:
                    ECU = np.array(data.select("Extinction_Coefficient_Uncertainty_532").get())
                else:
                    ECU = np.vstack((ECU, np.array(data.select("Extinction_Coefficient_Uncertainty_532").get())))
                
                if EQF is None:
                    EQF = np.array(data.select("Extinction_QC_Flag_532").get()[:, :, 0])
                else:
                    EQF = np.vstack((EQF, np.array(data.select("Extinction_QC_Flag_532").get()[:, :, 0])))
                
                if AVD is None:
                    AVD = np.array(data.select("Atmospheric_Volume_Description").get()[:, :, 0])
                else:
                    AVD = np.vstack((AVD, np.array(data.select("Atmospheric_Volume_Description").get()[:, :, 0])))
                
                if CAD is None:
                    CAD = np.array(data.select("CAD_Score").get()[:, :, 0])
                else:
                    CAD = np.vstack((CAD, np.array(data.select("CAD_Score").get()[:, :, 0])))
                
                if CF is None:
                    CF = np.array(data.select("Cloud_Layer_Fraction").get())
                else:
                    CF = np.vstack((CF, np.array(data.select("Cloud_Layer_Fraction").get())))
                
                if T is None:
                    T = np.array(data.select("Temperature").get())
                else:
                    T = np.vstack((T, np.array(data.select("Temperature").get())))
                
                if IGBP is None:
                    IGBP = np.array(data.select("IGBP_Surface_Type").get())
                else:
                    IGBP = np.vstack((IGBP, np.array(data.select("IGBP_Surface_Type").get())))
                
                data.end()
                
            except Exception as e:
                print(f"Error processing {filename}: {str(e)}")
                continue
        
        # 合并列表数据
        lon = np.hstack(lon) if lon else np.array([])
        lat = np.hstack(lat) if lat else np.array([])
        time = np.hstack(time) if time else np.array([])
        surface_altitude = np.hstack(surface_altitude) if surface_altitude else np.array([])
        
        return {
            'lon': lon, 'lat': lat, 'time': time, 
            'EC': EC, 'ECU': ECU, 'EQF': EQF, 
            'AVD': AVD, 'CAD': CAD, 'CF': CF, 
            'surface_altitude': surface_altitude, 
            'T': T, 'IGBP': IGBP,
            'sat_altitude': sat_altitude,
            'total_profiles': total_profiles
        }
    
    except Exception as e:
        print(f"Error reading data for {year}-{mon}-{day}: {str(e)}")
        return None

def quality_control(data, range1=[114, 119, 36, 41]):
    """执行质量控制并返回统计结果"""
    if data is None:
        return None
        
    lon = data['lon']
    lat = data['lat']
    EC = data['EC']
    AVD = data['AVD']
    CAD = data['CAD']
    EQF = data['EQF']
    ECU = data['ECU']
    CF = data['CF']
    surface_altitude = data['surface_altitude']
    T = data['T']
    IGBP = data['IGBP']
    sat_altitude = data['sat_altitude']
    
    if len(lon) == 0 or EC is None:
        return {
            'total_in_region': 0,
            'valid_profiles': 0,
            'valid_points': 0
        }
    
    # 质量控制计数器
    total_in_region = 0
    valid_profiles = 0
    valid_points = 0
    
    for x in range(len(lon)):
        # 区域筛选
        if IGBP[x] == 17:
            continue
        if not (range1[0] <= lon[x] <= range1[1]):
            continue
        if not (range1[2] <= lat[x] <= range1[3]):
            continue
            
        total_in_region += 1
        profile_has_valid = False
        
        for y in range(190, EC.shape[1]):
            # 跳过无效条件
            if CF[x, y] > 28:
                continue
            if ECU[x, y] == 99.9:
                continue
                
            avd_bin = bin(AVD[x, y])[2:].zfill(16)
            elevation = sat_altitude[y] - surface_altitude[x]
            
            # AVD类型检查
            if avd_bin[-3:] == '011':  # 气溶胶层
                # 附加质量控制条件
                if not (avd_bin[-12:-9] in ['010', '011', '101', '111', '110']):
                    continue
                if not (-100 <= CAD[x, y] <= -20):
                    continue
                if EQF[x, y] not in [0, 1, 16, 18]:
                    continue
                
                # 边界检查
                if y == EC.shape[1] - 1:
                    if x > 0:
                        avd_t_bin = bin(AVD[x, y-1])[2:].zfill(16)
                        if (sat_altitude[y] > 4 and 
                            avd_t_bin[-3:] == "010" and 
                            avd_t_bin[-7:-5] in ["11", "01"]):
                            continue
                    
                # 上下层检查
                if y > 0 and y < EC.shape[1] - 1:
                    avd_t_bin = bin(AVD[x, y-1])[2:].zfill(16)
                    avd_b_bin = bin(AVD[x, y+1])[2:].zfill(16)
                    if ((avd_t_bin[-3:] == "010" and avd_t_bin[-12:-9] in ["001", "101", "111"]) or
                        (avd_b_bin[-3:] == "010" and avd_b_bin[-12:-9] in ["001", "101", "111"])):
                        continue
                
                # 侧向检查
                if avd_bin[-16:-13] == '101':
                    if x > 0 and x < len(lon)-1:
                        avd_l_bin = bin(AVD[x-1, y])[2:].zfill(16)
                        avd_r_bin = bin(AVD[x+1, y])[2:].zfill(16)
                        if avd_l_bin[-3:] != '011' and avd_r_bin[-3:] != '011':
                            continue
            
            elif avd_bin[-3:] == '001':  # 地表
                if elevation >= 0.25:
                    continue
            else:  # 其他类型跳过
                continue
                
            # 最终有效性检查
            if not (0 <= EC[x, y] <= 2):
                continue
            if elevation < 0.18:
                continue
                
            # 标记有效点
            valid_points += 1
            profile_has_valid = True
            
        if profile_has_valid:
            valid_profiles += 1
            
    return {
        'total_in_region': total_in_region,
        'valid_profiles': valid_profiles,
        'valid_points': valid_points
    }

def process_year(year, output_dir="caliop_stats"):
    """处理一整年的数据并保存结果"""
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"caliop_stats_{year}.csv")
    
    # 创建CSV文件并写入表头
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            'Date', 'Day_Total', 'Day_InRegion', 'Day_ValidProfiles', 'Day_ValidPoints',
            'Night_Total', 'Night_InRegion', 'Night_ValidProfiles', 'Night_ValidPoints'
        ])
    
    # 遍历该年的每一天
    start_date = datetime(year, 1, 1)
    end_date = datetime(year, 12, 31)
    current_date = start_date
    
    # 使用tqdm显示进度条
    total_days = (end_date - start_date).days + 1
    with tqdm(total=total_days, desc=f"Processing {year}") as pbar:
        while current_date <= end_date:
            date_str = current_date.strftime("%Y-%m-%d")
            year_str = str(current_date.year)
            mon_str = str(current_date.month).zfill(2)
            day_str = str(current_date.day).zfill(2)
            
            # 初始化结果字典
            results = {
                'date': date_str,
                'day': {'total': 0, 'in_region': 0, 'valid_profiles': 0, 'valid_points': 0},
                'night': {'total': 0, 'in_region': 0, 'valid_profiles': 0, 'valid_points': 0}
            }
            
            try:
                # 处理白天数据
                day_data = read_calipso_l2_day(year_str, mon_str, day_str, t='D')
                if day_data is not None:
                    results['day']['total'] = day_data['total_profiles']
                    day_qc = quality_control(day_data)
                    results['day']['in_region'] = day_qc['total_in_region']
                    results['day']['valid_profiles'] = day_qc['valid_profiles']
                    results['day']['valid_points'] = day_qc['valid_points']
                
                # 处理夜晚数据
                night_data = read_calipso_l2_day(year_str, mon_str, day_str, t='N')
                if night_data is not None:
                    results['night']['total'] = night_data['total_profiles']
                    night_qc = quality_control(night_data)
                    results['night']['in_region'] = night_qc['total_in_region']
                    results['night']['valid_profiles'] = night_qc['valid_profiles']
                    results['night']['valid_points'] = night_qc['valid_points']
            
            except Exception as e:
                print(f"Error processing {date_str}: {str(e)}")
            
            # 将结果写入CSV
            with open(output_file, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([
                    results['date'],
                    results['day']['total'], results['day']['in_region'], 
                    results['day']['valid_profiles'], results['day']['valid_points'],
                    results['night']['total'], results['night']['in_region'], 
                    results['night']['valid_profiles'], results['night']['valid_points']
                ])
            
            current_date += timedelta(days=1)
            pbar.update(1)
    
    print(f"Completed processing for year {year}. Results saved to {output_file}")

def summarize_results(start_year=2007, end_year=2022, output_dir="/home/jjxiong"):
    """汇总多年结果并生成年度统计"""
    summary_file = os.path.join(output_dir, "caliop_summary.csv")
    
    # 初始化年度统计
    annual_stats = {}
    for year in range(start_year, end_year + 1):
        annual_stats[year] = {
            'day_total': 0, 'day_in_region': 0, 'day_valid_profiles': 0, 'day_valid_points': 0,
            'night_total': 0, 'night_in_region': 0, 'night_valid_profiles': 0, 'night_valid_points': 0
        }
    
    # 汇总所有年份的数据
    for year in range(start_year, end_year + 1):
        year_file = os.path.join(output_dir, f"caliop_stats_{year}.csv")
        
        if not os.path.exists(year_file):
            print(f"Warning: File not found for year {year}: {year_file}")
            continue
        
        with open(year_file, 'r') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                # 跳过表头
                if row['Date'] == 'Date':
                    continue
                
                # 累加统计
                annual_stats[year]['day_total'] += int(row['Day_Total'])
                annual_stats[year]['day_in_region'] += int(row['Day_InRegion'])
                annual_stats[year]['day_valid_profiles'] += int(row['Day_ValidProfiles'])
                annual_stats[year]['day_valid_points'] += int(row['Day_ValidPoints'])
                
                annual_stats[year]['night_total'] += int(row['Night_Total'])
                annual_stats[year]['night_in_region'] += int(row['Night_InRegion'])
                annual_stats[year]['night_valid_profiles'] += int(row['Night_ValidProfiles'])
                annual_stats[year]['night_valid_points'] += int(row['Night_ValidPoints'])
    
    # 写入汇总文件
    with open(summary_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            'Year', 
            'Day_Total', 'Day_InRegion', 'Day_ValidProfiles', 'Day_ValidPoints',
            'Night_Total', 'Night_InRegion', 'Night_ValidProfiles', 'Night_ValidPoints',
            'Day_ValidRatio', 'Night_ValidRatio'
        ])
        
        for year, stats in annual_stats.items():
            day_ratio = stats['day_valid_profiles'] / stats['day_in_region'] if stats['day_in_region'] > 0 else 0
            night_ratio = stats['night_valid_profiles'] / stats['night_in_region'] if stats['night_in_region'] > 0 else 0
            
            writer.writerow([
                year,
                stats['day_total'], stats['day_in_region'], 
                stats['day_valid_profiles'], stats['day_valid_points'],
                stats['night_total'], stats['night_in_region'], 
                stats['night_valid_profiles'], stats['night_valid_points'],
                f"{day_ratio:.4f}", f"{night_ratio:.4f}"
            ])
    
    print(f"Summary report saved to {summary_file}")

if __name__ == "__main__":
    # 处理2007-2022年数据
    for year in range(2007, 2023):
        process_year(year)
    
    # 生成汇总报告
    summarize_results()
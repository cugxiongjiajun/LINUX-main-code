import numpy as np
import glob
import os
import csv
from datetime import datetime, timedelta
from pyhdf.SD import SD, SDC
import calendar
import time
import traceback

# 配置日志记录
def setup_logger():
    import logging
    logger = logging.getLogger('CALIOP_Processor')
    logger.setLevel(logging.INFO)
    
    # 创建文件处理器
    file_handler = logging.FileHandler('caliop_processing.log')
    file_handler.setLevel(logging.INFO)
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 创建格式化器
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加处理器到日志记录器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logger()

def read_calipso_l2_day(year, mon, day, t='*'):
    """读取CALIOP L2一天的数据，返回原始剖面数量和研究区域内剖面数量"""
    try:
        start_time = time.time()
        # 创建日期对象
        d = datetime(int(year), int(mon), int(day))
        date_str = d.strftime("%Y-%m-%d")
        c = date_str.split('-')
        
        # 构建文件路径模式
        pattern = f"/data2/jjxiong/CAL_L2_AP_4.51_110_120_35_45/CAL_LID_L2_05kmAPro-Standard-V4-51.{c[0]}-{c[1]}-{c[2]}*{t}_Subset.hdf"
        logger.info(f"Searching for files with pattern: {pattern}")
        
        filelist = glob.glob(pattern)
        
        if not filelist:
            logger.warning(f"No files found for {date_str} and type {t}")
            return {
                'date': date_str,
                'type': t,
                'total_profiles': 0,
                'in_region': 0,
                'valid_profiles': 0,
                'valid_points': 0,
                'error': "No files found"
            }
        
        logger.info(f"Found {len(filelist)} files for {date_str} type {t}")
        
        # 初始化变量
        total_profiles = 0
        in_region_count = 0
        
        # 仅读取位置数据以确定研究区域内剖面数量
        for filename in filelist:
            try:
                logger.info(f"Processing file: {filename}")
                data = SD(filename, SDC.READ)
                
                # 读取经度和纬度
                lon_data = np.array(data.select("Longitude").get())[:, 1]
                lat_data = np.array(data.select("Latitude").get())[:, 1]
                igbp_data = np.array(data.select("IGBP_Surface_Type").get())
                
                # 计算该文件中的剖面数量
                file_profiles = len(lon_data)
                total_profiles += file_profiles
                
                # 计算研究区域内的剖面数量
                for i in range(file_profiles):
                    # 跳过水体
                    if igbp_data[i] == 17:
                        continue
                    # 检查是否在研究区域内
                    if (114 <= lon_data[i] <= 119) and (36 <= lat_data[i] <= 41):
                        in_region_count += 1
                
                data.end()
                
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")
                traceback.print_exc()
                continue
        
        logger.info(f"Total profiles: {total_profiles}, In region: {in_region_count}")
        
        return {
            'date': date_str,
            'type': t,
            'total_profiles': total_profiles,
            'in_region': in_region_count,
            'processing_time': time.time() - start_time
        }
    
    except Exception as e:
        logger.error(f"Error in read_calipso_l2_day for {year}-{mon}-{day} type {t}: {str(e)}")
        traceback.print_exc()
        return {
            'date': f"{year}-{mon}-{day}",
            'type': t,
            'total_profiles': 0,
            'in_region': 0,
            'error': str(e)
        }

def get_valid_profiles_count(year, mon, day, t='*'):
    """获取质量控制后的有效剖面数量"""
    try:
        start_time = time.time()
        # 创建日期对象
        d = datetime(int(year), int(mon), int(day))
        date_str = d.strftime("%Y-%m-%d")
        c = date_str.split('-')
        
        # 构建文件路径模式
        pattern = f"/data2/jjxiong/CAL_L2_AP_4.51_110_120_35_45/CAL_LID_L2_05kmAPro-Standard-V4-51.{c[0]}-{c[1]}-{c[2]}*{t}_Subset.hdf"
        filelist = glob.glob(pattern)
        
        if not filelist:
            return {
                'date': date_str,
                'type': t,
                'valid_profiles': 0,
                'valid_points': 0
            }
        
        # 初始化计数器
        valid_profiles = 0
        valid_points = 0
        
        # 处理每个文件
        for filename in filelist:
            try:
                data = SD(filename, SDC.READ)
                
                # 读取必要数据
                lon = np.array(data.select("Longitude").get())[:, 1]
                lat = np.array(data.select("Latitude").get())[:, 1]
                igbp = np.array(data.select("IGBP_Surface_Type").get())
                avd = np.array(data.select("Atmospheric_Volume_Description").get())[:, :, 0]
                cad = np.array(data.select("CAD_Score").get())[:, :, 0]
                eqf = np.array(data.select("Extinction_QC_Flag_532").get())[:, :, 0]
                ecu = np.array(data.select("Extinction_Coefficient_Uncertainty_532").get())
                cf = np.array(data.select("Cloud_Layer_Fraction").get())
                surface_alt = np.array(data.select("Surface_Elevation_Statistics").get())[:, 2]
                sat_alt = np.array(data.select("Lidar_Data_Altitudes").get())
                
                # 获取剖面数量
                num_profiles = len(lon)
                
                # 对每个剖面进行质量控制
                for x in range(num_profiles):
                    # 跳过水体和区域外
                    if igbp[x] == 17:
                        continue
                    if not (114 <= lon[x] <= 119) or not (36 <= lat[x] <= 41):
                        continue
                    
                    profile_valid = False
                    
                    # 对每个高度层进行质量控制
                    for y in range(190, len(sat_alt)):
                        # 质量控制逻辑 (使用您的代码)
                        elevation = sat_alt[y] - surface_alt[x]
                        
                        # 跳过云层和高不确定性
                        if cf[x, y] > 28 or ecu[x, y] == 99.9:
                            continue
                            
                        # 转换为二进制字符串
                        avd_bin = bin(avd[x, y])[2:].zfill(16)
                        
                        # 气溶胶层质量控制
                        if avd_bin[-3:] == '011':  # 气溶胶层
                            # 检查气溶胶类型
                            if not (avd_bin[-12:-9] in ['010', '011', '101', '111', '110']):
                                continue
                            # CAD分数检查
                            if not (-100 <= cad[x, y] <= -20):
                                continue
                            # 质量标志检查
                            if eqf[x, y] not in [0, 1, 16, 18]:
                                continue
                            
                            # 边界检查
                            if y == len(sat_alt) - 1:
                                if x > 0:
                                    avd_t_bin = bin(avd[x, y-1])[2:].zfill(16)
                                    if (sat_alt[y] > 4 and 
                                        avd_t_bin[-3:] == "010" and 
                                        avd_t_bin[-7:-5] in ["11", "01"]):
                                        continue
                            
                            # 上下层检查
                            if y > 0 and y < len(sat_alt) - 1:
                                avd_t_bin = bin(avd[x, y-1])[2:].zfill(16)
                                avd_b_bin = bin(avd[x, y+1])[2:].zfill(16)
                                if ((avd_t_bin[-3:] == "010" and avd_t_bin[-12:-9] in ["001", "101", "111"]) or
                                    (avd_b_bin[-3:] == "010" and avd_b_bin[-12:-9] in ["001", "101", "111"])):
                                    continue
                            
                            # 侧向检查
                            if avd_bin[-16:-13] == '101':
                                if x > 0 and x < num_profiles - 1:
                                    avd_l_bin = bin(avd[x-1, y])[2:].zfill(16)
                                    avd_r_bin = bin(avd[x+1, y])[2:].zfill(16)
                                    if avd_l_bin[-3:] != '011' and avd_r_bin[-3:] != '011':
                                        continue
                        
                        elif avd_bin[-3:] == '001':  # 地表
                            if elevation >= 0.25:
                                continue
                        else:  # 其他类型
                            continue
                        
                        # 如果通过所有检查，标记为有效点
                        valid_points += 1
                        profile_valid = True
                    
                    if profile_valid:
                        valid_profiles += 1
                
                data.end()
                
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")
                continue
        
        logger.info(f"Valid profiles for {date_str} {t}: {valid_profiles}, Valid points: {valid_points}")
        
        return {
            'date': date_str,
            'type': t,
            'valid_profiles': valid_profiles,
            'valid_points': valid_points,
            'processing_time': time.time() - start_time
        }
    
    except Exception as e:
        logger.error(f"Error in get_valid_profiles_count for {year}-{mon}-{day} type {t}: {str(e)}")
        return {
            'date': f"{year}-{mon}-{day}",
            'type': t,
            'valid_profiles': 0,
            'valid_points': 0,
            'error': str(e)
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
            'Night_Total', 'Night_InRegion', 'Night_ValidProfiles', 'Night_ValidPoints',
            'Day_ProcessingTime', 'Night_ProcessingTime'
        ])
    
    # 遍历该年的每一天
    start_date = datetime(year, 1, 1)
    end_date = datetime(year, 12, 31)
    current_date = start_date
    
    # 处理每一天的数据
    while current_date <= end_date:
        date_str = current_date.strftime("%Y-%m-%d")
        year_str = str(current_date.year)
        mon_str = str(current_date.month).zfill(2)
        day_str = str(current_date.day).zfill(2)
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing {date_str}")
        logger.info("="*80)
        
        # 初始化结果
        results = {
            'date': date_str,
            'day': {'total': 0, 'in_region': 0, 'valid_profiles': 0, 'valid_points': 0, 'processing_time': 0},
            'night': {'total': 0, 'in_region': 0, 'valid_profiles': 0, 'valid_points': 0, 'processing_time': 0}
        }
        
        try:
            # 处理白天数据 - 原始剖面数量
            day_raw = read_calipso_l2_day(year_str, mon_str, day_str, t='D')
            if day_raw:
                results['day']['total'] = day_raw['total_profiles']
                results['day']['in_region'] = day_raw['in_region']
                results['day']['processing_time'] = day_raw.get('processing_time', 0)
            
            # 处理白天数据 - 有效剖面数量
            day_valid = get_valid_profiles_count(year_str, mon_str, day_str, t='D')
            if day_valid:
                results['day']['valid_profiles'] = day_valid['valid_profiles']
                results['day']['valid_points'] = day_valid['valid_points']
                results['day']['processing_time'] += day_valid.get('processing_time', 0)
            
            # 处理夜晚数据 - 原始剖面数量
            night_raw = read_calipso_l2_day(year_str, mon_str, day_str, t='N')
            if night_raw:
                results['night']['total'] = night_raw['total_profiles']
                results['night']['in_region'] = night_raw['in_region']
                results['night']['processing_time'] = night_raw.get('processing_time', 0)
            
            # 处理夜晚数据 - 有效剖面数量
            night_valid = get_valid_profiles_count(year_str, mon_str, day_str, t='N')
            if night_valid:
                results['night']['valid_profiles'] = night_valid['valid_profiles']
                results['night']['valid_points'] = night_valid['valid_points']
                results['night']['processing_time'] += night_valid.get('processing_time', 0)
            
        except Exception as e:
            logger.error(f"Error processing {date_str}: {str(e)}")
            traceback.print_exc()
        
        # 将结果写入CSV
        with open(output_file, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                results['date'],
                results['day']['total'], results['day']['in_region'], 
                results['day']['valid_profiles'], results['day']['valid_points'],
                results['night']['total'], results['night']['in_region'], 
                results['night']['valid_profiles'], results['night']['valid_points'],
                results['day']['processing_time'], results['night']['processing_time']
            ])
        
        logger.info(f"Day results: Total={results['day']['total']}, InRegion={results['day']['in_region']}, Valid={results['day']['valid_profiles']}")
        logger.info(f"Night results: Total={results['night']['total']}, InRegion={results['night']['in_region']}, Valid={results['night']['valid_profiles']}")
        
        # 移动到下一天
        current_date += timedelta(days=1)
    
    logger.info(f"Completed processing for year {year}. Results saved to {output_file}")
    return output_file

def summarize_results(start_year=2007, end_year=2022, output_dir="/home/jjxiong"):
    """汇总多年结果并生成年度统计报告"""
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
            logger.warning(f"File not found for year {year}: {year_file}")
            continue
        
        with open(year_file, 'r') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                # 跳过表头
                if row['Date'] == 'Date':
                    continue
                
                # 累加统计
                try:
                    annual_stats[year]['day_total'] += int(row['Day_Total'])
                    annual_stats[year]['day_in_region'] += int(row['Day_InRegion'])
                    annual_stats[year]['day_valid_profiles'] += int(row['Day_ValidProfiles'])
                    annual_stats[year]['day_valid_points'] += int(row['Day_ValidPoints'])
                    
                    annual_stats[year]['night_total'] += int(row['Night_Total'])
                    annual_stats[year]['night_in_region'] += int(row['Night_InRegion'])
                    annual_stats[year]['night_valid_profiles'] += int(row['Night_ValidProfiles'])
                    annual_stats[year]['night_valid_points'] += int(row['Night_ValidPoints'])
                except ValueError:
                    logger.warning(f"Invalid data in {year_file} for {row['Date']}")
                    continue
    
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
    
    logger.info(f"Summary report saved to {summary_file}")
    return summary_file

def process_all_years(start_year=2007, end_year=2022):
    """处理所有年份的数据"""
    # 创建主输出目录
    main_output_dir = "caliop_stats"
    os.makedirs(main_output_dir, exist_ok=True)
    
    # 处理每一年
    for year in range(start_year, end_year + 1):
        logger.info(f"\n{'#' * 60}")
        logger.info(f"STARTING PROCESSING FOR YEAR {year}")
        logger.info(f"{'#' * 60}")
        
        try:
            start_time = time.time()
            process_year(year, main_output_dir)
            elapsed = time.time() - start_time
            logger.info(f"Year {year} processed in {elapsed/3600:.2f} hours")
        except Exception as e:
            logger.error(f"Failed to process year {year}: {str(e)}")
            traceback.print_exc()
    
    # 生成汇总报告
    summarize_results(start_year, end_year, main_output_dir)
    
    logger.info(f"\n{'*' * 60}")
    logger.info(f"COMPLETED PROCESSING YEARS {start_year}-{end_year}")
    logger.info(f"{'*' * 60}")

if __name__ == "__main__":
    # 处理2007-2022年所有数据
    process_all_years(2007, 2022)
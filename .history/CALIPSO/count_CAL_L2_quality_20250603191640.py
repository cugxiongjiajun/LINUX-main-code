import numpy as np
import glob
from pyhdf.SD import SD, SDC
from datetime import datetime

# 修改读取函数以返回卫星高度和原始剖面数量
def read_calipso_l2_day(year, mon, day, t='*'):
    d = datetime.strptime(f"{year}{mon}{day}", "%Y%m%d").date()
    b = str(d)
    c = b.split('-')
    filelist = glob.glob(f"/data2/jjxiong/CAL_L2_AP_4.51_110_120_35_45/CAL_LID_L2_05kmAPro-Standard-V4-51.{c[0]}-{c[1]}-{c[2]}*{t}_Subset.hdf")
    
    # 初始化变量
    lon, lat, time, surface_altitude = [], [], [], []
    T = EC = ECU = EQF = AVD = CAD = CF = IGBP = None
    sat_altitude = None
    total_profiles = 0  # 原始剖面计数器
    
    for filename in filelist:
        data = SD(filename)
        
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
        
        # 统计原始剖面数量
        total_profiles += len(file_lon)
        
        # 处理多维数据
        datasets = {
            'CF': "Cloud_Layer_Fraction",
            'EC': "Extinction_Coefficient_532",
            'ECU': "Extinction_Coefficient_Uncertainty_532",
            'EQF': ("Extinction_QC_Flag_532", 0),
            'AVD': ("Atmospheric_Volume_Description", 0),
            'CAD': ("CAD_Score", 0),
            'T': "Temperature",
            'IGBP': "IGBP_Surface_Type"
        }
        
        for var, spec in datasets.items():
            if isinstance(spec, tuple):
                data_arr = np.array(data.select(spec[0]).get())[:, :, spec[1]]
            else:
                data_arr = np.array(data.select(spec).get())
            
            if locals()[var] is None:
                locals()[var] = data_arr
            else:
                locals()[var] = np.vstack((locals()[var], data_arr))
    
    # 合并列表数据
    lon = np.hstack(lon)
    lat = np.hstack(lat)
    time = np.hstack(time)
    surface_altitude = np.hstack(surface_altitude)
    
    return {
        'lon': lon, 'lat': lat, 'time': time, 
        'EC': EC, 'ECU': ECU, 'EQF': EQF, 
        'AVD': AVD, 'CAD': CAD, 'CF': CF, 
        'surface_altitude': surface_altitude, 
        'T': T, 'IGBP': IGBP,
        'sat_altitude': sat_altitude,
        'total_profiles': total_profiles
    }

# 修改质量控制函数以返回统计结果
def quality_control(data, range1=[114, 119, 36, 41]):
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
    
    # 质量控制计数器
    total_in_region = 0      # 区域内总剖面
    valid_profiles = 0       # 有效剖面（至少有一个有效数据点）
    valid_points = 0         # 有效数据点总数
    
    # 新数组存储有效数据
    valid_mask = np.zeros_like(EC, dtype=bool)
    
    for x in range(len(lon)):
        # 区域筛选
        if (IGBP[x] == 17 or 
            not (range1[0] <= lon[x] <= range1[1]) or 
            not (range1[2] <= lat[x] <= range1[3])):
            continue
            
        total_in_region += 1
        profile_has_valid = False  # 标记该剖面是否有有效点
        
        for y in range(190, EC.shape[1]):
            elevation = sat_altitude[y] - surface_altitude[x]
            
            # 跳过无效条件
            if CF[x, y] > 28 or ECU[x, y] == 99.9:
                continue
                
            avd_bin = bin(AVD[x, y])[2:].zfill(16)
            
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
            if not (0 <= EC[x, y] <= 2) or elevation < 0.18:
                continue
                
            # 标记有效点
            valid_mask[x, y] = True
            valid_points += 1
            profile_has_valid = True
            
        if profile_has_valid:
            valid_profiles += 1
            
    return {
        'total_in_region': total_in_region,
        'valid_profiles': valid_profiles,
        'valid_points': valid_points,
        'valid_mask': valid_mask
    }

# 主统计函数
def calculate_qc_stats(year, month, day):
    # 昼夜标识符 (根据CALIOP命名规范)
    day_data = read_calipso_l2_day(year, month, day, t='D')  # 白天
    night_data = read_calipso_l2_day(year, month, day, t='N')  # 夜晚
    
    # 质量控制处理
    day_qc = quality_control(day_data)
    night_qc = quality_control(night_data)
    
    # 原始总剖面 (包括区域外)
    total_day_original = day_data['total_profiles']
    total_night_original = night_data['total_profiles']
    
    # 区域内剖面
    total_day_in_region = day_qc['total_in_region']
    total_night_in_region = night_qc['total_in_region']
    
    # 有效剖面
    valid_day = day_qc['valid_profiles']
    valid_night = night_qc['valid_profiles']
    
    # 打印结果
    print(f"=== {year}-{month}-{day} CALIOP L2 统计数据 ===")
    print("\n[质量控制前]")
    print(f"白天总剖面: {total_day_original}")
    print(f"夜晚总剖面: {total_night_original}")
    print(f"白天研究区域内剖面: {total_day_in_region}")
    print(f"夜晚研究区域内剖面: {total_night_in_region}")
    
    print("\n[质量控制后]")
    print(f"白天有效剖面: {valid_day} ({valid_day/total_day_in_region:.1%})")
    print(f"夜晚有效剖面: {valid_night} ({valid_night/total_night_in_region:.1%})")
    print(f"白天有效数据点: {day_qc['valid_points']}")
    print(f"夜晚有效数据点: {night_qc['valid_points']}")
    
    return {
        'day': {
            'total_original': total_day_original,
            'total_in_region': total_day_in_region,
            'valid_profiles': valid_day,
            'valid_points': day_qc['valid_points']
        },
        'night': {
            'total_original': total_night_original,
            'total_in_region': total_night_in_region,
            'valid_profiles': valid_night,
            'valid_points': night_qc['valid_points']
        }
    }

# 示例使用
if __name__ == "__main__":
    # 分析指定日期的数据
    stats = calculate_qc_stats("2017", "07", "1112")
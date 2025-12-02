# ------------------------------------

# @ project     :Resample_MERRA2
# @ Author      :JJXiong
# @ EndTime     :2025/10/24
# @ Email       :2361657963@qq.com
# @ env         :d2l_zh

# ------------------------------------

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import torch
from astral import LocationInfo
from astral.sun import sun
import os

# ------------------------------------

def replace_abnormal_values(data, threshold=2):
    """
    将超过阈值的异常值替换为NaN
    
    Parameters:
    - data: 输入数组
    - threshold: 阈值，超过此值的将被视为异常
    """
    data_clean = data.copy()  # 创建副本，避免修改原数据
    data_clean[data_clean > threshold] = np.nan
    return data_clean

def calculate_residual_with_nan(ec_gc, ec_cal):
    """
    计算 ec_residual = ec_gc - ec_cal，保持NaN位置一致
    """
    # 直接计算差值
    ec_residual = ec_gc - ec_cal
    
    # 确保NaN位置与原始数据一致
    # 如果ec_gc或ec_cal中任意一个为NaN，那么ec_residual也应该是NaN
    nan_mask = np.isnan(ec_gc) | np.isnan(ec_cal)
    ec_residual[nan_mask] = np.nan
    
    return ec_residual

def read_EC_data_day(EC_path,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(EC_path + f'TF-GC-inputdata-EC-{c[0]}{c[1]}{c[2]}.nc', 'r')
    ec_cal = f['EC_cal'][:][:,:,:,:]#(时间、经度、维度、高度)
    ec_gc = f['EC_gc'][:][:,:,:,:]#(时间、经度、维度、高度)
    #ec_residual = f['EC_residual'][:][:,:,:,:]#(时间、经度、维度、高度)
    lon = f['lon'][:]
    lat = f['lat'][:]
    al = f['al'][:]

    ec_gc = replace_abnormal_values(ec_gc)
    ec_residual = calculate_residual_with_nan(ec_gc, ec_cal)

    return lon,lat,ec_cal,ec_gc,ec_residual,al

def read_MERRA2_morelayer_data(MERRA2_path,GC_other_path,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(MERRA2_path + f'resample-MERRA2-{c[0]}{c[1]}{c[2]}.nc', 'r')
    f2 = nc.Dataset( GC_other_path + f'resample-GC-other-morelayer-{c[0]}{c[1]}{c[2]}.nc', 'r')
    var_name = [
        'CLOUD', 'OPTDEPTH', 'QI', 'QL', 
        'TAUCLI', 'TAUCLW', 'DTRAIN', 'OMEGA', 
        'RH', 'U', 'V', 'DQRCU', 'DQRLSAN', 
        'REEVAPCN', 'REEVAPLS', 'CMFMC', 'PFICU',
        'PFILSAN', 'PFLCU', 'PFLLSAN', 'PV', 
        'QV', 'T'
    ]
    var_name2 = [
        # --- 主要气溶胶质量组分 ---
        'AerMassSO4',     # 硫酸盐气溶胶质量浓度
        'AerMassBC',      # 黑碳
        'AerMassPOA',     # 一次有机碳
        'AerMassOPOA',    # 氧化有机碳
        'AerMassNIT',     # 硝酸盐
        'AerMassNH4',     # 铵盐
        'AerMassSAL',     # 海盐
        'AerMassLVOCOA',  # 长链挥发有机物氧化物
        'AerMassSOAIE',   # 异戊二烯SOA
        'AerMassSOAGX',   # 萜烯/芳香族SOA
        'AerMassHMS',     # 含硫羟甲磺酸盐
        'TotalOA',        # 总有机气溶胶
        'PM25',           # PM2.5质量浓度
        'PM10',            # PM10质量浓度
        # --- 表面积和吸湿性质 ---
        'AerSurfAreaHyg_SO4',
        'AerSurfAreaHyg_OCPI',
        'AerSurfAreaHyg_BCPI',
        'AerSurfAreaHyg_SALA',
        'AerHygroscopicGrowth_SO4',
        'AerHygroscopicGrowth_OCPI',
        'AerHygroscopicGrowth_SALA',

        # --- 光学性质 ---
        'AODHyg532nm_SO4',
        'AODHyg532nm_OCPI',
        'AODHyg532nm_BCPI',
        'AODHyg532nm_SALA',
        'AODDust',

        # --- 湿气溶胶辐射和面积效应（关键层过程）---
        'Chem_WetAeroRadiSULF',
        'Chem_WetAeroRadiOC',
        'Chem_WetAeroRadiBC',
        'Chem_WetAeroAreaSULF',
        'Chem_WetAeroAreaOC',
        'Chem_WetAeroAreaBC',

        # --- 干气溶胶辐射性质 ---
        'Chem_AeroRadiSULF',
        'Chem_AeroRadiOC',
        'Chem_AeroRadiBC',
        'Chem_AeroRadiMDUST1',
        'Chem_AeroAreaSULF',
        'Chem_AeroAreaOC',
        'Chem_AeroAreaBC',
        'Chem_AeroAreaMDUST1',
        # --- 核心无机气体组分 ---
        'SpeciesConc_SO2',     # 氧化硫前体
        'SpeciesConc_H2O2',    # 主要氧化剂之一
        'SpeciesConc_O3',      # 臭氧（气相氧化关键）
        'SpeciesConc_NO',      # 氮氧化物
        'SpeciesConc_NO2',
        'SpeciesConc_HNO3',    # 硝酸
        'SpeciesConc_NH3',     # 氨
        'SpeciesConc_CO',      # CO（间接氧化能力代理）
        'SpeciesConc_CH2O',    # 甲醛（光化学活性代理）
        'SpeciesConc_HO2',
        'SpeciesConc_OH',

        # --- 二次有机气溶胶（SOA）前体 ---
        'SpeciesConc_ISOP',    # 异戊二烯
        'SpeciesConc_MVK',     # 异戊二烯氧化物
        'SpeciesConc_MACR',
        'SpeciesConc_MTPA',    # 单萜类产物
        'SpeciesConc_LIMO',    # 萜烯类产物
        'SpeciesConc_TOLU',    # 芳香族前体
        'SpeciesConc_XYLE',    # 二甲苯等芳香族
        'SpeciesConc_BENZ',    # 苯
        'SpeciesConc_SOAGX',   # 模拟萜烯SOA组分
        'SpeciesConc_SOAS',    # 模拟萜烯/芳香族SOA组分

        # --- 特殊含硫/含氧溶解性组分 ---
        'SpeciesConc_HMS',     # 羟甲磺酸盐（云内反应重要）
        'SpeciesConc_HCOOH',   # 甲酸（湿化学重要）
        'SpeciesConc_MSA',     # 甲磺酸（DMS氧化链）
        'SpeciesConc_DMS'      # 海洋源SO₂前体
    ]
    MERRA2_ML_data = []
    for name in var_name:
        MERRA2_ML_data.append(f[name][:])
    for name2 in var_name2:
        MERRA2_ML_data.append(f2[name2][:])
    MERRA2_ML_data = np.array(MERRA2_ML_data)
    
    return MERRA2_ML_data

def read_MERRA2_singlelayer_data(MERRA2_path,year,mon,day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    f = nc.Dataset(MERRA2_path + f'resample-single-MERRA2-{c[0]}{c[1]}{c[2]}.nc', 'r')
    var_name = [
        'PS', 'ALBEDO', 'CLDTOT', 'EFLUX', 'EVAP',
        'FRSEAICE', 'FRSNO', 'GRN', 'GWETROOT',
        'GWETTOP', 'HFLUX', 'LAI', 'LWI', 'LWGNT',
        'LWTUP', 'PARDF', 'PARDR', 'PBLH', 'PRECANV',
        'PRECCON', 'PRECLSC', 'PRECSNO', 'PRECTOT',
        'QV2M', 'SEAICE00', 'SEAICE10', 'SEAICE20',
        'SEAICE30', 'SEAICE40', 'SEAICE50', 'SEAICE60',
        'SEAICE70', 'SEAICE80', 'SEAICE90', 'SLP',
        'SNODP', 'SNOMAS', 'SWGDN', 'TO3', 'TROPPT',
        'TS', 'T2M', 'U10M', 'USTAR', 'V10M', 'Z0M',
        'T10M', 'Q850'
    ]
    MERRA2_SL_data = []
    for name in var_name:
        MERRA2_SL_data.append(f[name][:])
    MERRA2_SL_data = np.array(MERRA2_SL_data)

    return MERRA2_SL_data

def create_24h_daynight_grid_vectorized(lon):
    """
    向量化版本的24小时昼夜分布生成
    """
    # 创建UTC小时数组 (24, 1, 1) 用于广播
    utc_hours = np.arange(24).reshape(24, 1, 1)
    
    # 计算所有位置的当地时间 (24, 33, 31)
    local_hours = (utc_hours + lon / 15.0) % 24
    
    # 昼夜判断
    daynight_24h = ((local_hours >= 6) & (local_hours <= 18)).astype(int)
    
    return daynight_24h

def get_data(YEAR, EC_path, MERRA2_path,  GC_other_path):
    train_ec_rd = []
    train_lon = []
    train_lat = []
    train_al = []
    train_mon = []
    train_dn = []
    train_MERRA2_ML_data = []
    train_MERRA2_SL_data = []

    for year in YEAR:
        for mon in [1, 2, 4, 5, 7, 8, 10, 11]:
            if mon in [1, 5, 7, 8, 10]:
                daynum = 31
            elif mon in [4, 11]:
                daynum = 30
            else:
                if (year % 4 == 0 & year % 100 != 0) | (year % 400 == 0):
                    daynum = 29
                else:
                    daynum = 28
            for day in range(1,daynum+1):
                try:
                    
                    lon,lat,ec_cal,ec_gc,ec_residual,al = read_EC_data_day(EC_path,year,mon,day)
                    MERRA2_ML_data = read_MERRA2_morelayer_data(MERRA2_path, GC_other_path,year,mon,day)
                    MERRA2_SL_data = read_MERRA2_singlelayer_data(MERRA2_path,year,mon,day)

                    dn = create_24h_daynight_grid_vectorized(lon)

                    lon_new = np.tile(lon,(ec_residual.shape[0],1,1))
                    lat_new = np.tile(lat,(ec_residual.shape[0],1,1))
                    al_new = np.tile(al,(ec_residual.shape[0], ec_residual.shape[1], ec_residual.shape[2], ))
                    
                    train_ec_rd.append(ec_residual)
                    train_lon.append(lon_new)
                    train_lat.append(lat_new)
                    train_al.append(al_new)
                    train_mon.append(mon)
                    train_dn.append(dn)
                    train_MERRA2_ML_data.append(MERRA2_ML_data)
                    train_MERRA2_SL_data.append(MERRA2_SL_data)
                    
                except:
                    print(f"{year}-{mon}-{day}" + ' is not found !')
                    continue
    
    train_dn =np.array(train_dn)
    train_ec_rd = np.array(train_ec_rd)
    train_lon = np.array(train_lon)
    train_lat = np.array(train_lat)
    train_al = np.array(train_al)
    train_mon = np.array(train_mon)
    train_MERRA2_ML_data =np.transpose(np.array(train_MERRA2_ML_data),(0, 2, 5, 4, 3, 1))
    train_MERRA2_SL_data =np.transpose(np.array(train_MERRA2_SL_data),(0, 2, 4, 3, 1))
    
    train_mon = np.tile(
        train_mon.reshape(-1, 1, 1, 1),  
        (1, train_ec_rd.shape[1], train_ec_rd.shape[2], train_ec_rd.shape[3])
    )

    train_ec_rd_2d = train_ec_rd.reshape(-1, 23)
    train_lon_2d = train_lon.reshape(-1)
    train_lat_2d = train_lat.reshape(-1)
    train_al_2d = train_al.reshape(-1, 23)
    train_mon_2d = train_mon.reshape(-1)
    train_dn_2d = train_dn.reshape(-1)
    train_MERRA2_ML_data_2d = train_MERRA2_ML_data.reshape(-1, 23, train_MERRA2_ML_data.shape[5])
    train_MERRA2_SL_data_2d = train_MERRA2_SL_data.reshape(-1,train_MERRA2_SL_data.shape[4])

    

    filtered_train_ec_rd_2d = train_ec_rd_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)]
    filtered_train_lon_2d   = train_lon_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_train_lat_2d   = train_lat_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_train_al_2d   = train_al_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)][:,:, np.newaxis]
    filtered_train_mon_2d   = train_mon_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_train_dn_2d   = train_dn_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_train_MERRA2_ML_data_2d   = train_MERRA2_ML_data_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)]
    filtered_train_MERRA2_SL_data_2d   = train_MERRA2_SL_data_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)]

    height_id = torch.arange(filtered_train_ec_rd_2d.shape[1]).repeat(filtered_train_ec_rd_2d.shape[0],1)
    mask = (~np.isnan(filtered_train_ec_rd_2d)).astype(np.int32)

    #print('x_profile', filtered_train_MERRA2_ML_data_2d.shape)
    #print("x_global", filtered_train_MERRA2_SL_data_2d.shape)
    #print("target", filtered_train_ec_rd_2d.shape)
    #print("mask", mask.shape)
    #print("height_value", filtered_train_al_2d.shape)
    #print("height_id", height_id.shape)
    #print("lat", filtered_train_lat_2d.shape)
    #print("lon", filtered_train_lon_2d.shape)
    #print("daynight", filtered_train_dn_2d.shape)
    #print("month", filtered_train_mon_2d.shape)


    return filtered_train_MERRA2_ML_data_2d, filtered_train_MERRA2_SL_data_2d, filtered_train_ec_rd_2d, mask, filtered_train_al_2d, height_id, filtered_train_lat_2d, filtered_train_lon_2d, filtered_train_dn_2d, filtered_train_mon_2d

def get_data_val(YEAR, EC_path, MERRA2_path,  GC_other_path):
    train_ec_rd = []
    train_lon = []
    train_lat = []
    train_al = []
    train_mon = []
    train_dn = []
    train_MERRA2_ML_data = []
    train_MERRA2_SL_data = []

    for year in YEAR:
        for mon in [3, 6, 9, 12]:
            if mon in [3, 12]:
                daynum = 31
            elif mon in [6, 9]:
                daynum = 30
            else:
                if (year % 4 == 0 & year % 100 != 0) | (year % 400 == 0):
                    daynum = 29
                else:
                    daynum = 28
            for day in range(1,daynum+1):
                try:
                    
                    lon,lat,ec_cal,ec_gc,ec_residual,al = read_EC_data_day(EC_path,year,mon,day)
                    MERRA2_ML_data = read_MERRA2_morelayer_data(MERRA2_path, GC_other_path,year,mon,day)
                    MERRA2_SL_data = read_MERRA2_singlelayer_data(MERRA2_path,year,mon,day)

                    dn = create_24h_daynight_grid_vectorized(lon)

                    lon_new = np.tile(lon,(ec_residual.shape[0],1,1))
                    lat_new = np.tile(lat,(ec_residual.shape[0],1,1))
                    al_new = np.tile(al,(ec_residual.shape[0], ec_residual.shape[1], ec_residual.shape[2], ))
                    
                    train_ec_rd.append(ec_residual)
                    train_lon.append(lon_new)
                    train_lat.append(lat_new)
                    train_al.append(al_new)
                    train_mon.append(mon)
                    train_dn.append(dn)
                    train_MERRA2_ML_data.append(MERRA2_ML_data)
                    train_MERRA2_SL_data.append(MERRA2_SL_data)
                    
                except:
                    print(f"{year}-{mon}-{day}" + ' is not found !')
                    continue
    
    train_dn =np.array(train_dn)
    train_ec_rd = np.array(train_ec_rd)
    train_lon = np.array(train_lon)
    train_lat = np.array(train_lat)
    train_al = np.array(train_al)
    train_mon = np.array(train_mon)
    train_MERRA2_ML_data =np.transpose(np.array(train_MERRA2_ML_data),(0, 2, 5, 4, 3, 1))
    train_MERRA2_SL_data =np.transpose(np.array(train_MERRA2_SL_data),(0, 2, 4, 3, 1))
    
    train_mon = np.tile(
        train_mon.reshape(-1, 1, 1, 1),  
        (1, train_ec_rd.shape[1], train_ec_rd.shape[2], train_ec_rd.shape[3])
    )

    train_ec_rd_2d = train_ec_rd.reshape(-1, 23)
    train_lon_2d = train_lon.reshape(-1)
    train_lat_2d = train_lat.reshape(-1)
    train_al_2d = train_al.reshape(-1, 23)
    train_mon_2d = train_mon.reshape(-1)
    train_dn_2d = train_dn.reshape(-1)
    train_MERRA2_ML_data_2d = train_MERRA2_ML_data.reshape(-1, 23, train_MERRA2_ML_data.shape[5])
    train_MERRA2_SL_data_2d = train_MERRA2_SL_data.reshape(-1,train_MERRA2_SL_data.shape[4])

    

    filtered_train_ec_rd_2d = train_ec_rd_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)]
    filtered_train_lon_2d   = train_lon_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_train_lat_2d   = train_lat_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_train_al_2d   = train_al_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)][:,:, np.newaxis]
    filtered_train_mon_2d   = train_mon_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_train_dn_2d   = train_dn_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)].reshape(-1,1)
    filtered_train_MERRA2_ML_data_2d   = train_MERRA2_ML_data_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)]
    filtered_train_MERRA2_SL_data_2d   = train_MERRA2_SL_data_2d[~np.all(np.isnan(train_ec_rd_2d), axis=1)]

    height_id = torch.arange(filtered_train_ec_rd_2d.shape[1]).repeat(filtered_train_ec_rd_2d.shape[0],1)
    mask = (~np.isnan(filtered_train_ec_rd_2d)).astype(np.int32)

    #print('x_profile', filtered_train_MERRA2_ML_data_2d.shape)
    #print("x_global", filtered_train_MERRA2_SL_data_2d.shape)
    #print("target", filtered_train_ec_rd_2d.shape)
    #print("mask", mask.shape)
    #print("height_value", filtered_train_al_2d.shape)
    #print("height_id", height_id.shape)
    #print("lat", filtered_train_lat_2d.shape)
    #print("lon", filtered_train_lon_2d.shape)
    #print("daynight", filtered_train_dn_2d.shape)
    #print("month", filtered_train_mon_2d.shape)


    return filtered_train_MERRA2_ML_data_2d, filtered_train_MERRA2_SL_data_2d, filtered_train_ec_rd_2d, mask, filtered_train_al_2d, height_id, filtered_train_lat_2d, filtered_train_lon_2d, filtered_train_dn_2d, filtered_train_mon_2d


if __name__=="__main__":
    EC_path = '/data2/jjxiong/TF_GC_inputdata/CAL_and_GC/'
    MERRA2_path = '/data2/jjxiong/MERRA2_resample_v2/'
    GC_other_path = '/data2/jjxiong/GC/jjxiong-GC-other/'
    
    ##########################-------train----------#######################
    YEAR = [2017, 2018, 2019]
    x_profile, x_global, target, mask, height_value, height_id, lat, lon, daynight, month = get_data(YEAR, EC_path, MERRA2_path,GC_other_path)
    

    train_data = {
        "x_profile": torch.from_numpy(x_profile).float(),
        "x_global": torch.from_numpy(x_global).float(),
        "target": torch.from_numpy(target).float(),
        "mask": torch.from_numpy(mask).bool(),
        "height_value": torch.from_numpy(height_value).float(),
        "height_id": height_id.long(),  # 整数用long类型
        "lat": torch.from_numpy(lat).float(),
        "lon": torch.from_numpy(lon).float(),
        "daynight": torch.from_numpy(daynight).long(),    # 0/1用long类型
        "month": torch.from_numpy(month).long()           # 月份用long类型
    }
    
    os.makedirs("/data2/jjxiong/TF_GC_inputdata/train_var1", exist_ok=True)
    torch.save(train_data, "/data2/jjxiong/TF_GC_inputdata/train_var1/train_data_exp7.pt")
    print("✅ 数据已保存完成！")

    
    ##########################-------val----------#######################
    YEAR = [2017, 2018, 2019]
    x_profile1, x_global1, target1, mask1, height_value1, height_id1, lat1, lon1, daynight1, month1 = get_data_val(YEAR, EC_path, MERRA2_path,GC_other_path)

    val_data = {
        "x_profile": torch.from_numpy(x_profile1).float(),
        "x_global": torch.from_numpy(x_global1).float(),
        "target": torch.from_numpy(target1).float(),
        "mask": torch.from_numpy(mask1).bool(),
        "height_value": torch.from_numpy(height_value1).float(),
        "height_id": height_id1.long(),  # 整数用long类型
        "lat": torch.from_numpy(lat1).float(),
        "lon": torch.from_numpy(lon1).float(),
        "daynight": torch.from_numpy(daynight1).long(),    # 0/1用long类型
        "month": torch.from_numpy(month1).long()           # 月份用long类型
    }
    os.makedirs("/data2/jjxiong/TF_GC_inputdata/train_var1", exist_ok=True)
    torch.save(val_data, "/data2/jjxiong/TF_GC_inputdata/train_var1/val_data_exp7.pt")
    print("✅ 数据已保存完成！")


# ------------------------------------

# @ project     :Resample_GC
# @ Author      :JJXiong
# @ EndTime     :2025/10/30
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import glob
from scipy.spatial import cKDTree
import itertools

# ------------------------------------

def get_v_grid():
    with open("/home/jjxiong/code/GEOS-Chem/mainlevel72.txt","r",encoding="gbk") as f:
        lev_al = f.readlines()
    edg=lev_al[::2]
    cen=lev_al[1::2]
    EDG=[]
    CEN=[]
    for i in edg:
        i=i[35:41]
        EDG.append(float(i))
    for i in cen:
        i=i[35:41]
        CEN.append(float(i))
    return np.array(CEN[::-1])

def extract_var_by_latlon_robust(lat, lon, var, lat_range, lon_range, return_indices=False):
    """
    更健壮的版本，处理各种边界情况
    """
    
    # 处理经度环绕（如果经度范围跨越 180°）
    lon_min, lon_max = lon_range
    if lon_max < lon_min:
        # 处理如 (170, -170) 的情况
        lon_mask = (lon >= lon_min) | (lon <= lon_max)
    else:
        lon_mask = (lon >= lon_min) & (lon <= lon_max)
    
    lat_mask = (lat >= lat_range[0]) & (lat <= lat_range[1])
    
    # 检查是否有数据在范围内
    if not np.any(lat_mask) or not np.any(lon_mask):
        raise ValueError(f"在纬度范围 {lat_range} 和经度范围 {lon_range} 内没有找到数据")
    
    # 提取连续的区域（避免布尔索引产生不连续切片）
    lat_indices = np.where(lat_mask)[0]
    lon_indices = np.where(lon_mask)[0]
    
    # 确保索引是连续的
    if len(lat_indices) > 0 and len(lon_indices) > 0:
        lat_start, lat_end = lat_indices[0], lat_indices[-1] + 1
        lon_start, lon_end = lon_indices[0], lon_indices[-1] + 1
        
        var_subset = var[:, :, lat_start:lat_end, lon_start:lon_end]
        lat_subset = lat[lat_start:lat_end]
        lon_subset = lon[lon_start:lon_end]
    else:
        var_subset = np.array([])
        lat_subset = np.array([])
        lon_subset = np.array([])
    
    if return_indices:
        return var_subset, lat_subset, lon_subset, (lat_start, lat_end), (lon_start, lon_end)
    else:
        return var_subset, lat_subset, lon_subset

def get_GC_var_day(PATH,year,mon,day,lat_range = (0, 60), lon_range= (70, 150)):
    d = datetime.strptime("%s%s%s"%(year,mon,day), "%Y%m%d").date()
    b = str(d)
    c = b.split('-')

    var_mapping = {
        "AerosolMass": ['TotalBiogenicOA','TotalOA','TotalOC','BetaNO','PM10','PM25','AerMassTSOA', 'AerMassSOAIE', 'AerMassSOAGX', 'AerMassSO4', 'AerMassSAL', 'AerMassPOA', 'AerMassOPOA', 'AerMassNIT', 'AerMassNH4', 'AerMassLVOCOA', 'AerMassINDIOL', 'AerMassHMS', 'AerMassBC', 'AerMassASOA'],
        "Aerosols": ['AerSurfAreaPolarStratCloud', 'AerSurfAreaStratLiquid', 'AerSurfAreaHyg_SO4', 'AerSurfAreaHyg_SALC', 'AerSurfAreaHyg_SALA', 'AerSurfAreaHyg_OCPI', 'AerSurfAreaHyg_BCPI', 'AerSurfAreaDust', 'AerAqueousVolume', 'AerNumDensityStratParticulate', 'AerNumDensityStratLiquid', 'AerHygroscopicGrowth_SO4', 'AerHygroscopicGrowth_SALC', 'AerHygroscopicGrowth_SALA', 'AerHygroscopicGrowth_OCPI', 'AerHygroscopicGrowth_BCPI','AODPolarStratCloud532nm', 'AODStratLiquidAer532nm', 'AODSOAfromAqIsoprene532nm', 'AODHyg532nm_SO4', 'AODHyg532nm_SALC', 'AODHyg532nm_SALA', 'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODDust532nm_bin7', 'AODDust532nm_bin6', 'AODDust532nm_bin5', 'AODDust532nm_bin4', 'AODDust532nm_bin3', 'AODDust532nm_bin2', 'AODDust532nm_bin1', 'AODDust','Chem_WetAeroRadiSSC', 'Chem_WetAeroRadiSSA', 'Chem_WetAeroRadiOC', 'Chem_WetAeroRadiBC', 'Chem_WetAeroRadiSULF', 'Chem_WetAeroRadiMDUST7', 'Chem_WetAeroRadiMDUST6', 'Chem_WetAeroRadiMDUST5', 'Chem_WetAeroRadiMDUST4', 'Chem_WetAeroRadiMDUST3', 'Chem_WetAeroRadiMDUST2', 'Chem_WetAeroRadiMDUST1', 'Chem_WetAeroAreaSSC', 'Chem_WetAeroAreaSSA', 'Chem_WetAeroAreaOC', 'Chem_WetAeroAreaBC', 'Chem_WetAeroAreaSULF', 'Chem_WetAeroAreaMDUST7', 'Chem_WetAeroAreaMDUST6', 'Chem_WetAeroAreaMDUST5', 'Chem_WetAeroAreaMDUST4', 'Chem_WetAeroAreaMDUST3', 'Chem_WetAeroAreaMDUST2', 'Chem_WetAeroAreaMDUST1', 'Chem_AeroRadiSSC', 'Chem_AeroRadiSSA', 'Chem_AeroRadiOC', 'Chem_AeroRadiBC', 'Chem_AeroRadiSULF', 'Chem_AeroRadiMDUST7', 'Chem_AeroRadiMDUST6', 'Chem_AeroRadiMDUST5', 'Chem_AeroRadiMDUST4', 'Chem_AeroRadiMDUST3', 'Chem_AeroRadiMDUST2', 'Chem_AeroRadiMDUST1', 'Chem_AeroAreaSSC', 'Chem_AeroAreaSSA', 'Chem_AeroAreaOC', 'Chem_AeroAreaBC', 'Chem_AeroAreaSULF', 'Chem_AeroAreaMDUST7', 'Chem_AeroAreaMDUST6', 'Chem_AeroAreaMDUST5', 'Chem_AeroAreaMDUST4', 'Chem_AeroAreaMDUST3', 'Chem_AeroAreaMDUST2', 'Chem_AeroAreaMDUST1'],
        "SpeciesConc": ['SpeciesConc_RCOOH', 'SpeciesConc_O2', 'SpeciesConc_N2', 'SpeciesConc_H2', 'SpeciesConc_O', 'SpeciesConc_HO2', 'SpeciesConc_OH', 'SpeciesConc_O1D', 'SpeciesConc_MO2', 'SpeciesConc_MCO3', 'SpeciesConc_B3O2', 'SpeciesConc_R4O2', 'SpeciesConc_R4N1', 'SpeciesConc_RCO3', 'SpeciesConc_KO2', 'SpeciesConc_ATO2', 'SpeciesConc_MACRNO2', 'SpeciesConc_IHOO4', 'SpeciesConc_IHOO1', 'SpeciesConc_INO2D', 'SpeciesConc_INO2B', 'SpeciesConc_OTHRO2', 'SpeciesConc_PIO2', 'SpeciesConc_A3O2', 'SpeciesConc_CH2OO', 'SpeciesConc_IDHNBOO', 'SpeciesConc_IEPOXAOO', 'SpeciesConc_IEPOXBOO', 'SpeciesConc_LIMO2', 'SpeciesConc_IHPNBOO', 'SpeciesConc_ETO2', 'SpeciesConc_OLND', 'SpeciesConc_OLNN', 'SpeciesConc_PO2', 'SpeciesConc_MACR1OO', 'SpeciesConc_MCROHOO', 'SpeciesConc_MVKOHOO', 'SpeciesConc_PRN1', 'SpeciesConc_CH3CHOO', 'SpeciesConc_ICHOO', 'SpeciesConc_BENZO2', 'SpeciesConc_IHPNDOO', 'SpeciesConc_IHPOO3', 'SpeciesConc_IHPOO2', 'SpeciesConc_IHPOO1', 'SpeciesConc_AROMRO2', 'SpeciesConc_BZCO3', 'SpeciesConc_ETOO', 'SpeciesConc_H', 'SpeciesConc_IDHNDOO1', 'SpeciesConc_IDHNDOO2', 'SpeciesConc_ISOPNOO1', 'SpeciesConc_BENZO', 'SpeciesConc_ROH', 'SpeciesConc_ISOPNOO2', 'SpeciesConc_ICNOO', 'SpeciesConc_IDNOO', 'SpeciesConc_C4HVP2', 'SpeciesConc_C4HVP1', 'SpeciesConc_INA', 'SpeciesConc_HPALD1OO', 'SpeciesConc_HPALD2OO', 'SpeciesConc_ETO', 'SpeciesConc_N', 'SpeciesConc_PH2O2', 'SpeciesConc_LCH4', 'SpeciesConc_PSO4', 'SpeciesConc_LCO', 'SpeciesConc_PCO', 'SpeciesConc_LOx', 'SpeciesConc_POx', 'SpeciesConc_XRO2', 'SpeciesConc_LXRO2N', 'SpeciesConc_LXRO2H', 'SpeciesConc_TRO2', 'SpeciesConc_LTRO2N', 'SpeciesConc_LTRO2H', 'SpeciesConc_NAP', 'SpeciesConc_NRO2', 'SpeciesConc_LNRO2N', 'SpeciesConc_LNRO2H', 'SpeciesConc_LISOPNO3', 'SpeciesConc_LISOPOH', 'SpeciesConc_BRO2', 'SpeciesConc_LBRO2N', 'SpeciesConc_LBRO2H', 'SpeciesConc_CO2', 'SpeciesConc_XYLE', 'SpeciesConc_TOLU', 'SpeciesConc_SOAS', 'SpeciesConc_SOAP', 'SpeciesConc_SOAIE', 'SpeciesConc_SOAGX', 'SpeciesConc_SO4s', 'SpeciesConc_SO4', 'SpeciesConc_SO2', 'SpeciesConc_SALCCL', 'SpeciesConc_SALCAL', 'SpeciesConc_SALC', 'SpeciesConc_SALACL', 'SpeciesConc_SALAAL', 'SpeciesConc_SALA', 'SpeciesConc_RP', 'SpeciesConc_RIPD', 'SpeciesConc_RIPC', 'SpeciesConc_RIPB', 'SpeciesConc_RIPA', 'SpeciesConc_RCHO', 'SpeciesConc_RB3P', 'SpeciesConc_RA3P', 'SpeciesConc_R4P', 'SpeciesConc_R4N2', 'SpeciesConc_PYAC', 'SpeciesConc_PRPN', 'SpeciesConc_PRPE', 'SpeciesConc_PROPNN', 'SpeciesConc_PPN', 'SpeciesConc_PP', 'SpeciesConc_PIP', 'SpeciesConc_PHEN', 'SpeciesConc_pFe', 'SpeciesConc_PAN', 'SpeciesConc_OIO', 'SpeciesConc_OCS', 'SpeciesConc_OCPO', 'SpeciesConc_OCPI', 'SpeciesConc_OClO', 'SpeciesConc_O3', 'SpeciesConc_NPRNO3', 'SpeciesConc_NPHEN', 'SpeciesConc_NO3', 'SpeciesConc_NO2', 'SpeciesConc_NO', 'SpeciesConc_NITs', 'SpeciesConc_NIT', 'SpeciesConc_NH4', 'SpeciesConc_NH3', 'SpeciesConc_N2O5', 'SpeciesConc_N2O', 'SpeciesConc_MVKPC', 'SpeciesConc_MVKN', 'SpeciesConc_MVKHP', 'SpeciesConc_MVKHCB', 'SpeciesConc_MVKHC', 'SpeciesConc_MVKDH', 'SpeciesConc_MVK', 'SpeciesConc_MTPO', 'SpeciesConc_MTPA', 'SpeciesConc_MSA', 'SpeciesConc_MPN', 'SpeciesConc_MPAN', 'SpeciesConc_MP', 'SpeciesConc_MONITU', 'SpeciesConc_MONITS', 'SpeciesConc_MONITA', 'SpeciesConc_MOH', 'SpeciesConc_MGLY', 'SpeciesConc_MENO3', 'SpeciesConc_MEK', 'SpeciesConc_MCT', 'SpeciesConc_MCRHP', 'SpeciesConc_MCRHNB', 'SpeciesConc_MCRHN', 'SpeciesConc_MCRENOL', 'SpeciesConc_MCRDH', 'SpeciesConc_MAP', 'SpeciesConc_MACR1OOH', 'SpeciesConc_MACR', 'SpeciesConc_LVOCOA', 'SpeciesConc_LVOC', 'SpeciesConc_LIMO', 'SpeciesConc_ITHN', 'SpeciesConc_ITCN', 'SpeciesConc_ISOP', 'SpeciesConc_ISALC', 'SpeciesConc_ISALA', 'SpeciesConc_IPRNO3', 'SpeciesConc_IONO2', 'SpeciesConc_IONO', 'SpeciesConc_IONITA', 'SpeciesConc_IO', 'SpeciesConc_INPD', 'SpeciesConc_INPB', 'SpeciesConc_INO', 'SpeciesConc_INDIOL', 'SpeciesConc_IHN4', 'SpeciesConc_IHN3', 'SpeciesConc_IHN2', 'SpeciesConc_IHN1', 'SpeciesConc_IEPOXD', 'SpeciesConc_IEPOXB', 'SpeciesConc_IEPOXA', 'SpeciesConc_IDN', 'SpeciesConc_IDHPE', 'SpeciesConc_IDHDP', 'SpeciesConc_IDCHP', 'SpeciesConc_IDC', 'SpeciesConc_ICPDH', 'SpeciesConc_ICN', 'SpeciesConc_ICl', 'SpeciesConc_ICHE', 'SpeciesConc_IBr', 'SpeciesConc_I2O4', 'SpeciesConc_I2O3', 'SpeciesConc_I2O2', 'SpeciesConc_I2', 'SpeciesConc_I', 'SpeciesConc_HPETHNL', 'SpeciesConc_HPALD4', 'SpeciesConc_HPALD3', 'SpeciesConc_HPALD2', 'SpeciesConc_HPALD1', 'SpeciesConc_HONIT', 'SpeciesConc_HOI', 'SpeciesConc_HOCl', 'SpeciesConc_HOBr', 'SpeciesConc_HNO4', 'SpeciesConc_HNO3', 'SpeciesConc_HNO2', 'SpeciesConc_HMS', 'SpeciesConc_HMML', 'SpeciesConc_HMHP', 'SpeciesConc_HI', 'SpeciesConc_HCOOH', 'SpeciesConc_HCl', 'SpeciesConc_HCFC22', 'SpeciesConc_HCFC142b', 'SpeciesConc_HCFC141b', 'SpeciesConc_HCFC123', 'SpeciesConc_HC5A', 'SpeciesConc_HBr', 'SpeciesConc_HAC', 'SpeciesConc_H2O2', 'SpeciesConc_H2O', 'SpeciesConc_H2402', 'SpeciesConc_H1301', 'SpeciesConc_H1211', 'SpeciesConc_GLYX', 'SpeciesConc_GLYC', 'SpeciesConc_ETP', 'SpeciesConc_ETNO3', 'SpeciesConc_ETHP', 'SpeciesConc_ETHN', 'SpeciesConc_ETHLN', 'SpeciesConc_EOH', 'SpeciesConc_DST4', 'SpeciesConc_DST3', 'SpeciesConc_DST2', 'SpeciesConc_DST1', 'SpeciesConc_DMS', 'SpeciesConc_CSL', 'SpeciesConc_CO', 'SpeciesConc_CLOCK', 'SpeciesConc_ClOO', 'SpeciesConc_ClO', 'SpeciesConc_ClNO3', 'SpeciesConc_ClNO2', 'SpeciesConc_Cl2O2', 'SpeciesConc_Cl2', 'SpeciesConc_Cl', 'SpeciesConc_CHCl3', 'SpeciesConc_CHBr3', 'SpeciesConc_CH4', 'SpeciesConc_CH3I', 'SpeciesConc_CH3Cl', 'SpeciesConc_CH3CCl3', 'SpeciesConc_CH3Br', 'SpeciesConc_CH2O', 'SpeciesConc_CH2ICl', 'SpeciesConc_CH2IBr', 'SpeciesConc_CH2I2', 'SpeciesConc_CH2Cl2', 'SpeciesConc_CH2Br2', 'SpeciesConc_CFC12', 'SpeciesConc_CFC115', 'SpeciesConc_CFC114', 'SpeciesConc_CFC113', 'SpeciesConc_CFC11', 'SpeciesConc_CCl4', 'SpeciesConc_C3H8', 'SpeciesConc_C2H6', 'SpeciesConc_C2H4', 'SpeciesConc_C2H2', 'SpeciesConc_BZPAN', 'SpeciesConc_BZCO3H', 'SpeciesConc_BrSALC', 'SpeciesConc_BrSALA', 'SpeciesConc_BrO', 'SpeciesConc_BrNO3', 'SpeciesConc_BrNO2', 'SpeciesConc_BrCl', 'SpeciesConc_Br2', 'SpeciesConc_Br', 'SpeciesConc_BENZP', 'SpeciesConc_BENZ', 'SpeciesConc_BCPO', 'SpeciesConc_BCPI', 'SpeciesConc_BALD', 'SpeciesConc_ATOOH', 'SpeciesConc_AROMP5', 'SpeciesConc_AROMP4', 'SpeciesConc_AONITA', 'SpeciesConc_ALK4', 'SpeciesConc_ALD2', 'SpeciesConc_AERI', 'SpeciesConc_ACTA', 'SpeciesConc_ACET']
    }

    variables = {}
    lat, lon = None, None

    for kind, var_list in var_mapping.items():
        file_path = PATH + f'GEOSChem.{kind}.{c[0]}{c[1]}{c[2]}_0000z.nc4'
        with nc.Dataset(file_path, 'r') as f:
            if lat is None:
                altitule = get_v_grid()
                lat = f["lat"][:]
                lon = f["lon"][:]

            for var_name in var_list:
                variables[var_name] = f[var_name][:][:, 1:24, :, :]

    processed_vars = {}
    for var_name, data in variables.items():
        processed_vars[var_name], lat_subset, lon_subset = extract_var_by_latlon_robust(
            lat, lon, data, lat_range, lon_range
        )
    
    return (
        lat_subset, 
        lon_subset, 
        altitule,
        # AerosolMass变量
        *[processed_vars[var] for var in var_mapping["AerosolMass"]],
        # Aerosols变量
        *[processed_vars[var] for var in var_mapping["Aerosols"]],
        # SpeciesConc变量
        *[processed_vars[var] for var in var_mapping["SpeciesConc"]]
    )

def save_resample_GC(path, outpath, year, mon, day):
    time = f"{year}-{mon}-{day}"
    date = datetime.strptime(time, "%Y-%m-%d").date()
    b = str(date)
    c = b.split('-')
    
    # 获取GC数据 - 现在返回所有变量
    lat_subset, lon_subset, altitule, *all_vars = get_GC_var_day(path, year, mon, day)
    
    # 创建变量字典
    var_dict = {}
    start_idx = 0
    
    # AerosolMass变量
    aerosolmass_vars = ['TotalBiogenicOA','TotalOA','TotalOC','BetaNO','PM10','PM25','AerMassTSOA', 'AerMassSOAIE', 'AerMassSOAGX', 'AerMassSO4', 'AerMassSAL', 'AerMassPOA', 'AerMassOPOA', 'AerMassNIT', 'AerMassNH4', 'AerMassLVOCOA', 'AerMassINDIOL', 'AerMassHMS', 'AerMassBC', 'AerMassASOA']
    for i, var_name in enumerate(aerosolmass_vars):
        var_dict[var_name] = all_vars[start_idx + i]
    start_idx += len(aerosolmass_vars)
    
    # Aerosols变量
    aerosols_vars = ['AerSurfAreaPolarStratCloud', 'AerSurfAreaStratLiquid', 'AerSurfAreaHyg_SO4', 'AerSurfAreaHyg_SALC', 'AerSurfAreaHyg_SALA', 'AerSurfAreaHyg_OCPI', 'AerSurfAreaHyg_BCPI', 'AerSurfAreaDust', 'AerAqueousVolume', 'AerNumDensityStratParticulate', 'AerNumDensityStratLiquid', 'AerHygroscopicGrowth_SO4', 'AerHygroscopicGrowth_SALC', 'AerHygroscopicGrowth_SALA', 'AerHygroscopicGrowth_OCPI', 'AerHygroscopicGrowth_BCPI','AODPolarStratCloud532nm', 'AODStratLiquidAer532nm', 'AODSOAfromAqIsoprene532nm', 'AODHyg532nm_SO4', 'AODHyg532nm_SALC', 'AODHyg532nm_SALA', 'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODDust532nm_bin7', 'AODDust532nm_bin6', 'AODDust532nm_bin5', 'AODDust532nm_bin4', 'AODDust532nm_bin3', 'AODDust532nm_bin2', 'AODDust532nm_bin1', 'AODDust','Chem_WetAeroRadiSSC', 'Chem_WetAeroRadiSSA', 'Chem_WetAeroRadiOC', 'Chem_WetAeroRadiBC', 'Chem_WetAeroRadiSULF', 'Chem_WetAeroRadiMDUST7', 'Chem_WetAeroRadiMDUST6', 'Chem_WetAeroRadiMDUST5', 'Chem_WetAeroRadiMDUST4', 'Chem_WetAeroRadiMDUST3', 'Chem_WetAeroRadiMDUST2', 'Chem_WetAeroRadiMDUST1', 'Chem_WetAeroAreaSSC', 'Chem_WetAeroAreaSSA', 'Chem_WetAeroAreaOC', 'Chem_WetAeroAreaBC', 'Chem_WetAeroAreaSULF', 'Chem_WetAeroAreaMDUST7', 'Chem_WetAeroAreaMDUST6', 'Chem_WetAeroAreaMDUST5', 'Chem_WetAeroAreaMDUST4', 'Chem_WetAeroAreaMDUST3', 'Chem_WetAeroAreaMDUST2', 'Chem_WetAeroAreaMDUST1', 'Chem_AeroRadiSSC', 'Chem_AeroRadiSSA', 'Chem_AeroRadiOC', 'Chem_AeroRadiBC', 'Chem_AeroRadiSULF', 'Chem_AeroRadiMDUST7', 'Chem_AeroRadiMDUST6', 'Chem_AeroRadiMDUST5', 'Chem_AeroRadiMDUST4', 'Chem_AeroRadiMDUST3', 'Chem_AeroRadiMDUST2', 'Chem_AeroRadiMDUST1', 'Chem_AeroAreaSSC', 'Chem_AeroAreaSSA', 'Chem_AeroAreaOC', 'Chem_AeroAreaBC', 'Chem_AeroAreaSULF', 'Chem_AeroAreaMDUST7', 'Chem_AeroAreaMDUST6', 'Chem_AeroAreaMDUST5', 'Chem_AeroAreaMDUST4', 'Chem_AeroAreaMDUST3', 'Chem_AeroAreaMDUST2', 'Chem_AeroAreaMDUST1']
    for i, var_name in enumerate(aerosols_vars):
        var_dict[var_name] = all_vars[start_idx + i]
    start_idx += len(aerosols_vars)
    
    # SpeciesConc变量
    speciesconc_vars = ['SpeciesConc_RCOOH', 'SpeciesConc_O2', 'SpeciesConc_N2', 'SpeciesConc_H2', 'SpeciesConc_O', 'SpeciesConc_HO2', 'SpeciesConc_OH', 'SpeciesConc_O1D', 'SpeciesConc_MO2', 'SpeciesConc_MCO3', 'SpeciesConc_B3O2', 'SpeciesConc_R4O2', 'SpeciesConc_R4N1', 'SpeciesConc_RCO3', 'SpeciesConc_KO2', 'SpeciesConc_ATO2', 'SpeciesConc_MACRNO2', 'SpeciesConc_IHOO4', 'SpeciesConc_IHOO1', 'SpeciesConc_INO2D', 'SpeciesConc_INO2B', 'SpeciesConc_OTHRO2', 'SpeciesConc_PIO2', 'SpeciesConc_A3O2', 'SpeciesConc_CH2OO', 'SpeciesConc_IDHNBOO', 'SpeciesConc_IEPOXAOO', 'SpeciesConc_IEPOXBOO', 'SpeciesConc_LIMO2', 'SpeciesConc_IHPNBOO', 'SpeciesConc_ETO2', 'SpeciesConc_OLND', 'SpeciesConc_OLNN', 'SpeciesConc_PO2', 'SpeciesConc_MACR1OO', 'SpeciesConc_MCROHOO', 'SpeciesConc_MVKOHOO', 'SpeciesConc_PRN1', 'SpeciesConc_CH3CHOO', 'SpeciesConc_ICHOO', 'SpeciesConc_BENZO2', 'SpeciesConc_IHPNDOO', 'SpeciesConc_IHPOO3', 'SpeciesConc_IHPOO2', 'SpeciesConc_IHPOO1', 'SpeciesConc_AROMRO2', 'SpeciesConc_BZCO3', 'SpeciesConc_ETOO', 'SpeciesConc_H', 'SpeciesConc_IDHNDOO1', 'SpeciesConc_IDHNDOO2', 'SpeciesConc_ISOPNOO1', 'SpeciesConc_BENZO', 'SpeciesConc_ROH', 'SpeciesConc_ISOPNOO2', 'SpeciesConc_ICNOO', 'SpeciesConc_IDNOO', 'SpeciesConc_C4HVP2', 'SpeciesConc_C4HVP1', 'SpeciesConc_INA', 'SpeciesConc_HPALD1OO', 'SpeciesConc_HPALD2OO', 'SpeciesConc_ETO', 'SpeciesConc_N', 'SpeciesConc_PH2O2', 'SpeciesConc_LCH4', 'SpeciesConc_PSO4', 'SpeciesConc_LCO', 'SpeciesConc_PCO', 'SpeciesConc_LOx', 'SpeciesConc_POx', 'SpeciesConc_XRO2', 'SpeciesConc_LXRO2N', 'SpeciesConc_LXRO2H', 'SpeciesConc_TRO2', 'SpeciesConc_LTRO2N', 'SpeciesConc_LTRO2H', 'SpeciesConc_NAP', 'SpeciesConc_NRO2', 'SpeciesConc_LNRO2N', 'SpeciesConc_LNRO2H', 'SpeciesConc_LISOPNO3', 'SpeciesConc_LISOPOH', 'SpeciesConc_BRO2', 'SpeciesConc_LBRO2N', 'SpeciesConc_LBRO2H', 'SpeciesConc_CO2', 'SpeciesConc_XYLE', 'SpeciesConc_TOLU', 'SpeciesConc_SOAS', 'SpeciesConc_SOAP', 'SpeciesConc_SOAIE', 'SpeciesConc_SOAGX', 'SpeciesConc_SO4s', 'SpeciesConc_SO4', 'SpeciesConc_SO2', 'SpeciesConc_SALCCL', 'SpeciesConc_SALCAL', 'SpeciesConc_SALC', 'SpeciesConc_SALACL', 'SpeciesConc_SALAAL', 'SpeciesConc_SALA', 'SpeciesConc_RP', 'SpeciesConc_RIPD', 'SpeciesConc_RIPC', 'SpeciesConc_RIPB', 'SpeciesConc_RIPA', 'SpeciesConc_RCHO', 'SpeciesConc_RB3P', 'SpeciesConc_RA3P', 'SpeciesConc_R4P', 'SpeciesConc_R4N2', 'SpeciesConc_PYAC', 'SpeciesConc_PRPN', 'SpeciesConc_PRPE', 'SpeciesConc_PROPNN', 'SpeciesConc_PPN', 'SpeciesConc_PP', 'SpeciesConc_PIP', 'SpeciesConc_PHEN', 'SpeciesConc_pFe', 'SpeciesConc_PAN', 'SpeciesConc_OIO', 'SpeciesConc_OCS', 'SpeciesConc_OCPO', 'SpeciesConc_OCPI', 'SpeciesConc_OClO', 'SpeciesConc_O3', 'SpeciesConc_NPRNO3', 'SpeciesConc_NPHEN', 'SpeciesConc_NO3', 'SpeciesConc_NO2', 'SpeciesConc_NO', 'SpeciesConc_NITs', 'SpeciesConc_NIT', 'SpeciesConc_NH4', 'SpeciesConc_NH3', 'SpeciesConc_N2O5', 'SpeciesConc_N2O', 'SpeciesConc_MVKPC', 'SpeciesConc_MVKN', 'SpeciesConc_MVKHP', 'SpeciesConc_MVKHCB', 'SpeciesConc_MVKHC', 'SpeciesConc_MVKDH', 'SpeciesConc_MVK', 'SpeciesConc_MTPO', 'SpeciesConc_MTPA', 'SpeciesConc_MSA', 'SpeciesConc_MPN', 'SpeciesConc_MPAN', 'SpeciesConc_MP', 'SpeciesConc_MONITU', 'SpeciesConc_MONITS', 'SpeciesConc_MONITA', 'SpeciesConc_MOH', 'SpeciesConc_MGLY', 'SpeciesConc_MENO3', 'SpeciesConc_MEK', 'SpeciesConc_MCT', 'SpeciesConc_MCRHP', 'SpeciesConc_MCRHNB', 'SpeciesConc_MCRHN', 'SpeciesConc_MCRENOL', 'SpeciesConc_MCRDH', 'SpeciesConc_MAP', 'SpeciesConc_MACR1OOH', 'SpeciesConc_MACR', 'SpeciesConc_LVOCOA', 'SpeciesConc_LVOC', 'SpeciesConc_LIMO', 'SpeciesConc_ITHN', 'SpeciesConc_ITCN', 'SpeciesConc_ISOP', 'SpeciesConc_ISALC', 'SpeciesConc_ISALA', 'SpeciesConc_IPRNO3', 'SpeciesConc_IONO2', 'SpeciesConc_IONO', 'SpeciesConc_IONITA', 'SpeciesConc_IO', 'SpeciesConc_INPD', 'SpeciesConc_INPB', 'SpeciesConc_INO', 'SpeciesConc_INDIOL', 'SpeciesConc_IHN4', 'SpeciesConc_IHN3', 'SpeciesConc_IHN2', 'SpeciesConc_IHN1', 'SpeciesConc_IEPOXD', 'SpeciesConc_IEPOXB', 'SpeciesConc_IEPOXA', 'SpeciesConc_IDN', 'SpeciesConc_IDHPE', 'SpeciesConc_IDHDP', 'SpeciesConc_IDCHP', 'SpeciesConc_IDC', 'SpeciesConc_ICPDH', 'SpeciesConc_ICN', 'SpeciesConc_ICl', 'SpeciesConc_ICHE', 'SpeciesConc_IBr', 'SpeciesConc_I2O4', 'SpeciesConc_I2O3', 'SpeciesConc_I2O2', 'SpeciesConc_I2', 'SpeciesConc_I', 'SpeciesConc_HPETHNL', 'SpeciesConc_HPALD4', 'SpeciesConc_HPALD3', 'SpeciesConc_HPALD2', 'SpeciesConc_HPALD1', 'SpeciesConc_HONIT', 'SpeciesConc_HOI', 'SpeciesConc_HOCl', 'SpeciesConc_HOBr', 'SpeciesConc_HNO4', 'SpeciesConc_HNO3', 'SpeciesConc_HNO2', 'SpeciesConc_HMS', 'SpeciesConc_HMML', 'SpeciesConc_HMHP', 'SpeciesConc_HI', 'SpeciesConc_HCOOH', 'SpeciesConc_HCl', 'SpeciesConc_HCFC22', 'SpeciesConc_HCFC142b', 'SpeciesConc_HCFC141b', 'SpeciesConc_HCFC123', 'SpeciesConc_HC5A', 'SpeciesConc_HBr', 'SpeciesConc_HAC', 'SpeciesConc_H2O2', 'SpeciesConc_H2O', 'SpeciesConc_H2402', 'SpeciesConc_H1301', 'SpeciesConc_H1211', 'SpeciesConc_GLYX', 'SpeciesConc_GLYC', 'SpeciesConc_ETP', 'SpeciesConc_ETNO3', 'SpeciesConc_ETHP', 'SpeciesConc_ETHN', 'SpeciesConc_ETHLN', 'SpeciesConc_EOH', 'SpeciesConc_DST4', 'SpeciesConc_DST3', 'SpeciesConc_DST2', 'SpeciesConc_DST1', 'SpeciesConc_DMS', 'SpeciesConc_CSL', 'SpeciesConc_CO', 'SpeciesConc_CLOCK', 'SpeciesConc_ClOO', 'SpeciesConc_ClO', 'SpeciesConc_ClNO3', 'SpeciesConc_ClNO2', 'SpeciesConc_Cl2O2', 'SpeciesConc_Cl2', 'SpeciesConc_Cl', 'SpeciesConc_CHCl3', 'SpeciesConc_CHBr3', 'SpeciesConc_CH4', 'SpeciesConc_CH3I', 'SpeciesConc_CH3Cl', 'SpeciesConc_CH3CCl3', 'SpeciesConc_CH3Br', 'SpeciesConc_CH2O', 'SpeciesConc_CH2ICl', 'SpeciesConc_CH2IBr', 'SpeciesConc_CH2I2', 'SpeciesConc_CH2Cl2', 'SpeciesConc_CH2Br2', 'SpeciesConc_CFC12', 'SpeciesConc_CFC115', 'SpeciesConc_CFC114', 'SpeciesConc_CFC113', 'SpeciesConc_CFC11', 'SpeciesConc_CCl4', 'SpeciesConc_C3H8', 'SpeciesConc_C2H6', 'SpeciesConc_C2H4', 'SpeciesConc_C2H2', 'SpeciesConc_BZPAN', 'SpeciesConc_BZCO3H', 'SpeciesConc_BrSALC', 'SpeciesConc_BrSALA', 'SpeciesConc_BrO', 'SpeciesConc_BrNO3', 'SpeciesConc_BrNO2', 'SpeciesConc_BrCl', 'SpeciesConc_Br2', 'SpeciesConc_Br', 'SpeciesConc_BENZP', 'SpeciesConc_BENZ', 'SpeciesConc_BCPO', 'SpeciesConc_BCPI', 'SpeciesConc_BALD', 'SpeciesConc_ATOOH', 'SpeciesConc_AROMP5', 'SpeciesConc_AROMP4', 'SpeciesConc_AONITA', 'SpeciesConc_ALK4', 'SpeciesConc_ALD2', 'SpeciesConc_AERI', 'SpeciesConc_ACTA', 'SpeciesConc_ACET']
    for i, var_name in enumerate(speciesconc_vars):
        var_dict[var_name] = all_vars[start_idx + i]

    # 创建NetCDF文件
    f = nc.Dataset(outpath + f'resample-GC-other-morelayer-{c[0]}{c[1]}{c[2]}' + '.nc', 'w', format='NETCDF4')
    f.title = f'GEOSChem_2°*2.5°_0-6km-resample'
    f.Contact = '2361657963@qq.com'
    f.Conventions = 'COARDS'
    f.History = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 创建维度
    f.createDimension('lon', len(lon_subset))
    f.createDimension('lat', len(lat_subset))
    f.createDimension('altitude', len(altitule[1:24]))
    f.createDimension('time', 24)

    # 创建坐标变量
    lon_var = f.createVariable('lon', 'f4', dimensions='lon')
    lat_var = f.createVariable('lat', 'f4', dimensions='lat')
    al_var = f.createVariable('al', 'f4', dimensions='altitude')
    time_var = f.createVariable('time', 'f4', dimensions='time')

    # 写入坐标数据
    lon_var[:] = lon_subset
    lat_var[:] = lat_subset
    al_var[:] = altitule[1:24]
    time_var[:] = np.arange(24)  # 24小时

    # 设置坐标变量属性
    lon_var.units = '°'
    lat_var.units = '°'
    al_var.units = 'km'
    time_var.units = f'hours since {c[0]}-{c[1]}-{c[2]} 00:00:00'
    al_var.long_name = "Altitude"
    lon_var.long_name = "Longitude"
    lat_var.long_name = "Latitude"
    time_var.long_name = "Time"

    # 保存所有数据变量
    all_data_vars = aerosolmass_vars + aerosols_vars + speciesconc_vars
    for var_name in all_data_vars:
        var_data = var_dict[var_name]
        nc_var = f.createVariable(var_name, 'f4', dimensions=('time', 'altitude', 'lat', 'lon'))
        nc_var[:] = var_data
        # 可以在这里添加变量特定的属性，如单位等
        # nc_var.units = 'appropriate_units'
        # nc_var.long_name = "Appropriate long name"
    
    f.close()



if __name__=="__main__":
    path = '/data3/jjxiong/GEOS-OUTPUT/'
    outpath = '/data2/jjxiong/GC/jjxiong-GC-other'
    
    for year in [2017,2018,2019]:
        for mon in range(1,13):
            if mon in [1, 3, 5, 7, 8, 10, 12]:
                daynum = 31
            elif mon in [4, 6, 9, 11]:
                daynum = 30
            else:
                if (year % 4 == 0 & year % 100 != 0) | (year % 400 == 0):
                    daynum = 29
                else:
                    daynum = 28
            for day in range(1,daynum+1):
                try:
                    
                    save_resample_GC(path, outpath, year, mon, day)
                    print(f"{year}-{mon}-{day}" + ' be saved')
                except:
                    continue
                   
    print('----------!!!resample completed!!!----------')
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ================= 配置区 =================
DATA_DIR = "/data2/jjxiong/TF_GC_inputdata/train_var2"
YEARS = ['exp21', 'exp22', 'exp23']
REAL_YEARS = [2017, 2018, 2019]

# 你的变量名列表 (请务必确保顺序和 x_profile 最后一维一致！)
VAR_NAMES = [
        'CLOUD', 'OPTDEPTH', 'QI', 'QL', 'TAUCLI', 'TAUCLW', 'DTRAIN', 'OMEGA', 
        'RH', 'U', 'V', 'DQRCU', 'DQRLSAN', 'REEVAPCN', 'REEVAPLS', 'CMFMC', 'PFICU',
        'PFILSAN', 'PFLCU', 'PFLLSAN', 'PV', 'QV', 'T',
        'AerMassSO4', 'AerMassBC', 'AerMassPOA', 'AerMassOPOA', 'AerMassNIT', 
        'AerMassNH4', 'AerMassSAL', 'AerMassLVOCOA', 'AerMassSOAIE', 'AerMassSOAGX', 
        'AerMassHMS', 'TotalOA', 'PM25', 'PM10', 
        'AerSurfAreaHyg_SO4', 'AerSurfAreaHyg_OCPI', 'AerSurfAreaHyg_BCPI', 'AerSurfAreaHyg_SALA',
        'AerHygroscopicGrowth_SO4', 'AerHygroscopicGrowth_OCPI', 'AerHygroscopicGrowth_SALA',
        'AODHyg532nm_SO4', 'AODHyg532nm_OCPI', 'AODHyg532nm_BCPI', 'AODHyg532nm_SALA', 'AODDust',
        'Chem_WetAeroRadiSULF', 'Chem_WetAeroRadiOC', 'Chem_WetAeroRadiBC',
        'Chem_WetAeroAreaSULF', 'Chem_WetAeroAreaOC', 'Chem_WetAeroAreaBC',
        'Chem_AeroRadiSULF', 'Chem_AeroRadiOC', 'Chem_AeroRadiBC', 'Chem_AeroRadiMDUST1',
        'Chem_AeroAreaSULF', 'Chem_AeroAreaOC', 'Chem_AeroAreaBC', 'Chem_AeroAreaMDUST1',
        'SpeciesConc_SO2', 'SpeciesConc_H2O2', 'SpeciesConc_O3', 'SpeciesConc_NO', 'SpeciesConc_NO2',
        'SpeciesConc_HNO3', 'SpeciesConc_NH3', 'SpeciesConc_CO', 'SpeciesConc_CH2O', 'SpeciesConc_HO2', 'SpeciesConc_OH',
        'SpeciesConc_ISOP', 'SpeciesConc_MVK', 'SpeciesConc_MACR', 'SpeciesConc_MTPA', 'SpeciesConc_LIMO',
        'SpeciesConc_TOLU', 'SpeciesConc_XYLE', 'SpeciesConc_BENZ', 'SpeciesConc_SOAGX', 'SpeciesConc_SOAS',
        'SpeciesConc_HMS', 'SpeciesConc_HCOOH', 'SpeciesConc_MSA', 'SpeciesConc_DMS', 
        'GEOS-Chem_EC' # <--- 关键特征：索引 -1
    ]
# (如果还有其他变量，请补全到 48 个，或者根据实际 shape 截取)

# 目标区域 (Region of Interest, ROI)
LAT_BOX = [22, 32]
LON_BOX = [105, 115]

# 目标月份 (仅筛选 1 月)
TARGET_MONTH = 1

def get_region_mean_jan(data_path):
    """
    读取数据，筛选 1 月，筛选 ROI 区域，计算所有变量的区域平均值
    返回: array [n_vars]
    """
    print(f"Loading {data_path}...")
    try:
        data = torch.load(data_path)
    except Exception as e:
        print(f"❌ 读取失败: {e}")
        return None

    # 1. 提取基础信息
    # 假设 month 信息在 'month' 键里，如果没有，请确认你的数据结构！
    # 你的 ncdump 显示有 month，但 .pt 文件通常字典里也有 'month'
    if 'month' not in data:
        print("⚠️ 警告: .pt 文件中没找到 'month' 键，无法筛选1月！将使用全年数据。")
        month_mask = np.ones_like(data['lat'], dtype=bool).flatten()
    else:
        months = data['month'].numpy().flatten()
        month_mask = (months == TARGET_MONTH)

    lats = data['lat'].numpy().flatten()
    lons = data['lon'].numpy().flatten()
    
    # 2. 空间筛选 (ROI Mask)
    lat_mask = (lats >= LAT_BOX[0]) & (lats <= LAT_BOX[1])
    lon_mask = (lons >= LON_BOX[0]) & (lons <= LON_BOX[1])
    
    # 3. 联合筛选 (时间 & 空间)
    final_mask = month_mask & lat_mask & lon_mask
    n_samples = np.sum(final_mask)
    print(f"   ROI ({LAT_BOX}N, {LON_BOX}E, Jan) 样本数: {n_samples}")
    
    if n_samples == 0:
        return None

    # 4. 提取变量并计算平均
    # x_profile shape: [Sample, Layer, Var]
    # 我们先选出样本，然后对 Sample 和 Layer 维度都取平均，得到 [Var]
    subset = data['x_profile'][final_mask] # [N_subset, 23, 48]
    
    # 这里我们关心的是“整层平均”的变化，还是“特定层”？
    # 通常先对 Layer 取平均变成 Column Mean，再对 Sample 取平均
    # 注意：如果有 NaN，用 nanmean
    var_means = np.nanmean(subset.numpy(), axis=(0, 1)) 
    
    return var_means

# ================= 主程序 =================

# 1. 收集每年的区域均值
yearly_means = {}
for exp, year in zip(YEARS, REAL_YEARS):
    path = f"{DATA_DIR}/train_data_{exp}.pt"
    means = get_region_mean_jan(path)
    if means is not None:
        yearly_means[year] = means

# 2. 计算差异 (Anomaly)
if 2017 in yearly_means and 2018 in yearly_means and 2019 in yearly_means:
    mean_17 = yearly_means[2017]
    mean_18 = yearly_means[2018]
    mean_19 = yearly_means[2019]
    
    # 基准值 (Baseline): 2017和2018的平均
    baseline = (mean_17 + mean_18) / 2
    
    # 绝对差异
    diff_abs = mean_19 - baseline
    
    # 相对差异 (%)： (2019 - Base) / Base * 100
    # 加个极小值防止除以0
    diff_pct = (diff_abs / (baseline + 1e-9)) * 100
    
    # 3. 排序并展示结果
    print("\n" + "="*60)
    print(f"📊 2019年1月 vs (2017+2018)1月均值 | 区域: {LAT_BOX}N, {LON_BOX}E")
    print("="*60)
    print(f"{'Variable':<25} {'Baseline':<12} {'2019 Jan':<12} {'Diff':<12} {'Change(%)':<10}")
    print("-" * 75)
    
    # 创建 DataFrame 方便排序
    df_res = pd.DataFrame({
        'Variable': VAR_NAMES[:len(diff_abs)], # 防止名字不够用
        'Baseline': baseline,
        'Val_2019': mean_19,
        'Diff': diff_abs,
        'Pct_Change': diff_pct
    })
    
    # 按相对变化幅度 (%) 降序排列 (绝对值)
    # df_sorted = df_res.reindex(df_res.Pct_Change.abs().sort_values(ascending=False).index)
    
    # 或者：只看正向增加最多的 (Is 2019 higher?)
    df_sorted = df_res.sort_values(by='Pct_Change', ascending=False)
    
    # 打印前 15 个增加最明显的变量
    for i in range(min(15, len(df_sorted))):
        row = df_sorted.iloc[i]
        print(f"{row['Variable']:<25} {row['Baseline']:<12.4e} {row['Val_2019']:<12.4e} {row['Diff']:<+12.4e} {row['Pct_Change']:>+8.2f}%")

    print("\n" + "="*60)
    
    # 4. 可视化 Top 10 变化变量
    top10 = df_sorted.head(10)
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(top10['Variable'], top10['Pct_Change'], color='salmon', edgecolor='black')
    plt.axhline(0, color='black', linewidth=0.8)
    plt.ylabel('Percentage Change (%)', fontsize=12, fontweight='bold')
    plt.title(f'Top Variables Increased in Jan 2019 ({LAT_BOX}N, {LON_BOX}E)', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # 标数值
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:+.1f}%',
                 ha='center', va='bottom' if height > 0 else 'top', fontsize=10)
                 
    plt.tight_layout()
    plt.show()

else:
    print("❌ 数据缺失，无法对比。")
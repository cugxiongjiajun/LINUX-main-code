import pandas as pd
import numpy as np

# 创建数据
data = {
    'Variable Name': [],
    'Physical Description': [],
    'Units': []
}

# 第一组：3D Meteorological Fields
section1 = [
    ('T', 'Air Temperature', 'K'),
    ('U, V', 'Eastward and Northward Wind Components', 'm s$^{-1}$'),
    ('OMEGA ($\\omega$)', 'Vertical Pressure Velocity', 'Pa s$^{-1}$'),
    ('QV', 'Specific Humidity', 'kg kg$^{-1}$'),
    ('RH', 'Relative Humidity', '%'),
    ('PV', 'Ertel\'s Potential Vorticity', 'K m$^2$ kg$^{-1}$ s$^{-1}$'),
    ('CLOUD', 'Cloud Fraction', 'unitless'),
    ('OPTDEPTH', 'In-cloud Optical Thickness', 'unitless'),
    ('QI, QL', 'Mass Fraction of Cloud Ice/Liquid Water', 'kg kg$^{-1}$'),
    ('TAUCLI, TAUCLW', 'Optical Thickness for Ice/Liquid Clouds', 'unitless'),
    ('DTRAIN', 'Detrainment Mass Flux', 'kg m$^{-2}$ s$^{-1}$'),
    ('CMFMC', 'Cumulative Mass Flux', 'kg m$^{-2}$ s$^{-1}$'),
    ('PFICU, PFILSAN', '3D Flux of Ice Precip (Conv/Large-scale)', 'kg m$^{-2}$ s$^{-1}$'),
    ('PFLCU, PFLLSAN', '3D Flux of Liquid Precip (Conv/Large-scale)', 'kg m$^{-2}$ s$^{-1}$'),
    ('DQRCU, DQRLSAN', 'Rainwater Source (Conv/Large-scale)', 'kg kg$^{-1}$ s$^{-1}$'),
    ('REEVAPCN, REEVAPLS', 'Evaporation of Precip (Conv/Large-scale)', 'kg kg$^{-1}$ s$^{-1}$')
]

# 第二组：Surface & 2D Meteorological Fields
section2 = [
    ('PS, SLP', 'Surface Pressure / Sea Level Pressure', 'Pa'),
    ('TS, T2M', 'Surface Skin Temp / 2-m Air Temp', 'K'),
    ('T10M', '10-m Air Temperature', 'K'),
    ('U10M, V10M', '10-m Wind Components', 'm s$^{-1}$'),
    ('Q850, QV2M', 'Specific Humidity at 850hPa / 2-m', 'kg kg$^{-1}$'),
    ('PBLH', 'Planetary Boundary Layer Height', 'm'),
    ('ALBEDO', 'Surface Albedo', 'unitless'),
    ('CLDTOT', 'Total Cloud Area Fraction', 'unitless'),
    ('SWGDN', 'Incident Shortwave Flux at Surface', 'W m$^{-2}$'),
    ('LWGNT, LWTUP', 'Net Downward / Upward Longwave Flux', 'W m$^{-2}$'),
    ('EFLUX, HFLUX', 'Latent / Sensible Heat Flux', 'W m$^{-2}$'),
    ('EVAP', 'Surface Evaporation', 'kg m$^{-2}$ s$^{-1}$'),
    ('PRECTOT', 'Total Precipitation', 'kg m$^{-2}$ s$^{-1}$'),
    ('PREC*', 'Precip Components (Conv, Anvil, LS, Snow)', 'kg m$^{-2}$ s$^{-1}$'),
    ('SNODP, SNOMAS', 'Snow Depth / Snow Mass', 'm / kg m$^{-2}$'),
    ('GWETROOT, GWETTOP', 'Soil Wetness (Root/Top)', 'unitless'),
    ('LAI, GRN', 'Leaf Area Index / Greenness Fraction', 'm$^2$ m$^{-2}$'),
    ('FRSNO, FRSEAICE', 'Fraction of Snow / Sea Ice', 'unitless'),
    ('SEAICE00 -- 90', 'Sea Ice Fraction (Binned)', 'unitless'),
    ('TO3', 'Total Column Ozone', 'D.U.'),
    ('USTAR, Z0M', 'Friction Velocity / Roughness Length', 'm s$^{-1}$ / m')
]

# 第三组：Aerosol Mass & Microphysics
section3 = [
    # Mass Concentrations
    ('AerMassSO4', 'Sulfate Aerosol Mass', '$\\mu$g m$^{-3}$'),
    ('AerMassNIT, AerMassNH4', 'Nitrate / Ammonium Mass', '$\\mu$g m$^{-3}$'),
    ('AerMassBC, AerMassPOA', 'Black Carbon / Primary Organic Aerosol', '$\\mu$g m$^{-3}$'),
    ('AerMassSOA*', 'Secondary Organic Aerosol Components', '$\\mu$g m$^{-3}$'),
    ('AerMassSAL, AerMassHMS', 'Sea Salt / HMS Aerosol Mass', '$\\mu$g m$^{-3}$'),
    ('PM25, PM10', 'PM$_{2.5}$ / PM$_{10}$ Mass Concentration', '$\\mu$g m$^{-3}$'),
    ('EC_gc', 'Elemental Carbon (Custom Tracer)', '$\\mu$g m$^{-3}$'),
    # Optical & Physical Props
    ('AODHyg532nm_*', 'Hygroscopic AOD at 532nm (by species)', 'unitless'),
    ('AODDust', 'Dust Optical Depth', 'unitless'),
    ('AerHygroscopicGrowth_*', 'Hygroscopic Growth Factors', 'unitless'),
    ('AerSurfAreaHyg_*', 'Hygroscopic Aerosol Surface Area', 'm$^2$ cm$^{-3}$'),
    ('Chem_WetAeroRadi*', 'Wet Aerosol Radius (Diagnostics)', '$\\mu$m'),
    ('Chem_AeroRadi*', 'Dry Aerosol Radius', '$\\mu$m'),
    ('Chem_WetAeroArea*', 'Wet Aerosol Surface Area', 'm$^2$ m$^{-3}$'),
    ('Chem_AeroArea*', 'Dry Aerosol Surface Area', 'm$^2$ m$^{-3}$')
]

# 第四组：Gas-Phase Chemistry
section4 = [
    ('SpeciesConc_SO2', 'Sulfur Dioxide', 'ppbv'),
    ('SpeciesConc_NOx', 'Nitrogen Oxides (NO, NO$_2$)', 'ppbv'),
    ('SpeciesConc_O3', 'Ozone', 'ppbv'),
    ('SpeciesConc_NH3', 'Ammonia', 'ppbv'),
    ('SpeciesConc_HNO3', 'Nitric Acid', 'ppbv'),
    ('SpeciesConc_CO', 'Carbon Monoxide', 'ppbv'),
    ('SpeciesConc_OH', 'Hydroxyl Radical', 'molecules cm$^{-3}$'),
    ('SpeciesConc_HO2', 'Hydroperoxyl Radical', 'ppbv'),
    ('SpeciesConc_H2O2', 'Hydrogen Peroxide', 'ppbv'),
    ('SpeciesConc_VOCs', 'Biogenic/Anthropogenic VOCs', 'ppbv'),
    ('(ISOP, MVK, MACR...)', 'Isoprene, Aromatics, etc.', ''),
    ('SpeciesConc_S-Compounds', 'DMS, MSA, HMS', 'ppbv')
]

# 构建DataFrame
sections = [
    ('1. 3D Meteorological Fields (Dynamics & Clouds)', section1),
    ('2. Surface & Single-Level Meteorological Fields', section2),
    ('3. Aerosol State (Mass, Optics & Microphysics)', section3),
    ('4. Gas-Phase Precursors & Oxidants', section4)
]

all_rows = []
for section_title, section_data in sections:
    # 添加分组标题
    all_rows.append({
        'Variable Name': f'\\textit{{{section_title}}}',
        'Physical Description': '',
        'Units': ''
    })
    # 添加数据行
    for var_name, desc, units in section_data:
        all_rows.append({
            'Variable Name': var_name,
            'Physical Description': desc,
            'Units': units
        })
    # 添加空行分隔
    all_rows.append({
        'Variable Name': '',
        'Physical Description': '',
        'Units': ''
    })

df = pd.DataFrame(all_rows)

# 导出为不同格式
# 1. 导出为LaTeX
#latex_str = df.to_latex(
#    index=False,
#    escape=False,  # 不转义特殊字符，保留LaTeX公式
#    caption='Detailed list of input variables used in this study from MERRA-2 and GEOS-Chem.',
#    label='tab:si_variables',
#    na_rep='',  # 空值替换
#    column_format='p{4.5cm}p{7cm}l',  # 列格式
#    longtable=True  # 使用longtable
#)

#print("LaTeX代码已生成")
##with open('variables_table.tex', 'w') as f:
#    f.write(latex_str)

# 2. 导出为Markdown（适合GitHub、文档等）
#markdown_str = df.to_markdown(index=False)
#with open('variables_table.md', 'w') as f:
#    f.write(markdown_str)

# 3. 导出为CSV/Excel
df.to_csv('/home/jjxiong/figure/DL/variables_table.csv', index=False)
df.to_excel('/home/jjxiong/figure/DL/variables_table.xlsx', index=False)

print("表格已保存为多种格式: .csv, .xlsx")
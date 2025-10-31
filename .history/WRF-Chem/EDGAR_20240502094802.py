# ------------------------------------

# @ project     :EDGAR_sum
# @ Author      :JJXiong
# @ StateTime   :2024/5/2
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc

# ------------------------------------

#read data
input_path = '/data3/jjxiong/EDGAR/HTAP3/'
#BC
BC_filename = 'edgar_HTAPv3_2012_BC.nc'
International_Shipping = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_1_International_Shipping'][:]
Domestic_Aviation = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_2_1_Domestic_Aviation'][:]
International_Aviation = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_2_2_International_Aviation'][:]
Energy = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_3_Energy'][:]
Industry = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_4_1_Industry'][:]
Road_Transport = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_5_1_Road_Transport'][:]
Brake_and_Tyre_wear = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_5_2_Brake_and_Tyre_wear'][:]
Domestic_shipping = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_5_3_Domestic_shipping'][:]
Other_ground_transport = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_5_4_Other_ground_transport'][:]
Residential = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_6_Residential'][:]
Waste = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_7_Waste'][:]
Agricultural_waste_burning = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_8_1_Agricultural_waste_burning'][:]
Agriculture_livestock = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_8_2_Agriculture_livestock'][:]
Agriculture_crops = nc.Dataset(input_path \
                        + BC_filename).variables['HTAPv3_8_3_Agriculture_crops'][:]

print(Industry.shape)





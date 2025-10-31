# ------------------------------------

# @ project     :EDGAR_sum
# @ Author      :JJXiong
# @ StateTime   :2024/5/2
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np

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

International_Shipping = np.array(International_Shipping[6,:,:])
Domestic_Aviation = np.array(Domestic_Aviation[6,:,:])
International_Aviation = np.array(International_Aviation[6,:,:])
Energy = np.array(Energy[6,:,:])
Industry = np.array(Industry[6,:,:])
Road_Transport = np.array(Road_Transport[6,:,:])
Brake_and_Tyre_wear = np.array(Brake_and_Tyre_wear[6,:,:])
Domestic_shipping = np.array(Domestic_shipping[6,:,:])
Other_ground_transport = np.array(Other_ground_transport[6,:,:])
Residential = np.array(Residential[6,:,:])
Waste = np.array(Waste[6,:,:])
Agricultural_waste_burning = np.array(Agricultural_waste_burning[6,:,:])
Agriculture_livestock = np.array(Agriculture_livestock[6,:,:])
Agriculture_crops = np.array(Agriculture_crops[6,:,:])

BC = International_Shipping + Domestic_Aviation + International_Aviation + Energy \
    + Industry + Road_Transport + Brake_and_Tyre_wear +Domestic_shipping + Other_ground_transport \
    + Residential + Waste + Agricultural_waste_burning + Agriculture_livestock + Agriculture_crops

print(BC[900,1800])


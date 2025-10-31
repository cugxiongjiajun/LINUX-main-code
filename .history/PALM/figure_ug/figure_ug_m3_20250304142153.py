# ------------------------------------

# @ project     :PALM-chem-species
# @ Author      :JJXiong
# @ EndTime     :2023/12/27
# @ Email       :2361657963@qq.com

# ------------------------------------

import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.cm import ScalarMappable

# ------------------------------------

#mpl.rcParams["font.family"] = 'Arial'  #默认字体类型
mpl.rcParams["mathtext.fontset"] = 'cm' #数学文字字体
mpl.rcParams["font.size"] = 12   #字体大小
mpl.rcParams["axes.linewidth"] = 1   #轴线边框粗细（默认的太粗了）

f = nc.Dataset('/data2/jjxiong/PALM/palm/current_version/JOBS/chem_wuhan1_5/OUTPUT/chem_wuhan1_5_3d.000.nc')

x = f.variables["x"][:]
xu = f.variables["xu"][:]
y = f.variables["y"][:]
yv = f.variables["yv"][:]
time = f.variables["time"][:]
zu_3d = f.variables["zu_3d"][:]
#kc_NO2 = f.variables["kc_NO2"][:][6,1,:,:]
#kc_O3 = f.variables["kc_O3"][:][1,1,:,:]
#kc_NO = f.variables["kc_NO"][:][2,1,:,:]
#kc_PM10 = f.variables["kc_PM10"][:][1,1,:,:]

#NO2
#
#for hour in range(0,25):
#    minute = hour*60
#    print(hour)
#    kc_NO2_ppm = f.variables["kc_NO2"][:][hour,1,:,:]
#    T = f.variables["ta"][:][hour,1,:,:]
#    kc_NO2 = (46/22.4)*(273.15/(273.15+T))*kc_NO2_ppm*1000
#    print('NO2',kc_NO2[30,35])
#print("time:",time)
#print("Z:",zu_3d)
#print('kc_NO2 shape',kc_NO2.shape)
#print('NO2 unique:',np.unique(kc_NO2))
#print('NO2 vmax:',np.max(kc_NO2))
#print('NO2 vmin:',np.min(kc_NO2))
#
#    fig, ax = plt.subplots(figsize=(10, 8))
#    norm = plt.Normalize(vmin=np.min(f.variables["kc_NO2"][:]), vmax=np.max(f.variables["kc_NO2"][:]))
#    sm = ScalarMappable(cmap='rainbow', norm=norm)
#    sm.set_array([])
#    cax = ax.imshow(kc_NO2, cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
#    fig.colorbar(sm, ax=ax, orientation='vertical', label='NO2(ug/m3)')
#
#    plt.xlabel('X Coordinate (m)')
#    plt.ylabel('Y Coordinate (m)')
#    plt.title(f'NO2 (Height = 5m) (BJ:2023-01-05-9:{minute}:00)')
#    plt.xlim(0, 10 * (500 - 1))
#    plt.ylim(0, 10 * (500 - 1))
#
#    #plt.show()
#    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan1_3_ug_m3/NO2_5m_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')
#
#
##NO
#
#for hour in range(0,25):
#    minute = hour*60
#    print(hour)
#    kc_NO_ppm = f.variables["kc_NO"][:][hour,1,:,:]
#    T = f.variables["ta"][:][hour,1,:,:]
#    kc_NO = (30/22.4)*(273.15/(273.15+T))*kc_NO_ppm*1000
#    print('NO',np.nanmean(kc_NO))
##print("time:",time)
##print("Z:",zu_3d)
##print('kc_NO shape',kc_NO.shape)
##print('NO unique:',np.unique(kc_NO))
##print('NO vmax:',np.max(kc_NO))
##print('NO vmin:',np.min(kc_NO))
#'''
#    fig, ax = plt.subplots(figsize=(10, 8))
#    norm = plt.Normalize(vmin=np.min(f.variables["kc_NO"][:]), vmax=np.max(f.variables["kc_NO"][:]))
#    sm = ScalarMappable(cmap='rainbow', norm=norm)
#    sm.set_array([])
#    cax = ax.imshow(kc_NO, cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
#    fig.colorbar(sm, ax=ax, orientation='vertical', label='NO(ug/m3)')
#
#    plt.xlabel('X Coordinate (m)')
#    plt.ylabel('Y Coordinate (m)')
#    plt.title(f'NO (Height = 5m) (BJ:2023-01-05-9:{minute}:00)')
#    plt.xlim(0, 10 * (500 - 1))
#    plt.ylim(0, 10 * (500 - 1))
#
#    #plt.show()
#    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan1_3_ug_m3/NO_5m_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')
#
#
##O3
#
#for hour in range(0,25):
#    minute = hour*60
#    print(hour)
#    kc_O3_ppm = f.variables["kc_O3"][:][hour,1,:,:]
#    T = f.variables["ta"][:][hour,1,:,:]
#    kc_O3 = (48/22.4)*(273.15/(273.15+T))*kc_O3_ppm*1000
#    print('O3',np.nanmean(kc_O3))
#    #print("time:",time)
#    #print("Z:",zu_3d)
#    #print('kc_O3 shape',kc_O3.shape)
#    #print('O3 unique:',np.unique(kc_O3))
#    #print('O3 vmax:',np.max(kc_O3))
#    #print('O3 vmin:',np.min(kc_O3))
#
#    fig, ax = plt.subplots(figsize=(10, 8))
#    norm = plt.Normalize(vmin=np.min(f.variables["kc_O3"][:]), vmax=np.max(f.variables["kc_O3"][:]))
#    sm = ScalarMappable(cmap='rainbow', norm=norm)
#    sm.set_array([])
#    cax = ax.imshow(kc_O3, cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
#    fig.colorbar(sm, ax=ax, orientation='vertical', label='O3(ug/m3)')
#
#    plt.xlabel('X Coordinate (m)')
#    plt.ylabel('Y Coordinate (m)')
#    plt.title(f'O3 (Height = 5m) (BJ:2023-01-05-9:{minute}:00)')
#    plt.xlim(0, 10 * (500 - 1))
#    plt.ylim(0, 10 * (500 - 1))
#
#    #plt.show()
#    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan1_3_ug_m3/O3_5m_BJ_2023_01_05-09:{minute}0.png', dpi=1000, bbox_inches='tight')
#
#'''
#hour =1
#minute = hour*15
#kc_O3 = f.variables["kc_O3"][:][hour,1,:,:]
#print("time:",time)
#print("Z:",zu_3d)
#print('kc_O3 shape',kc_O3.shape)
#print('O3 unique:',np.unique(kc_O3))
#print('O3 vmax:',np.max(kc_O3))
#print('O3 vmin:',np.min(kc_O3))
#fig, ax = plt.subplots(figsize=(10, 8))
#norm = plt.Normalize(vmin=np.min(f.variables["kc_O3"][:]), vmax=np.max(f.variables["kc_O3"][:]))
#sm = ScalarMappable(cmap='rainbow', norm=norm)
#sm.set_array([])
#cax = ax.imshow(kc_O3, cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
#fig.colorbar(sm, ax=ax, orientation='vertical', label='O3(ppm)')
#plt.xlabel('X Coordinate (m)')
#plt.ylabel('Y Coordinate (m)')
#plt.title(f'O3 (Height = 5m) (BJ:2023-01-05-9:{minute}:00)')
#plt.xlim(0, 10 * (500 - 1))
#plt.ylim(0, 10 * (500 - 1))
#plt.show()
#'''
##PM10
#'''
#for hour in range(0,25):
#    print(hour)
#    minute = hour*60
#    kc_PM10 = f.variables["kc_PM10"][:][hour,1,:,:]
##print("time:",time)
##print("Z:",zu_3d)
##print('kc_PM10 shape',kc_PM10.shape)
##print('PM10 unique:',np.unique(kc_PM10))
##print('PM10 vmax:',np.max(kc_PM10))
##print('PM10 vmin:',np.min(kc_PM10))
#
#    fig, ax = plt.subplots(figsize=(10, 8))
#    norm = plt.Normalize(vmin=np.min(f.variables["kc_PM10"][:]), vmax=np.max(f.variables["kc_PM10"][:]))
#    sm = ScalarMappable(cmap='rainbow', norm=norm)
#    sm.set_array([])
#    cax = ax.imshow(kc_PM10, cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
#    fig.colorbar(sm, ax=ax, orientation='vertical', label='PM10(kg/m3)')
#
#    plt.xlabel('X Coordinate (m)')
#    plt.ylabel('Y Coordinate (m)')
#    plt.title(f'PM10 (Height = 5m) (BJ:2023-01-05-9:{minute}:00)')
#    plt.xlim(0, 10 * (500 - 1))
#    plt.ylim(0, 10 * (500 - 1))
#
#    #plt.show()
#    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan1_3/PM10_unify/PM10_5m_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')
#'''
#   
# 
#PM2.5
#
#for hour in range(0,25):
#    minute = hour*60
#    print(hour)
#    kc_NO2 = f.variables["kc_PM25"][:][hour,1,:,:]
#    
#    print('PM2.5',np.nanmean(kc_NO2)/1000000000) 


for hour in range(0,25):
    print(hour)
    minute = hour*60
    kc_PM25 = f.variables["kc_PM25"][:][hour,5,:,:] * 1000000000

#print("time:",time)
#print("Z:",zu_3d)
#print('kc_PM10 shape',kc_PM10.shape)
#print('PM10 unique:',np.unique(kc_PM10))
#print('PM10 vmax:',np.max(kc_PM10))
#print('PM10 vmin:',np.min(kc_PM10))

    fig, ax = plt.subplots(figsize=(10, 8))
    norm = plt.Normalize(vmin=np.min(f.variables["kc_PM25"][:]), vmax=np.max(f.variables["kc_PM25"][:]))
    sm = ScalarMappable(cmap='rainbow', norm=norm)
    sm.set_array([])
    cax = ax.imshow(kc_PM25, cmap="rainbow", extent=[0, 5000, 0, 5000], interpolation='nearest', norm=norm)
    fig.colorbar(sm, ax=ax, orientation='vertical', label='PM25(uug/m3)')

    plt.xlabel('X Coordinate (m)')
    plt.ylabel('Y Coordinate (m)')
    plt.title(f'PM25 (Height = 45m) (BJ:2023-01-05-9:{minute}:00)')
    plt.xlim(0, 10 * (500 - 1))
    plt.ylim(0, 10 * (500 - 1))

    #plt.show()
    plt.savefig(f'/home/jjxiong/figure/PALM/chem_wuhan1_5/PM25_unify/PM25_45m_BJ_2023_01_05-09:{minute}.png', dpi=1000, bbox_inches='tight')
    
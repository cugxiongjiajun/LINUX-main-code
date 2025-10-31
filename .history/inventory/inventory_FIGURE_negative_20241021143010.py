# ------------------------------------

# @ project     :MEIC_FIGURE
# @ Author      :JJXiong
# @ StateTime   :2024/7/14
# @ Email       :2361657963@qq.com

# ------------------------------------

import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, BoundaryNorm

# ------------------------------------

def read_MEIC_data(inputpath,year,mon):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    filename = f'MEIC-{c[0]}-{c[1]}.nc'
    data = nc.Dataset(inputpath + filename)
    lon = data['lon'][:]
    lat = data['lat'][:]
    time = data['time'][:]
    bc = data['BC'][:]
    co = data['CO'][:]
    co2 = data['CO2'][:]
    nh3 = data['NH3'][:]
    nox = data['NOx'][:]
    oc = data['OC'][:]
    pm25 = data['PM2.5'][:]
    pm10 = data['PM10'][:]
    voc = data['VOC'][:]
    so2 = data['SO2'][:]

    return lon,lat,bc,co,co2,nh3,nox,oc,pm25,pm10,voc,so2

def read_CEDS_data(inputpath,year,mon):
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    filename = f'CEDS-{year}-{mon}.nc'
    data = nc.Dataset(inputpath + filename)
    lon = data['lon'][:]
    lat = data['lat'][:]
    time = data['time'][:]
    bc = data['BC'][:]
    co = data['CO'][:]
    co2 = data['CO2'][:]
    nh3 = data['NH3'][:]
    no = data['NO'][:]
    oc = data['OC'][:]
    so2 = data['SO2'][:]

    return lon,lat,bc,co,co2,nh3,no,oc,so2

def choose_LL_data(lon, lat, species):
    range_LL = (114, 119, 36, 41)  # Define the longitude and latitude range
    lon_indices = np.where((lon >= range_LL[0]) & (lon < range_LL[1]))[0]
    lat_indices = np.where((lat >= range_LL[2]) & (lat < range_LL[3]))[0]

    # Check if the indices are valid
    if lon_indices.size == 0 or lat_indices.size == 0:
        print("No valid indices found for the given range.")
        return np.array([])  # Return an empty array

    # Print indices for debugging
    print("Longitude indices:", lon_indices)
    print("Latitude indices:", lat_indices)

    # Check if species has a valid shape
    if species.shape[0] == 0 or species.shape[1] == 0:
        print("Species data is empty.")
        return np.array([])  # Return an empty array

    try:
        species_ll = species[lat_indices[:, np.newaxis], lon_indices]  # Get the species data for valid indices
    except IndexError as e:
        print(f"IndexError: {e}")
        return np.array([])  # Return an empty array

    # Check if the resulting array is empty before performing reductions
    if species_ll.size == 0:
        print("Resulting species array is empty after indexing.")
        return np.array([])  # Return an empty array

    # Example reduction operation
    try:
        min_value = np.min(species_ll)  # This will cause an error if species_ll is empty
        print("Minimum value in species data:", min_value)
    except ValueError as e:
        print(f"ValueError: {e}")
        return np.array([])  # Return an empty array if an error occurs

    return species_ll


if __name__=="__main__":
    year = 2012
    year1 = 2017
    mon = 7
    d = datetime.strptime("%s%s"%(year,mon), "%Y%m").date()
    b = str(d)
    c = b.split('-')
    d1 = datetime.strptime("%s%s"%(year1,mon), "%Y%m").date()
    b1 = str(d1)
    c1 = b1.split('-')
    inputpath_MEIC = f'/data/jjxiong/MEIC/{c[0]}{c[1]}/'
    inputpath_MEIC1 = f'/data/jjxiong/MEIC/{c1[0]}{c1[1]}/'
    inputpath_CEDS = '/data2/jjxiong/CEDS_revise/'
    lonM,latM,bcM,coM,co2M,nh3M,noxM,ocM,pm25M,pm10M,vocM,so2M = read_MEIC_data(inputpath_MEIC,year,mon)
    print(lonM.shape,latM,bcM.shape)
    lonM1,latM1,bcM1,coM1,co2M1,nh3M1,noxM1,ocM1,pm25M1,pm10M1,vocM1,so2M1 = read_MEIC_data(inputpath_MEIC1,year1,mon)
    #lonC,latC,bcC,coC,co2C,nh3C,noC,ocC,so2C = read_CEDS_data(inputpath_CEDS,year,mon)
    #print(lonC.shape,latC,bcC.shape)

    bc_MEIC = choose_LL_data(lonM,latM,bcM)
    print(bc_MEIC.shape)
    bc_MEIC1 = choose_LL_data(lonM1,latM1,bcM1)
    #bc_CEDS = choose_LL_data(lonC,latC,bcC)
    #print(bc_CEDS.shape)

    co_MEIC = choose_LL_data(lonM,latM,coM)
    print(co_MEIC.shape)
    co_MEIC1 = choose_LL_data(lonM1,latM1,coM1)
    #co_CEDS = choose_LL_data(lonC,latC,coC)
    #print(co_CEDS.shape)

    co2_MEIC = choose_LL_data(lonM,latM,co2M)
    print(co2_MEIC)
    co2_MEIC1 = choose_LL_data(lonM1,latM1,co2M1)
    #co2_CEDS = choose_LL_data(lonC,latC,co2C)
    #print(co2_CEDS.shape)

    nh3_MEIC = choose_LL_data(lonM,latM,nh3M)
    print(nh3_MEIC.shape)
    nh3_MEIC1 = choose_LL_data(lonM1,latM1,nh3M1)
    #nh3_CEDS = choose_LL_data(lonC,latC,nh3C)
    #print(nh3_CEDS.shape)

    oc_MEIC = choose_LL_data(lonM,latM,ocM)
    print(oc_MEIC.shape)
    oc_MEIC1 = choose_LL_data(lonM1,latM1,ocM1)
    #oc_CEDS = choose_LL_data(lonC,latC,ocC)
    #print(oc_CEDS.shape)

    so2_MEIC = choose_LL_data(lonM,latM,so2M)
    print(so2_MEIC.shape)
    so2_MEIC1 = choose_LL_data(lonM1,latM1,so2M1)
    #so2_CEDS = choose_LL_data(lonC,latC,so2C)
    #print(so2_CEDS.shape)

    nox_MEIC = choose_LL_data(lonM,latM,noxM)
    print(nox_MEIC.shape)
    pm25_MEIC = choose_LL_data(lonM,latM,pm25M)
    print(pm25_MEIC.shape)
    pm10_MEIC = choose_LL_data(lonM,latM,pm10M)
    print(pm10_MEIC.shape)
    voc_MEIC = choose_LL_data(lonM,latM,vocM)
    print(voc_MEIC.shape)

    nox_MEIC1 = choose_LL_data(lonM1,latM1,noxM1)
    pm25_MEIC1 = choose_LL_data(lonM1,latM1,pm25M1)
    pm10_MEIC1 = choose_LL_data(lonM1,latM1,pm10M1)
    voc_MEIC1 = choose_LL_data(lonM1,latM1,vocM1)
    #no_CEDS = choose_LL_data(lonC,latC,noC)
    #print(no_CEDS.shape)


    #单个清单图
    '''fig, ax = plt.subplots(figsize=(10, 8))
    plt.imshow(bc_MEIC,cmap="rainbow",extent=[114, 119, 36, 41], interpolation='nearest')
    sm = ScalarMappable(cmap='rainbow', norm=plt.Normalize(vmin=np.max(bc_MEIC), vmax=np.min(bc_MEIC)))
    sm.set_array([])
    plt.colorbar(sm)
    plt.xlabel('lon(degrees_east)')
    plt.ylabel('lat(degrees_north)')
    plt.title('MEIC_NCP_2020_07_BC_0.5°(unit:ton/month)')
    plt.show()'''

    #清单对比图
    '''vmin = min(np.min(so2_MEIC),np.min(so2_CEDS))
    vmax = max(np.max(so2_MEIC),np.max(so2_CEDS))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    im1 = ax1.imshow(so2_MEIC, cmap="rainbow", extent=[114, 119, 36, 41], interpolation='nearest', vmin=vmin, vmax=vmax)
    ax1.set_xlabel('lon(degrees_east)')
    ax1.set_ylabel('lat(degrees_north)')
    ax1.set_title('MEIC_NCP_2017_07_SO2_0.5° (Unit: ton/month)')
    fig.colorbar(im1, ax=ax1)

    im2 = ax2.imshow(so2_CEDS, cmap="rainbow", extent=[114, 119, 36, 41], interpolation='nearest', vmin=vmin, vmax=vmax)
    ax2.set_xlabel('lon(degrees_east)')
    ax2.set_ylabel('lat(degrees_north)')
    ax2.set_title('CEDS_NCP_2017_07_SO2_0.5° (Unit: ton/month)')
    fig.colorbar(im2, ax=ax2)

    plt.tight_layout()

    plt.show()'''

    #清单差图
    '''bc_CEDS_MEIC = bc_CEDS - bc_MEIC
    #co_CEDS_MEIC = co_CEDS - co_MEIC
    #co2_CEDS_MEIC = co2_CEDS - co2_MEIC
    oc_CEDS_MEIC = oc_CEDS - oc_MEIC
    so2_CEDS_MEIC = so2_CEDS - so2_MEIC
    nh3_CEDS_MEIC = nh3_CEDS - nh3_MEIC
    tol_CEDS_MEIC = bc_CEDS_MEIC + oc_CEDS_MEIC + so2_CEDS_MEIC + nh3_CEDS_MEIC

    tol = np.sum(tol_CEDS_MEIC)
    so2 = np.sum(so2_CEDS_MEIC)
    print(so2)

    vmin = np.min(tol_CEDS_MEIC)
    vmax = np.max(tol_CEDS_MEIC)

    colors_red = [(0, 'lightblue'), (1, 'red')]  # 蓝到红
    colors_blue = [(0, 'blue'), (1, 'lightblue')]  # 蓝到浅蓝

    cmap_red = LinearSegmentedColormap.from_list('custom_red', colors_red)
    cmap_blue = LinearSegmentedColormap.from_list('custom_blue', colors_blue)
    
    norm = Normalize(vmin = vmin, vmax = vmax)
    colors = np.zeros(tol_CEDS_MEIC.shape + (4,))
    colors[tol_CEDS_MEIC > 0, :] = plt.cm.Reds(norm(tol_CEDS_MEIC[tol_CEDS_MEIC > 0]))
    colors[tol_CEDS_MEIC < 0, :] = plt.cm.Blues(norm(tol_CEDS_MEIC[tol_CEDS_MEIC < 0]))
    normalized_data = norm(tol_CEDS_MEIC)

    fig,ax = plt.subplots(figsize=(10,8))
    im = ax.imshow(tol_CEDS_MEIC, cmap='gray', extent=[114, 119, 36, 41], interpolation='nearest')
    ax.imshow(colors, extent=[114, 119, 36, 41], interpolation='nearest')
    #colored_image = ax.imshow(normalized_data, cmap=cmap_red, extent=[114, 119, 36, 41], interpolation='nearest')
    ax.set_xlabel('lon(degrees_east)')
    ax.set_ylabel('lat(degrees_north)')
    ax.set_title('(CEDS-MEIC)_NCP_2017_07_tol_0.5° (Unit: ton/month)')
    #cb = plt.colorbar(im2,ax=ax)
    #ticks = [vmin, 0, vmax]
    #cb.set_ticks(ticks)
    #cb.ax.set_yticklabels(['< 0', '0', '> 0'])
    
    #fig.colorbar(im, ax=ax,label='ton/mon')

    plt.show()'''

    #MEIC清单差图
    bc_2020_2012 = bc_MEIC1 - bc_MEIC
    #co_CEDS_MEIC = co_CEDS - co_MEIC
    #co2_CEDS_MEIC = co2_CEDS - co2_MEIC
    oc_2020_2012 = oc_MEIC1 - oc_MEIC
    so2_2020_2012 = so2_MEIC1 - so2_MEIC
    nh3_2020_2012 = nh3_MEIC1 - nh3_MEIC
    nox_2020_2012 = nox_MEIC1 - nox_MEIC
    pm25_2020_2012 = pm25_MEIC1 - pm25_MEIC
    pm10_2020_2012 = pm10_MEIC1 - pm10_MEIC
    voc_2020_2012 = voc_MEIC1 - voc_MEIC

    tol_2020_2012 = bc_2020_2012 + oc_2020_2012 + so2_2020_2012 + nh3_2020_2012 + nox_2020_2012 + pm25_2020_2012 + pm10_2020_2012 + voc_2020_2012

    tol = np.sum(tol_2020_2012)
    so2 = np.sum(so2_2020_2012)
    bc = np.sum(bc_2020_2012)
    oc = np.sum(oc_2020_2012)
    nh3 = np.sum(nh3_2020_2012)
    nox = np.sum(nox_2020_2012)
    pm25 = np.sum(pm25_2020_2012)
    pm10 = np.sum(pm10_2020_2012)
    voc = np.sum(voc_2020_2012)
    print('tol difference value:',voc,'ton/month')

    vmin = np.min(voc_2020_2012)
    vmax = np.max(voc_2020_2012)

    cmap = plt.get_cmap('RdBu')
    if vmax>0:
        colors = [(0,'blue'),(vmin/(vmin-vmax),'white'),(1,'red')]
    else:
        colors = [(0,'blue'),(1,'white')]
    cmap_custom = LinearSegmentedColormap.from_list('custom_diverging', colors)

    fig,ax = plt.subplots(figsize=(10,8))
    im = ax.imshow(voc_2020_2012, cmap=cmap_custom, extent=[114, 119, 36, 41], interpolation='nearest') 
    
    cbar = fig.colorbar(im, ax=ax, orientation='vertical')
    cbar.set_label('Difference Value (ton/month)', fontsize=14)
    tick_interval = (vmax - vmin) / 5 
    ticks = np.arange(vmin, vmax , tick_interval)  
    ticks = np.append(ticks,vmax)  
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f'{tick:.2f}' for tick in ticks], fontsize=12) 
    
    ax.set_xlabel('lon(degrees_east)', fontsize=14)
    ax.set_ylabel('lat(degrees_north)', fontsize=14)
    ax.set_title('(2017-2012)_07_NCP_voc_0.25° (Unit: ton/month)', fontsize=14)
  
    #print(voc_2020_2012)
    print(np.sum(bc_MEIC))
    print(np.sum(oc_MEIC))
    print(np.sum(nh3_MEIC))
    print(np.sum(nox_MEIC))
    print(np.sum(so2_MEIC))
    print(np.sum(pm25_MEIC))
    print(np.sum(pm10_MEIC))
    print(np.sum(voc_MEIC))
    plt.show()

 

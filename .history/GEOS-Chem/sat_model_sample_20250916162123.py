"""
Created on January 08, 2020

@author: Yi Wang
"""

from netCDF4 import Dataset
import numpy as np
from tqdm import tqdm

from grid_utility import generate_grid_2, get_center_index_2
from interpolate import linear_interp_weight

#
#------------------------------------------------------------------------------
#
def get_bin(n):
    sbin = str(bin(n))[2:]
    res = sbin.zfill(16)
    return res

def sat_model_sample(mod_coord_dict,mod_TAI93,CAD,QC_flag,ECU,AVD,mod_altitude,sat_alititude,mod_var_dict,
        sat_lat, sat_lon, sat_TAI93,sat_obs_dict,cf,surface_altitude,T,model_center,ts
        ):

    out_dict = {}

    # model variable name list
    mod_var_name = list(mod_var_dict.keys())[0]
    print("mod_var_name_list:",mod_var_name)


    # model grid
    if (mod_coord_dict['coord_format'] == 'ses'):
        mod_lat_start = mod_coord_dict['mod_lat_start']
        mod_lat_end   = mod_coord_dict['mod_lat_end']
        mod_lat_step  = mod_coord_dict['mod_lat_step']
        mod_lon_start = mod_coord_dict['mod_lon_start']
        mod_lon_end   = mod_coord_dict['mod_lon_end']
        mod_lon_step  = mod_coord_dict['mod_lon_step']
        mod_lat_e, mod_lon_e, mod_lat, mod_lon = \
                generate_grid_2(mod_lat_step, mod_lat_start, mod_lat_end,
                        mod_lon_step, mod_lon_start, mod_lon_end)
        mod_n_lat = len(mod_lat)
        mod_n_lon = len(mod_lon)
        print('lat_e: ')
        print(mod_lat_e)
        print('lon_e: ')
        print(mod_lon_e)
        print('lat_c: ')
        print(mod_lat)
        print('lon_c: ')
        print(mod_lon)

    else:
        print(' - sat_model_sample: mod_coord_dict[\'coord_format\'] ' + \
                'value is ' + mod_coord_dict['coord_format'] + \
                ', which is incorrect. It can be \'ses\', ...')
        exit()

    # check mod_TAI93
    for i in range(len(mod_TAI93)-1):
        if (mod_TAI93[i] >= mod_TAI93[i+1]):
            print(' - sat_model_sample: mod_TAI93 is not ascending.')
            print('mod_TAI93: ')
            print(mod_TAI93)
            print('mod_TAI93[{}]: {}'.format(i,mod_TAI93[i]))
            print('mod_TAI93[{}]: {}'.format(i+1,mod_TAI93[i+1]))
            exit()

    # check model dimensions

    mod_var_shape = mod_var_dict[mod_var_name].shape

    if (mod_var_shape[0] != mod_TAI93.shape[0]):
            print(' - sat_model_sample: ' + mod_var_name + \
                  ' time is inconsistent ' + \
                  'with that in mod_TAI93.')
            print('mod_TAI93: ')
            print(mod_TAI93)
            print('mod_TAI93.shape[0]: {}'.format(mod_TAI93.shape[0]))
            print(mod_var_name + \
                  '.shape[0]: {}'.format(mod_var_shape[0]))
            exit()

    if ((mod_var_shape[1] != mod_n_lat) or \
                (mod_var_shape[2] != mod_n_lon)):
            print(' - sat_model_sample: ' + mod_var_name + \
                  ' grid is inconsistent ' + \
                  'with the dimension of model variable.')
            print(mod_coord_dict)
            print('mod_n_lat: {}'.format(mod_n_lat))
            print('mod_n_lon: {}'.format(mod_n_lon))
            print('mod_var_shape: ')
            print(mod_var_shape)
            print('lat_e: ')
            print(mod_lat_e)
            print('lon_e: ')
            print(mod_lon_e)
            print('lat_c: ')
            print(mod_lat)
            print('lon_c:')
            print(mod_lon)
            exit()
    # satellite data dimensions
    sat_n_lat = sat_lat.shape[0]
    # mod_TAI93
    mod_TAI93_start = mod_TAI93[0]
    mod_TAI93_end   = mod_TAI93[-1]
    mod_n_time      = len(mod_TAI93)
    mod_sec_step    = (mod_TAI93_end - mod_TAI93_start) / (mod_n_time - 1)
    print(mod_TAI93_start)
    print(mod_TAI93_end)
    print(mod_n_time)
    print(mod_sec_step)
    # arrays that are used to save resmampled model variables
    # in the model grid
    mod_grid_dict = {}
        # shape
    mod_grid_shape = mod_var_dict[mod_var_name].shape[1:]

    # model data
    mod_grid = np.zeros(mod_grid_shape, dtype=float)
    #mod_grid_al = np.zeros(mod_grid_shape, dtype=float)
    #mod_grid_bh=np.zeros(mod_grid_shape, dtype=float)


    mod_grid_dict[mod_var_name] = mod_grid
    #mod_grid_dict["altitude"] = mod_grid_al
    #mod_grid_dict["box_height"] = mod_grid_bh
    # save model data like station data
    # satellite observation name list and arrays that are used
    # to save satellite observations to model grid
    sat_obs_name = list(sat_obs_dict.keys())[0]
    sat_grid_dict = {}
    # number of satellite data in a grid
    global l
    sat_obs = sat_obs_dict[sat_obs_name]
    # shape of array that is used to save satellite observations
    # to model grid
    sat_grid_shape = list(sat_obs.shape)
    l = list(sat_obs.shape)
    sat_grid_shape[0] = mod_n_lat
    sat_grid_shape[1] = mod_n_lon
    sat_grid_shape = tuple([mod_n_lat, mod_n_lon, l[1] - 190])
    # satellite data
    sat_grid = np.zeros(sat_grid_shape, dtype=float)
    sat_grid_dict[sat_obs_name] = sat_grid
    # save satellite data like station data
    count = np.zeros((mod_n_lat, mod_n_lon,l[1]-190), dtype=int)
    count_m = np.zeros((mod_n_lat, mod_n_lon,47), dtype=int)
    # sample model results according satellite observations
    # and regrid satellite observations to model grids.
    lat_ind_1D = []
    lon_ind_1D = []
    #for sat_i in tqdm(range(sat_n_lat)):
    c_d=0
    c_n=0
    for sat_i in range(sat_n_lat):
        k=0
        p=0
        y=0
        if ((sat_TAI93[sat_i] < mod_TAI93_start) or (sat_TAI93[sat_i] > mod_TAI93_end)):

            continue
        if ((sat_lat[sat_i] < mod_lat_start) or \
                (sat_lat[sat_i] > mod_lat_end) or \
                (sat_lon[sat_i] < mod_lon_start) or \
                (sat_lon[sat_i] > mod_lon_end)):
            continue
        for le in range(190,l[1]):

            if k==1:
                continue
            if p == 1:
              continue
            if y == 1:
              continue
            avd=get_bin(AVD[sat_i,le])
            height_to_surface = sat_alititude[le] - surface_altitude[sat_i]
            if height_to_surface <= 0.06:
                continue
            if avd[-3:]=="011":

                if le == l[1] - 1:
                    avd_t = get_bin(AVD[sat_i, le - 1])
                    if sat_alititude[le] > 4 and (
                    (avd_t[-3:] == "010" and T[sat_i, le - 1] and (avd_t[-7:-5] == "11" or avd_t[-7:-5] == "01"))):
                        continue
                    if ((avd_t[-3:] == "010" and (
                            avd_t[-12:-9] == "001" or avd_t[-12:-9] == "101" or avd_t[-12:-9] == "111"))):
                        continue
                avd_t = get_bin(AVD[sat_i, le - 1])
                avd_b = get_bin(AVD[sat_i, le + 1])
                if sat_alititude[le] > 4.0 and ((avd_t[-3:] == "010" and T[sat_i, le - 1] and (
                        avd_t[-7:-5] == "11" or avd_t[-7:-5] == "01")) or (avd_b[-3:] == "010" and T[
                    sat_i, le + 1] and (avd_b[-7:-5] == "11" or avd_b[-7:-5] == "01"))):
                    continue
                if ((avd_t[-3:] == "010" and (
                        avd_t[-12:-9] == "001" or avd_t[-12:-9] == "101" or avd_t[-12:-9] == "111")) or (
                                                  avd_b[-3:] == "010" and (
                                                  avd_b[-12:-9] == "001" or avd_b[-12:-9] == "101" or avd_b[
                                                                                                      -12:-9] == "111"))):
                    continue


                if cf[sat_i, le] > 28:
                    p = 1
                    continue
                if (CAD[sat_i, le] < -100) or (CAD[sat_i, le] > -20):
                    continue
                if QC_flag[sat_i, le] != 0 and QC_flag[sat_i, le] != 1 :
                    y=1
                    continue
                if ECU[sat_i, le] >= 99.9 or ECU[sat_i, le]<0 :
                    k = 1
                    continue
                if sat_obs_dict["ec_obs"][sat_i, le] < -0.5 :
                    continue
                if ts=="N":
                    if sat_obs_dict["ec_obs"][sat_i, le] <0.067:
                        sat_obs_dict["ec_obs"][sat_i, le] = 0.
            elif avd[-3:]=="001":

                if height_to_surface < 0.25:
                    continue
                sat_obs_dict["ec_obs"][sat_i, le] = 0.
                # if ts=="N":
                #
                #     sat_obs_dict["ec_obs"][sat_i, le] = 0.012
                #     c_n+=1
                # else:
                #     sat_obs_dict["ec_obs"][sat_i, le] = 0.067
                #     c_d+=1
            else:
                continue
            # determine the indexes of mod_TAI93, so satelite time
            # is within the corresponding model time
            ind_1 = int( (sat_TAI93[sat_i] - mod_TAI93_start)
                    / mod_sec_step )
            if (ind_1 == mod_n_time):
                ind_1 = ind_1 - 1
            ind_2 = ind_1 + 1
            if ind_2==24:
                continue
            if not ((sat_TAI93[sat_i] >= mod_TAI93[ind_1]) or
                    (sat_TAI93[sat_i] <= mod_TAI93[ind_2])):
                print(' - sat_model_sample: error')
                print('mod_TAI93: ')
                print(mod_TAI93)
                print('sat_TAI93[{}]: {}'.format(sat_i,
                    sat_TAI93[sat_i]))
                print('mod_TAI93[{}]: {}'.format(ind_1, mod_TAI93[ind_1]))
                print('mod_TAI93[{}]: {}'.format(ind_2, mod_TAI93[ind_2]))
                exit()

            # indexed of satellite data in model grid
            mod_i = get_center_index_2(sat_lat[sat_i],
                    mod_lat_start, mod_lat_end, mod_lat_step)
            mod_j = get_center_index_2(sat_lon[sat_i],
                    mod_lon_start, mod_lon_end, mod_lon_step)

            lat_ind_1D.append(mod_i)
            lon_ind_1D.append(mod_j)
            # number of satellite data in a grid
            count[mod_i,mod_j,le-190] += 1

            sat_obs = sat_obs_dict[sat_obs_name]
            sat_grid = sat_grid_dict[sat_obs_name]
            # accumulate satellite data at model grid
            sat_grid[mod_i, mod_j, le - 190] += sat_obs[sat_i, le]
            if (sat_alititude[le]<-0.006):
                continue
            else:
                le_m= np.where(sat_alititude[le] > mod_altitude[:])[0][-1]
                mod_var = mod_var_dict[mod_var_name]
                mod_grid = mod_grid_dict[mod_var_name]

                mod_var_1 = mod_var[ind_1, mod_i, mod_j, le_m]
                mod_var_2 = mod_var[ind_2, mod_i, mod_j, le_m]

                # mod_var_1_al = mod_altitude[ind_1, mod_i, mod_j, le_m_1]
                # mod_var_2_al = mod_altitude[ind_2, mod_i, mod_j, le_m_2]

                # mod_var_1_bh = bh[ind_1, mod_i, mod_j, le_m_1]
                # mod_var_2_bh = bh[ind_2, mod_i, mod_j, le_m_2]


                # linear interpolation weight
                x = sat_TAI93[sat_i]
                x1 = mod_TAI93[ind_1]
                x2 = mod_TAI93[ind_2]
                weight = linear_interp_weight(x, x1, x2)
                # linear interpolation

                mod_var_interp = (mod_var_1 * weight[0]) + (mod_var_2 * weight[1])
                #mod_var_interp_al = (mod_var_1_al * weight[0]) + (mod_var_2_al * weight[1])
                # mod_var_interp_bh = (mod_var_1_bh * weight[0]) + (mod_var_2_bh * weight[1])
                #mod_var_interp_rh=(mod_var_1_rh*weight[0])+(mod_var_2_rh*weight[1])
                #mod_var_interp_t=(mod_var_1_t1*weight[0])+(mod_var_2_t1*weight[1])
                # accumulte resampled model variables at model grid


                #v1
                if avd[-3:] == "001":
                    #mod_grid[mod_i, mod_j, le_m] += 0
                    continue
                else:
                    mod_grid[mod_i, mod_j, le_m] += mod_var_interp
                #v2
                #mod_grid[mod_i, mod_j, le_m] += mod_var_interp
                #mod_grid_al[mod_i, mod_j, le_m_1]+=mod_var_interp_al
                # mod_grid_bh[mod_i, mod_j, le_m_1] += mod_var_interp_bh
                # mod_grid_rh[]+=mod_var_interp_rh
                # mod_grid_t1[]+=mod_var_interp_t

                count_m[mod_i, mod_j, le_m] += 1


    sat_grid = sat_grid_dict[sat_obs_name]
        # average
    sat_grid_flag = (count > 0)
    sat_grid[sat_grid_flag] /= count[sat_grid_flag]
    sat_grid[np.logical_not(sat_grid_flag)] = np.nan


    # average
    mod_grid = mod_grid_dict[mod_var_name]
    mod_grid_flag = (count_m > 0)
    mod_grid[mod_grid_flag] /= count_m[mod_grid_flag]
    mod_grid[np.logical_not(mod_grid_flag)] = np.nan
    #mod_grid_al[mod_grid_flag] /= count_m[mod_grid_flag]
    #mod_grid_al[np.logical_not(mod_grid_flag)] = np.nan
    # mod_grid_bh[mod_grid_flag] /= count_m[mod_grid_flag]
    # mod_grid_bh[np.logical_not(mod_grid_flag)] = np.nan



    # just convert list to array
    # lat and lon index
    lat_ind_1D = np.array(lat_ind_1D)
    lon_ind_1D = np.array(lon_ind_1D)
    ind_1D_dict = {}
    ind_1D_dict['lat_ind_1D'] = lat_ind_1D
    ind_1D_dict['lon_ind_1D'] = lon_ind_1D
    # save data to dictionary
    out_dict['sat_grid_dict']     = sat_grid_dict
    out_dict['mod_grid_dict']     = mod_grid_dict
    out_dict['ind_1D_dict']       = ind_1D_dict
    out_dict['count']             = count
    out_dict['valid_sat']         = lat_ind_1D.size
    out_dict["lat"]=mod_lat
    out_dict["lon"]=mod_lon
    out_dict["model_center"]=model_center
    out_dict["model_edg"]=mod_altitude
    out_dict["sat_level"]=sat_alititude[190:][::-1]
    #out_dict["altitude"]=mod_grid_al
    # out_dict["box_height"]=mod_grid_bh

    print("resample over!!!")
    print(c_d,c_n)
    return out_dict
#
#------------------------------------------------------------------------------
#
def save_sat_model_resample_new(filename, data_dict):
    import netCDF4 as nc
    newfile = nc.Dataset(filename, 'w', format='NETCDF4')
    lon_shape=len(data_dict["lon"])
    lat_shape = len(data_dict["lat"])
    newfile.createDimension('longitude', size=lon_shape)
    newfile.createDimension('latitude', size=lat_shape)
    newfile.createDimension('level_model', size=47)
    newfile.createDimension('edg_model', size=48)
    newfile.createDimension('level_sat', size=209)
    lon = newfile.createVariable('longitude', 'f', dimensions='longitude')
    lat = newfile.createVariable('latitude', 'f', dimensions='latitude')
    lev_sat = newfile.createVariable('level_sat', 'f', dimensions='level_sat')
    lev_model = newfile.createVariable('level_model', 'f', dimensions='level_model')
    EC_sat= newfile.createVariable('EC_sat', 'f', dimensions=('level_sat', 'latitude', 'longitude'))
    EC_model = newfile.createVariable('EC_model', 'f', dimensions=('level_model', 'latitude', 'longitude'))
    model_altitude = newfile.createVariable('model_edg', 'f', dimensions=('edg_model'))
    model_center = newfile.createVariable('model_center', 'f', dimensions=('level_model'))
    box_height=newfile.createVariable('box_height', 'f', dimensions=('level_model', 'latitude', 'longitude'))

    model_center[...]=data_dict["model_center"]
    EC_sat[...]=np.transpose(data_dict['sat_grid_dict']["ec_obs"],(2,0,1))[::-1,:,:]
    EC_model[...]=np.transpose(data_dict["mod_grid_dict"]["AOD1"],(2,0,1))
    model_altitude[...]=data_dict["model_edg"]
    box_height[...]=np.transpose(data_dict["box_height"],[2,0,1])
    lon[...]=data_dict["lon"]
    lat[...]=data_dict['lat']
    
    newfile.close()






# def save_sat_model_sample(filename, data_dict, save_2D=True, save_1D=True,
#         verbose=True):
#     """ Save dict returned from sat_model_sample. Model latitude and
#     longitude information is also added to the dict before call the
#     function.
#
#     Parameters
#     ----------
#     filename : str
#         netCDF file to save data.
#     data_dict : dict
#         Dictionary returned from sat_model_sample.  Model latitude and
#         longitude information is also added to the dictionary
#     save_2D : logical (default True)
#         Save data in grid
#     save_1D : logical (default True)
#         Save data as station data
#
#     Returns
#     -------
#     No returns
#
#     """
#
#     # get data
#     sat_grid_dict     = data_dict['sat_grid_dict']
#
#     mod_grid_dict     = data_dict['mod_grid_dict']
#
#     ind_1D_dict       = data_dict['ind_1D_dict']
#     count             = data_dict['count']
#     swp               = data_dict.get('sat_ScatteringWtPressure', None)
#
#     mod_var_name_list = list(mod_grid_dict.keys())
#     mod_var_name_list.sort()
#     sat_obs_name_list = list(sat_grid_dict.keys())
#     sat_obs_name_list.sort()
#
#     if verbose:
#         print(' - save_sat_model_sample: output ' + filename)
#
#     # open file
#     nc_f = Dataset(filename, 'w')
#
#     # find if model variables have vertical dimension
#     n_mod_lev = 1
#     for mod_var_name in mod_var_name_list:
#         if mod_grid_dict[mod_var_name].ndim == 3:
#             n_mod_lev = mod_grid_dict[mod_var_name].shape[2]
#             break
#
#     # find if satellite observation have vertical dimension
#     n_sat_lev = 1
#     all_sat_lev = []
#     for sat_obs_name in sat_obs_name_list:
#         if sat_grid_dict[sat_obs_name].ndim == 3:
#             all_sat_lev.append(sat_grid_dict[sat_obs_name].shape[2])
#     all_sat_lev = list(set(all_sat_lev))
#     sat_lev_edge_flag = False
#     if len(all_sat_lev) == 0:
#         pass
#     elif len(all_sat_lev) == 1:
#         n_sat_lev = all_sat_lev[0]
#     elif len(all_sat_lev) == 2:
#         all_sat_lev.sort()
#         if ((all_sat_lev[1] - all_sat_lev[0]) == 1):
#             n_sat_lev = all_sat_lev[0]
#             sat_lev_edge_flag = True
#         else:
#             print(' - save_sat_model_sample: satellite layer error.')
#             print('layer # is {}'.format(all_sat_lev[0]))
#             print('layer edge # is {}'.format(all_sat_lev[0]))
#             exit()
#     else:
#         print(' - save_sat_model_sample: satellite layer error.')
#         print('layer # list is: ')
#         print(all_sat_lev)
#         print('The function cannot procces so many layers')
#         exit()
#
#     # fine if satellite observations have vertical dimension
#
#     # grid, _e means edge
#     Latitude    = data_dict['Latitude']
#     Longitude   = data_dict['Longitude']
#     Latitude_e  = data_dict['Latitude_e']
#     Longitude_e = data_dict['Longitude_e']
#
#     # Dimensions of a netCDF file
#     if save_2D:
#         dim_lat = nc_f.createDimension('Latitude',  Latitude.shape[0])
#         dim_lon = nc_f.createDimension('Longitude', Latitude.shape[1])
#         dim_lat_e = nc_f.createDimension('Latitude_e',  Latitude_e.shape[0])
#         dim_lon_e = nc_f.createDimension('Longitude_e', Latitude_e.shape[1])
#
#     if save_1D:
#         for sat_var_name in sat_1D_dict:
#             n_grid = sat_1D_dict[sat_var_name].shape[0]
#             break
#         dim_1D = nc_f.createDimension('grid', n_grid)
#
#     if n_mod_lev > 1:
#         dim_mod_lev = nc_f.createDimension('mod_lev', n_mod_lev)
#
#     if n_sat_lev > 1:
#         dim_sat_lev = nc_f.createDimension('sat_lev', n_sat_lev)
#         if sat_lev_edge_flag:
#             dim_sat_lev_edge = \
#                     nc_f.createDimension('sat_lev_edge', n_sat_lev+1)
#
#     # create variables in a netCDF file
#
#     # ScatteringWtPressure
#     if swp is not None:
#         nc_var_swp = nc_f.createVariable('sat_ScatteringWtPressure',
#                 'f4', ('sat_lev', ))
#
#     if save_2D:
#         # lat and lon
#         Latitude_v = nc_f.createVariable('Latitude', 'f4',
#                 ('Latitude', 'Longitude'))
#         Longitude_v = nc_f.createVariable('Longitude', 'f4',
#                 ('Latitude', 'Longitude'))
#         Latitude_e_v = nc_f.createVariable('Latitude_e', 'f4',
#                 ('Latitude_e', 'Longitude_e'))
#         Longitude_e_v = nc_f.createVariable('Longitude_e', 'f4',
#                 ('Latitude_e', 'Longitude_e'))
#         # count
#         nc_var_count = \
#                 nc_f.createVariable('count', 'int', ('Latitude', 'Longitude'))
#         # model variables
#         nc_var_mod_grid_dict     = {}
#         for mod_var_name in mod_var_name_list:
#             mod_grid     = mod_grid_dict[mod_var_name]
#             if mod_grid.ndim == 2:
#                 nc_var_mod_grid = \
#                         nc_f.createVariable('mod_'+mod_var_name, 'f4',
#                                 ('Latitude', 'Longitude'))
#             elif mod_grid.ndim == 3:
#                 nc_var_mod_grid = \
#                         nc_f.createVariable('mod_'+mod_var_name, 'f4',
#                                 ('Latitude', 'Longitude', 'mod_lev'))
#             else:
#                 print(' - save_sat_model_sample: mod_grid variable ' +
#                         mod_var_name +
#                         'has {} dimensions.'.format(mod_grid.ndim))
#                 exit()
#             nc_var_mod_grid_dict[mod_var_name]     = nc_var_mod_grid
#         # satellite observations
#         nc_var_sat_grid_dict     = {}
#         for sat_obs_name in sat_obs_name_list:
#             sat_grid     = sat_grid_dict[sat_obs_name]
#             if sat_grid.ndim == 2:
#                 nc_var_sat_grid = \
#                         nc_f.createVariable('sat_'+sat_obs_name, 'f4',
#                                 ('Latitude', 'Longitude'))
#             elif sat_grid.ndim == 3:
#                 if (sat_grid.shape[2] == n_sat_lev):
#                     nc_var_sat_grid = \
#                             nc_f.createVariable('sat_'+sat_obs_name, 'f4',
#                                     ('Latitude', 'Longitude', 'sat_lev'))
#                 elif (sat_grid.shape[2] == (n_sat_lev+1)):
#                     nc_var_sat_grid = \
#                             nc_f.createVariable('sat_'+sat_obs_name, 'f4',
#                                     ('Latitude', 'Longitude', 'sat_lev_edge'))
#                 else:
#                     print(' - save_sat_model_sample: satellite ' +
#                             sat_obs_name + 'shape error.')
#                     print(sat_obs_name + 'shape is: ')
#                     print(sat_grid.shape)
#                     exit()
#             else:
#                 print(' - save_sat_model_sample: sat_grid variable ' +
#                         sat_obs_name +
#                         'has {} dimensions.'.format(sat_grid.ndim))
#                 exit()
#             nc_var_sat_grid_dict[sat_obs_name]     = nc_var_sat_grid
#
#     if save_1D:
#         # lat and lon index (0-based)
#         lat_ind_1D_v = nc_f.createVariable('lat_ind_1D', 'int', ('grid',))
#         lon_ind_1D_v = nc_f.createVariable('lon_ind_1D', 'int', ('grid',))
#         # model variables
#         nc_var_mod_1D_dict = {}
#         for mod_var_name in mod_var_name_list:
#             mod_1D = mod_1D_dict[mod_var_name]
#             if mod_1D.ndim == 1:
#                 nc_var_mod_1D = \
#                         nc_f.createVariable('mod_1D_'+mod_var_name, 'f4',
#                                 ('grid',))
#             elif mod_1D.ndim == 2:
#                 nc_var_mod_1D = \
#                         nc_f.createVariable('mod_1D_'+mod_var_name, 'f4',
#                                 ('grid', 'mod_lev'))
#             else:
#                 print(' - save_sat_model_sample: mod_1D variable ' +
#                         mod_var_name +
#                         'has {} dimensions.'.format(mod_1D.ndim))
#                 exit()
#             nc_var_mod_1D_dict[mod_var_name] = nc_var_mod_1D
#         # satellite observations
#         nc_var_sat_1D_dict = {}
#         for sat_obs_name in sat_obs_name_list:
#             sat_1D = sat_1D_dict[sat_obs_name]
#             if sat_1D.ndim == 1:
#                 nc_var_sat_1D = \
#                         nc_f.createVariable('sat_1D_'+sat_obs_name, 'f4',
#                                 ('grid',))
#             elif sat_1D.ndim == 2:
#                 if (sat_1D.shape[1] == n_sat_lev):
#                     nc_var_sat_1D = \
#                             nc_f.createVariable('sat_1D_'+sat_obs_name, 'f4',
#                                     ('grid', 'sat_lev'))
#                 elif (sat_1D.shape[1] == (n_sat_lev+1)):
#                     nc_var_sat_1D = \
#                             nc_f.createVariable('sat_1D_'+sat_obs_name, 'f4',
#                                     ('grid', 'sat_lev_edge'))
#                 else:
#                     print(' - save_sat_model_sample: satellite ' +
#                             sat_obs_name + 'shape error.')
#                     print(sat_obs_name + 'shape is: ')
#                     print(sat_1D.shape)
#                     exit()
#             else:
#                 print(' - save_sat_model_sample: sat_1D variable ' +
#                         sat_obs_name +
#                         'has {} dimensions.'.format(sat_1D.ndim))
#                 exit()
#             nc_var_sat_1D_dict[sat_obs_name] = nc_var_sat_1D
#
#     # write variables
#
#     # ScatteringWtPressure
#     if swp is not None:
#         nc_var_swp[:] = swp
#
#     if save_2D:
#         # lat and lon
#         Latitude_v[:]    = Latitude
#         Longitude_v[:]   = Longitude
#         Latitude_e_v[:]  = Latitude_e
#         Longitude_e_v[:] = Longitude_e
#         # count
#         nc_var_count[:] = count
#         # model variables
#         for mod_var_name in mod_var_name_list:
#             nc_var_mod_grid = nc_var_mod_grid_dict[mod_var_name]
#             mod_grid = mod_grid_dict[mod_var_name]
#             nc_var_mod_grid[:] = mod_grid
#         # satellite observations
#         for sat_obs_name in sat_obs_name_list:
#             nc_var_sat_grid = nc_var_sat_grid_dict[sat_obs_name]
#             sat_grid = sat_grid_dict[sat_obs_name]
#             nc_var_sat_grid[:] = sat_grid
#
#     if save_1D:
#         # lat and lon
#         lat_ind_1D_v[:] = ind_1D_dict['lat_ind_1D']
#         lon_ind_1D_v[:] = ind_1D_dict['lon_ind_1D']
#         # model variables
#         for mod_var_name in mod_var_name_list:
#             nc_var_mod_1D = nc_var_mod_1D_dict[mod_var_name]
#             mod_1D = mod_1D_dict[mod_var_name]
#             nc_var_mod_1D[:] = mod_1D
#         # satellite observations
#         for sat_obs_name in sat_obs_name_list:
#             nc_var_sat_1D = nc_var_sat_1D_dict[sat_obs_name]
#             sat_1D = sat_1D_dict[sat_obs_name]
#             nc_var_sat_1D[:] = sat_1D
#
#     # close file
#     nc_f.close()
#
#------------------------------------------------------------------------------
#
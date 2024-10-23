# @ project  :calipso
# @ Author   :JJXiong
# @ Time     :2023/12/27
# @ Email    :2361657963@qq.com
import matplotlib.pyplot as plt
import numpy as np
from   datetime import datetime
from  area import  area
import netCDF4 as nc
import os


#二、读取CALIPSO的数据
def get_area():
    #lonfilepath=os.path.dirname(os.path.abspath(__file__))
    #lonfilename='CAL_LID_L3_Tropospheric_APro_CloudFree-Standard-V4-20.2010-12D.hdf'
    lon=nc.Dataset('/data/jjxiong/data/calipso/L3_AP_CLOUDFREE_4.2/CAL_LID_L3_Tropospheric_APro_CloudFree-Standard-V4-20.2010-12D.hdf').variables['Longitude_Midpoint'][:][0]
    lat=nc.Dataset('/data/jjxiong/data/calipso/L3_AP_CLOUDFREE_4.2/CAL_LID_L3_Tropospheric_APro_CloudFree-Standard-V4-20.2010-12D.hdf').variables['Latitude_Midpoint'][:][0]
    lon1 = np.array([lon] * len(lat))
    lat1 = np.array([lat] * len(lon)).T
    Area=np.zeros_like(lon1)
    shape=lon1.shape
    for i in range(shape[0]):
        for j in range(shape[1]):
            areaij = {'type': 'Polygon', 'coordinates': [
                    [[lon1[i, j] - 2.5, lat1[i, j] - 1], [lon1[i, j] - 2.5, lat1[i, j] + 1],
                     [lon1[i, j] + 2.5, lat1[i, j] + 1], [lon1[i, j] + 2.5, lat1[i, j] - 1],
                     [lon1[i, j] - 2.5, lat1[i, j] - 1]]]}
            Area[i,j]=area(areaij)
    return Area
def get_mon_profile(year,mon,time,region):
    return
def get_profile(year,time,type=3,mon=None,se=None,range1=[[113, 120], [35, 42]]):
    lon = np.linspace(-177.5, 177.5, 72)
    lon = [lon] * 85
    lon = np.array(lon)
    lat = np.linspace(-84, 84, 85)
    lat = [lat] * 72
    lat = np.array(np.array(lat).T)
    data=None
    mianji=get_area()
    if type==1:
        data=get_mon_data(year,mon,time)
    elif type==2:
        data=get_qu_data(year,se,time)
    elif type==3:
        data = get_year_data(year, time)
    result=[]
    count=[]
    for i in range(8,208):
        data1=data[:,:,i]
        data1[(lon < range1[0][0]) | (lon > range1[0][1] ) | (lat < range1[1][0]) | (lat > range1[1][1])] = np.nan
        count.append(len(data1[~np.isnan(data1)]))
        if len(data1[~np.isnan(data1)])==0:
            result.append(np.nan)
        else:
            areasum = np.nansum(mianji[~np.isnan(data1)])
            a = mianji[~np.isnan(data1)]
            a = a / areasum
            d = data1[~np.isnan(data1)]
            result.append(np.nansum(a * d))




    return result,count
def get_mon_data(year,mon,time):
    #root=os.path.dirname(os.path.abspath(__file__))
    date = datetime.strptime("%s%s" % (year, mon), "%Y%m").date()
    b = str(date)
    c = b.split('-')
    filename=f"/data/jjxiong/data/calipso/L3_AP_CLOUDFREE_4.2/CAL_LID_L3_Tropospheric_APro_CloudFree-Standard-V4-20.{c[0]}-{c[1]}{time}.hdf"
    #Relative_Humidity_Mean,Temperature_Mean,Extinction_Coefficient_532_Mean
    data=nc.Dataset(filename).variables["Extinction_Coefficient_532_Mean"][:]
    data=np.array(data)
    data[data<=0]=np.nan
    # data[data>4]=np.nan
    return data

def get_year_data(year,time):
    data_year=[]
    for i in range(1,12):
        data_year.append(get_mon_data(year, i, time))
    data_year.append(get_mon_data(year - 1, 12, time))
    data_all = np.stack(data_year)
    return np.nanmean(data_all,axis=0)
def get_qu_data(year,se,time):
    if se=="spring":
        mo=[3,4,5]
    elif se=="summer":
        mo=[6,7,8]
    elif se=="autumn":
        mo=[9,10,11]
    else:
        mo=[1,2]
    dataSE=[]
    for i in mo:
        dataSE.append(get_mon_data(year, i, time))
    if se=="winter":
        dataSE.append(get_mon_data(year-1,12,time))
    dataall=np.stack(dataSE)
    return np.nanmean(dataall,axis=0)

#绘图
if __name__=="__main__":
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    #plt.switch_backend('agg')
    #filepath=os.path.dirname(os.path.abspath(__file__))
    filename="/data/jjxiong/data/calipso/L3_AP_CLOUDFREE_4.2/CAL_LID_L3_Tropospheric_APro_CloudFree-Standard-V4-20.2010-12D.hdf"
    al=nc.Dataset(filename).variables["Altitude_Midpoint"][:]
    al=al[0][8:]
    al=al[::2]
    datatype=int(input('请输入要获取的数据类型：\n月数据请输入1;\n季节数据请输入2;\n年数据请输入3;\n'))
    area_mon=int(input('请选择区域:\n华北平原输入1\n长江三角洲输入2\n塔克拉玛干盆地输入3\n'))
    if area_mon==1:
        area_area=[[113, 120], [35, 42]]
        area_name='huabei'
    elif area_mon==2:
        area_area=[[117, 121], [30, 33]]
        area_name='changsanjiao'
    elif area_mon==3:
        area_area=[[76, 92], [36, 41]]
        area_name='TKLMG'
    #月数据
    if datatype==1:
        year_mon=int(input('请输入需要的年份(2007-2019,其中2016数据缺失不可选),输入提示例:2019\n'))
        mon_mon=int(input('请输入需要的月份(例:输入1代表一月)\n'))
        print(mon_mon,type(mon_mon))
        D_mon,cou_D_mon=get_profile(year=year_mon,time='D',type=1,mon=mon_mon,range1=area_area)
        N_mon,cou_N_mon=get_profile(year=year_mon,time='N',type=1,mon=mon_mon,range1=area_area)
        N_mon=np.array(N_mon)
        D_mon=np.array(D_mon)
        N_mon=np.nanmean(N_mon.reshape(-1, 2), axis=1)
        D_mon=np.nanmean(D_mon.reshape(-1, 2), axis=1)
        ND_mon=np.nanmean([N_mon,D_mon],axis=0)
        print(N_mon,'\n',al)
        fig=plt.figure(figsize=(4,6))
        plt.axis([0,1,0,6])
        plt.plot(ND_mon,al)
        plt.xlabel("EC_yearMean")
        plt.ylabel("Altitude[km]")
        plt.title(f'{year_mon}年{mon_mon}月{area_name}EC廓线图')
        plt.show()
    
    #季数据
    if datatype==2:
        year_qu=0
        year_qu=int(input('请输入需要的年份(2007-2019,其中2016数据缺失不可选),输入提示例:2019\n'))
        qu_qu=int(input('请输入需要的季节:\n春输入1\n夏输入2\n秋输入3\n东输入4\n'))
        if qu_qu==1:
            qu_englishname='spring'
            qu_name='春'
        elif qu_qu==2:
            qu_englishname='summer'
            qu_name='夏'
        elif qu_qu==3:
            qu_englishname='autumn'
            qu_name='秋'
        elif qu_qu==4:
            qu_englishname='winter'
            qu_name='冬'
        D_qu,cou_D_mon=get_profile(year=year_qu,time='D',se=qu_englishname,type=2,range1=area_area)
        N_qu,cou_N_mon=get_profile(year=year_qu,time='N',se=qu_englishname,type=2,range1=area_area)
        N_qu=np.array(N_qu)
        D_qu=np.array(D_qu)
        N_qu=np.nanmean(N_qu.reshape(-1, 2), axis=1)
        D_qu=np.nanmean(D_qu.reshape(-1, 2), axis=1)
        ND_qu=np.nanmean([N_qu,D_qu],axis=0)
        fig=plt.figure(figsize=(4,6))
        plt.plot(ND_qu,al)
        plt.axis([0,1,0,6])
        plt.xlabel("EC_yearMean")
        plt.ylabel("Altitude[km]")
        plt.title(f'{year_qu}年{qu_name}季{area_name}EC廓线图')
        plt.show()

    #年数据
    if datatype==3:
        year_year=int(input('请输入需要的年份(2007-2019,其中2016数据缺失不可选),输入提示例:2019\n'))
        D_year,cou_D_year=get_profile(year_year,time='D',type=3,range1=area_area)
        N_year,cou_N_year=get_profile(year_year,time='N',type=3,range1=area_area)
        N_year=np.array(N_year)
        D_year=np.array(D_year)
        N_year=np.nanmean(N_year.reshape(-1, 2), axis=1)
        D_year=np.nanmean(D_year.reshape(-1, 2), axis=1)
        ND_year=np.nanmean([N_year,D_year],axis=0)
        fig=plt.figure(figsize=(4,6))
        plt.plot(ND_year,al)
        plt.axis([0,1,0,6])
        plt.xlabel("EC_yearMean")
        plt.ylabel("Altitude[km]")
        plt.title(f'{year_year}{area_name}EC')
        plt.show()
        #plt.savefig('1')



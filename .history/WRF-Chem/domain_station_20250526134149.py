# -*- coding: utf-8 -*-

from netCDF4 import Dataset
import numpy as np
from wrf import getvar,get_cartopy
import matplotlib.pyplot as plt
plt.rcParams['font.family']='Arial'
plt.rcParams['font.size']=12.5
import matplotlib.transforms as mtransforms
import cartopy.crs as ccrs
from cartopy.io.shapereader import BasicReader
from cartopy.mpl.gridliner import LATITUDE_FORMATTER,LONGITUDE_FORMATTER
import cmaps
from matplotlib.path import Path
from cartopy.mpl.patch import geos_to_path
from mpl_toolkits.axes_grid1.inset_locator import TransformedBbox, BboxPatch, BboxConnector 
import glob
import os
from matplotlib.patches import Rectangle
import pandas as pd

def mark_inset(parent_axes, inset_axes, loc1a=1, loc1b=1, loc2a=2, loc2b=2, **kwargs):
    rect = TransformedBbox(inset_axes.viewLim, parent_axes.transData)

    pp = BboxPatch(rect, fill=False, **kwargs)
    parent_axes.add_patch(pp)

    p1 = BboxConnector(inset_axes.bbox, rect, loc1=loc1a, loc2=loc1b, **kwargs)
    inset_axes.add_patch(p1)
    p1.set_clip_on(False)
    p2 = BboxConnector(inset_axes.bbox, rect, loc1=loc2a, loc2=loc2b, **kwargs)
    inset_axes.add_patch(p2)
    p2.set_clip_on(False)

    return pp, p1, p2

def add_equal_axes(ax, loc, pad, width,projection):


    axes = np.atleast_1d(ax).ravel()
    bbox = mtransforms.Bbox.union([ax.get_position() for ax in axes])

 
    if loc == 'left':
        x0_new = bbox.x0 - pad - width
        x1_new = x0_new + width
        y0_new = bbox.y0
        y1_new = bbox.y1
    elif loc == 'right':
        x0_new = bbox.x1 + pad
        x1_new = x0_new + width
        y0_new = bbox.y0
        y1_new = bbox.y1
    elif loc == 'bottom':
        x0_new = bbox.x0
        x1_new = bbox.x1
        y0_new = bbox.y0 - pad - width
        y1_new = y0_new + width
    elif loc == 'top':
        x0_new = bbox.x0
        x1_new = bbox.x1
        y0_new = bbox.y1 + pad
        y1_new = y0_new + width


    fig = axes[0].get_figure()
    bbox_new = mtransforms.Bbox.from_extents(x0_new, y0_new, x1_new, y1_new)
    ax_new = fig.add_axes(bbox_new,projection=projection)

    return ax_new
# geo_em.d*文件所在的文件夹
paths = r'/data3/jjxiong/WRF-Chem/WPS/WPS-32/'
id_file=paths+'geo_em.d*'
total_path=glob.glob(id_file)

n=1
k=0
lonm=np.zeros((4,len(total_path)-1))
latm=np.zeros((4,len(total_path)-1))

for file in total_path:
    if n==1:
        f=Dataset(file)
        lon=getvar(f,'lon',meta=False)
        lat=getvar(f,'lat',meta=False)
        proj=get_cartopy(wrfin=f)
        hgt=getvar(f,'HGT_M',meta=False)
        hgt[hgt<0]=0
        # lonm[0,k]=lon[0,0]
        # lonm[1,k]=lon[0,-1]
        # lonm[2,k]=lon[-1,0]
        # lonm[3,k]=lon[-1,-1]
        # latm[0,k]=lat[0,0]
        # latm[1,k]=lat[0,-1]
        # latm[2,k]=lat[-1,0]
        # latm[3,k]=lat[-1,-1]
        # k=k+1
        n=n+1
    elif n==len(total_path):
        f1=Dataset(file)
        lon_1=getvar(f1,'lon',meta=False)
        lat_1=getvar(f1,'lat',meta=False)
        hgt_1=getvar(f1,'HGT_M',meta=False)
        hgt_1[hgt_1<0]=0
        lonm[0,k]=lon_1[0,0]
        lonm[1,k]=lon_1[0,-1]
        lonm[2,k]=lon_1[-1,0]
        lonm[3,k]=lon_1[-1,-1]
        latm[0,k]=lat_1[0,0]
        latm[1,k]=lat_1[0,-1]
        latm[2,k]=lat_1[-1,0]
        latm[3,k]=lat_1[-1,-1]
        k=k+1
        n=n+1
    else:
        f2=Dataset(file)
        lon_2=getvar(f2,'lon',meta=False)
        lat_2=getvar(f2,'lat',meta=False)
        lonm[0,k]=lon_2[0,0]
        lonm[1,k]=lon_2[0,-1]
        lonm[2,k]=lon_2[-1,0]
        lonm[3,k]=lon_2[-1,-1]
        latm[0,k]=lat_2[0,0]
        latm[1,k]=lat_2[0,-1]
        latm[2,k]=lat_2[-1,0]
        latm[3,k]=lat_2[-1,-1]
        k=k+1
        n=n+1
        
        

# provinces=BasicReader('./gd.shp')
# 国家shape路径
countries=BasicReader(r'/home/jjxiong/data/china.shp')
cmap=cmaps.MPL_terrain # colormap

geo_list=list(countries.geometries())
poly=geo_list
#poly=geo_list[248]
path=Path.make_compound_path(*geos_to_path(poly))


fig=plt.figure(figsize=(12,10))
plt.tight_layout()

ax=fig.add_axes([0.09,0.15,0.4,0.7],projection=proj)
contour=ax.contourf(lon,lat,hgt,transform=ccrs.PlateCarree(),cmap=cmap,levels=np.arange(0,3000+100,100))
# ax.add_geometries(provinces.geometries(),linewidth=.5,edgecolor='black',crs=ccrs.PlateCarree(),facecolor='none') 
ax.add_geometries(countries.geometries(),linewidth=1.,edgecolor='black',crs=ccrs.PlateCarree(),facecolor='none')

g1=ax.gridlines(draw_labels=True,linewidth=1,color='none',alpha=0.5,linestyle='--',x_inline=False,y_inline=False)#,xlocs=np.arange(105,125+5,5),ylocs=np.arange(32.5,45+2.5,2.5))
g1.top_labels=False
g1.right_labels=False
g1.xformatter=LONGITUDE_FORMATTER
g1.yformatter=LATITUDE_FORMATTER
g1.rotate_labels=False

for i in np.arange(0, k):
    ax.plot([lonm[0,i],lonm[2,i]],[latm[0,i],latm[2,i]],color='k',lw=1.75,transform=ccrs.PlateCarree())
    ax.plot([lonm[2,i],lonm[3,i]],[latm[2,i],latm[3,i]],color='k',lw=1.75,transform=ccrs.PlateCarree())
    ax.plot([lonm[3,i],lonm[1,i]],[latm[3,i],latm[1,i]],color='k',lw=1.75,transform=ccrs.PlateCarree())
    ax.plot([lonm[1,i],lonm[0,i]],[latm[1,i],latm[0,i]],color='k',lw=1.75,transform=ccrs.PlateCarree())

ax.text(0.005,0.945,'d01',fontsize=13.5,fontweight='bold',transform=ax.transAxes)

for col in contour.collections:
    col.set_clip_path(path,ccrs.PlateCarree()._as_mpl_transform(ax))

ax.set_xlim(lon.min(), lon.max())
ax.set_ylim(lat.min(), lat.max())

if k!=0:
    ax1=add_equal_axes(ax,loc='right',pad=0.05,width=0.4,projection=proj)# 设置 domain2 的显示范围
    domain2_lon_min = lon_1.min()
    domain2_lon_max = lon_1.max()
    domain2_lat_min = lat_1.min()
    domain2_lat_max = lat_1.max()
    ax1.set_extent(
        [domain2_lon_min, domain2_lon_max, domain2_lat_min, domain2_lat_max],
        crs=ccrs.PlateCarree()
    )
    # 设置 domain2 的显示范围
    domain2_lon_min = lon_1.min()
    domain2_lon_max = lon_1.max()
    domain2_lat_min = lat_1.min()
    domain2_lat_max = lat_1.max()
    ax1.set_extent(
        [domain2_lon_min, domain2_lon_max, domain2_lat_min, domain2_lat_max],
        crs=ccrs.PlateCarree()
    )
    contour1=ax1.contourf(lon_1,lat_1,hgt_1,transform=ccrs.PlateCarree(),cmap=cmap,levels=np.arange(0,3000+100,100))
    ax1.add_geometries(countries.geometries(),linewidth=1.,edgecolor='black',crs=ccrs.PlateCarree(),facecolor='none')
    g1=ax1.gridlines(draw_labels=True,linewidth=1,color='none',alpha=0.5,linestyle='--',x_inline=False,y_inline=False)
    g1.top_labels=False
    g1.left_labels=False
    g1.xformatter=LONGITUDE_FORMATTER
    g1.yformatter=LATITUDE_FORMATTER
    g1.rotate_labels=False
    ax1.text(0.005,0.945,'d0'+str(k+1),color='black',fontsize=13.5,fontweight='bold',transform=ax1.transAxes)

    # 新增的站点绘制代码
    stations = pd.read_excel('/home/jjxiong/code/WRF-Chem/filtered_stations.xlsx')
    lons = stations['lon'].values
    lats = stations['lat'].values
    ax1.scatter(lons, lats, 
               color='red', 
               s=20,
               transform=ccrs.PlateCarree(),
               zorder=5,
               label='Observation Stations')

    for col in contour1.collections:
        col.set_clip_path(path,ccrs.PlateCarree()._as_mpl_transform(ax1))

    mark_inset(ax, ax1, loc1a=2, loc1b=1, loc2a=3, loc2b=4, fc='none', ec='black',lw=1.75)

    l=0.15
    b=0.2
    w=0.7
    h=0.03
    rect=[l,b,w,h]
    cbar_ax=fig.add_axes(rect)
    cbar=plt.colorbar(contour,cax=cbar_ax,orientation='horizontal')
    cbar.set_label('Terrain Height (m)',fontsize=13.5)

plt.title('Region of simulation',pad=380)
plt.show()
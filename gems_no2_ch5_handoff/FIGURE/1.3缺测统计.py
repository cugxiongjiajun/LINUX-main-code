#!/usr/bin/env python3
"""Inspect GEMS inputs, plot existing seasonal rates, and analyze hourly coverage.

python analyze_gems_no2_missingness.py             # inspect + annual/time/month plots
python analyze_gems_no2_missingness.py --inspect   # metadata only
python analyze_gems_no2_missingness.py --seasonal  # existing seasonal maps
python analyze_gems_no2_missingness.py --hourly    # statistics over existing records
python analyze_gems_no2_missingness.py --audit-time # timestamp diagnostics only
python analyze_gems_no2_missingness.py --replot     # redraw saved maps/CSV only

Required: numpy, pandas, matplotlib, xarray, netCDF4 (or another suitable
xarray NetCDF backend). Cartopy and online map downloads are not required.
Hourly outputs describe availability in an explicitly specified study window.
They do NOT identify cloud causes, or estimate instrument-only retrieval loss.
"""
import argparse
import json
import os
import re
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.colors import LinearSegmentedColormap
from functools import lru_cache

YEAR = 2022
OUTPUT_DIR = Path(os.environ.get('GEMS_NO2_FIGURE_DIR',
    '/home/jjxiong/figure/GEMS_NO2/figure'))
SEASONAL_DIR = Path('/home/yjma/code/Section2/plot/GEMS各季节缺失率')
SEASONAL_RATE_UNIT = 'fraction'  # Original plot assumed 0--1. Verify upstream.
SEASONS = [('spring','MAM'),('summer','JJA'),('autumn','SON'),('winter','DJF')]
BORDER_FILE = Path('/home/yjma/code/data/CN-border-La.dat')
EXTENT = (73.,136.,17.,54.)  # ANALYSIS domain: unchanged by cosmetic edits.
MAP_EXTENT = (73.,137.,17.,54.)  # Equal 7-degree margins around 80/130 ticks.
INSET_EXTENT = (105.,125.,3.,25.)
# The inset never extrapolates statistics beyond the saved analysis domain.

RAW_DIR = Path(os.environ.get('GEMS_NO2_RAW_DIR',
    '/home/yjma/code/Section2/GEMS_Original_CatBoost/merged_0.1_for_catboost_reprocessed'))
RAW_PATTERN = 'merged_0.1_*_all_features_required.nc'
NO2_VAR = 'GEMS_NO2'
LON_VAR, LAT_VAR, TIME_VAR = 'longitude', 'latitude', 'time'

# Default denominator: timestamps actually present in YEAR's input records.
# Missing files/times are reported but NOT imputed into that denominator.
# Optional authoritative schedule: CSV with a 'timestamp' column. Supplying it
# switches to scheduled-window availability, counting absent records as absent.
EXPECTED_TIMES_CSV = None
SOURCE_TIMEZONE = 'UTC'      # Only used for naive datetime strings, not epoch seconds.
DISPLAY_TIMEZONE = 'Asia/Shanghai'
QC_DESCRIPTION = 'Input metadata: AlgorithmQualityFlags<=112, FinalAlgorithmFlags<=1, SZA<70, VZA<70, CloudFraction<0.3. No new flag screening here.'
# Optional NetCDF mask on the SAME grid, with 1 for included and 0 for excluded.
# An explicit mask further restricts the fixed first-file NLT-valid mask.
DOMAIN_MASK_FILE = None
DOMAIN_MASK_VAR = 'domain_mask'
NLT_VAR = 'NLT'
ANALYSIS_SCOPE = 'Post-QC input-record missingness within a fixed NLT-valid domain'
PNG_DPI = 450
MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']


def style():
    custom = Path.home()/'.local/share/fonts/times.ttf'
    if custom.is_file():
        font_manager.fontManager.addfont(str(custom))
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ['Times New Roman','Times','Liberation Serif',
                              'DejaVu Serif'] if n in available), 'DejaVu Sans')
    plt.rcParams.update({'font.family':family, 'font.size':9,
        'axes.labelsize':10, 'axes.linewidth':.75, 'pdf.fonttype':42,
        'ps.fonttype':42, 'mathtext.fontset':'stix', 'savefig.facecolor':'white'})


def seasonal_path(season):
    return SEASONAL_DIR/f'GEMS_{YEAR}_{season}_missing_rate.nc'


def inspect_inputs():
    lines = ['GEMS NO2 input inspection',f'Year: {YEAR}',f'Extent: {EXTENT}',
             f'Seasonal directory: {SEASONAL_DIR}',f'Raw candidate directory: {RAW_DIR}']
    paths = [seasonal_path(season) for season,_ in SEASONS]
    originals = Path('/home/yjma/code/Section2/plot/GEMS未填补按季节平均')
    paths.append(originals/f'GEMS_{YEAR}_spring_average_NO2.nc')
    raw = sorted(RAW_DIR.glob(RAW_PATTERN)) if RAW_DIR.is_dir() else []
    lines += [f'Raw candidate files found: {len(raw)}',
              'First raw filenames: '+', '.join(p.name for p in raw[:5])]
    paths += raw[:1]
    for path in paths:
        lines.append('\nFILE: '+str(path))
        if not path.is_file():
            lines.append('NOT FOUND'); continue
        try:
            with xr.open_dataset(path,decode_times=False,mask_and_scale=False) as ds:
                lines.append('Dimensions: '+str(dict(ds.sizes)))
                lines.append('Global attributes: '+repr(ds.attrs))
                for name,var in ds.variables.items():
                    lines.append(f'{name}: dims={var.dims}, shape={var.shape}, dtype={var.dtype}, attrs={var.attrs}')
                    if name in [TIME_VAR,LON_VAR,LAT_VAR]:
                        vals=np.asarray(var.values).ravel()
                        lines.append('  first values: '+str(vals[:5].tolist()))
        except Exception as exc:
            lines.append('READ ERROR: '+str(exc))
    text='\n'.join(lines)
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    path=OUTPUT_DIR/'GEMS_NO2_input_inspection.txt'
    path.write_text(text,encoding='utf-8')
    print(text); print(f'Inspection report: {path}')


def grid(ds):
    lon=np.asarray(ds[LON_VAR].values);lat=np.asarray(ds[LAT_VAR].values)
    if lon.ndim!=1 or lat.ndim!=1:
        raise ValueError('This script requires 1-D longitude and latitude coordinates.')
    if len(lon)<2 or len(lat)<2 or not np.isfinite(lon).all() or not np.isfinite(lat).all():
        raise ValueError('Invalid coordinate grid')
    for a in [lon,lat]:
        if not (np.all(np.diff(a)>0) or np.all(np.diff(a)<0)):
            raise ValueError('Coordinates must be strictly monotonic')
    return lon,lat,ds[LON_VAR].dims[0],ds[LAT_VAR].dims[0]


def field2d(var,latdim,londim):
    other=[d for d in var.dims if d not in [latdim,londim]]
    if any(var.sizes[d]!=1 for d in other):
        raise ValueError(f'Expected a 2-D field after selecting time: {var.dims}')
    var=var.isel({d:0 for d in other})
    return np.asarray(var.transpose(latdim,londim).values,dtype=float)


@lru_cache(maxsize=4)
def border_segments(path):
    path=Path(path)
    if not path.is_file():
        warnings.warn(f'Border file not found: {path}. Map outlines will be absent.')
        return []
    segments=[]
    for block in path.read_text().split('>'):
        if block.strip():
            vals=np.fromstring(block,sep=' ')
            if len(vals)>=4 and len(vals)%2==0:
                segments.append(vals.reshape(-1,2))
    return segments


def add_borders(ax):
    for line in border_segments(str(BORDER_FILE)):
        ax.plot(line[:,0],line[:,1],color='#444444',lw=.35,zorder=3)


def panel_label(ax,letter):
    ax.text(.018,.98,letter,transform=ax.transAxes,va='top',ha='left',
            fontweight='normal',fontsize=12,zorder=10)


def closed_frame(ax):
    for spine in ax.spines.values():
        spine.set_visible(True);spine.set_linewidth(.8)
    ax.tick_params(direction='out',length=3.5,width=.8,pad=4)


def missing_cmap():
    cmap=plt.get_cmap('Blues').copy()
    cmap.set_bad('#F0F1F2')
    return cmap


def map_panel(ax,lon,lat,data,letter,season=None):
    mesh=ax.pcolormesh(lon,lat,np.ma.masked_invalid(data),cmap=missing_cmap(),
                       vmin=0,vmax=100,shading='auto',rasterized=True)
    ax.set_facecolor('#F0F1F2');add_borders(ax)
    ax.set_xlim(MAP_EXTENT[:2]);ax.set_ylim(MAP_EXTENT[2:]);ax.set_aspect('equal')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}°E'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f'{y:g}°N'))
    ax.set_xticks(np.arange(80,131,10));ax.set_yticks(np.arange(20,51,10))
    panel_label(ax,letter)
    if season:ax.text(.97,.97,season,transform=ax.transAxes,ha='right',va='top')
    closed_frame(ax)
    # Geographic context only where the analysis has no statistics.
    ins=ax.inset_axes([.815,.025,.17,.31])
    ins.set_facecolor('#F0F1F2')
    ins.pcolormesh(lon,lat,np.ma.masked_invalid(data),cmap=missing_cmap(),
                  vmin=0,vmax=100,shading='auto',rasterized=True)
    add_borders(ins)
    ins.set_xlim(INSET_EXTENT[:2]);ins.set_ylim(INSET_EXTENT[2:]);ins.set_aspect('equal')
    ins.set_xticks([]);ins.set_yticks([]);closed_frame(ins)
    return mesh


def plot_products(lon,lat,missing,table,monthly):
    """Render only; never alter the statistical domain, counts or denominator."""
    fig=plt.figure(figsize=(7.5,5.25))
    ax=fig.add_axes([.10,.23,.85,.70])
    mesh=map_panel(ax,lon,lat,100.-missing,'(a)')
    fig.canvas.draw()
    pos=ax.get_position()
    cax=fig.add_axes([pos.x0,pos.y0-.10,pos.width,.025])
    cb=fig.colorbar(mesh,cax=cax,orientation='horizontal',ticks=range(0,101,20))
    cb.set_label('Valid-data fraction (%)',labelpad=4)
    savefig(fig,f'GEMS_NO2_spatial_valid_coverage_{YEAR}')

    dates=pd.date_range(f'{YEAR}-01-01',f'{YEAR}-12-31')
    starts=pd.date_range(f'{YEAR}-01-01',periods=13,freq='MS')
    edges=np.array([(t-dates[0]).days for t in starts])
    centers=(edges[:-1]+edges[1:])/2
    heat=table.pivot_table(index='hour',columns='date',
                          values='valid_coverage_percent',aggfunc='mean')
    hours=np.arange(int(table.hour.min()),int(table.hour.max())+1)
    heat=heat.reindex(index=hours,columns=dates.strftime('%Y-%m-%d'))
    # Monotonic light-to-dark sequence: low coverage is pale blue, not black.
    cmap=LinearSegmentedColormap.from_list('coverage_blue',
        ['#E8F4FA','#C4E2EE','#8AC7DC','#4B9FC5','#2675AD','#164C83'])
    cmap.set_bad('#D5D5D5')
    fig=plt.figure(figsize=(10.2,5.6))
    gs=fig.add_gridspec(2,2,width_ratios=[1,.018],height_ratios=[1.7,1],
                       left=.09,right=.91,bottom=.13,top=.96,hspace=.08,wspace=.035)
    a=fig.add_subplot(gs[0,0]);cax=fig.add_subplot(gs[0,1])
    im=a.pcolormesh(np.arange(len(dates)+1),np.arange(len(hours)+1),
                   np.ma.masked_invalid(heat.to_numpy()),shading='flat',
                   vmin=0,vmax=100,cmap=cmap,rasterized=True)
    a.set_yticks(np.arange(len(hours))+.5,[f'{h:02d}' for h in hours])
    zone='UTC+8' if DISPLAY_TIMEZONE=='Asia/Shanghai' else DISPLAY_TIMEZONE
    a.set_ylabel(f'Hour ({zone})')
    a.set_xticks(centers,MONTHS);a.set_xlim(0,len(dates))
    a.tick_params(axis='x',which='both',bottom=False,labelbottom=False)
    a.set_ylim(0,len(hours));panel_label(a,'(a)');closed_frame(a)
    cb=fig.colorbar(im,cax=cax,ticks=range(0,101,20))
    cb.set_label('Valid coverage (%)',labelpad=8)
    b=fig.add_subplot(gs[1,0],sharex=a)
    y=100.-monthly.reindex(range(1,13)).missing_fraction_percent.to_numpy(dtype=float)
    b.plot(centers,y,color='#296C98',marker='o',ms=4.5,lw=1.7,
           markerfacecolor='white',markeredgewidth=1.2,zorder=4)
    finite=y[np.isfinite(y)]
    if finite.size:
        pad=max(4.,float(np.ptp(finite))*.18)
        lo=max(0.,5*np.floor((finite.min()-pad)/5))
        hi=min(100.,5*np.ceil((finite.max()+pad)/5))
        b.set_ylim(lo,hi if hi>lo else lo+1)
        b.yaxis.set_major_locator(MultipleLocator(10 if hi-lo>30 else 5))
    else:b.set_ylim(0,100)
    b.set_ylabel('Valid coverage (%)');b.set_xlabel(f'Month ({YEAR})')
    b.set_xticks(centers,MONTHS);b.grid(axis='y',color='#E4E8EB',lw=.6,zorder=0)
    panel_label(b,'(b)');closed_frame(b)
    savefig(fig,f'GEMS_NO2_temporal_valid_coverage_{YEAR}')


def replot_saved():
    stem=OUTPUT_DIR/f'GEMS_NO2_spatiotemporal_missingness_{YEAR}'
    required=[Path(str(stem)+suffix) for suffix in ['_maps.nc','_hourly.csv','_monthly.csv','_audit.json']]
    for path in required:
        if not path.is_file():raise FileNotFoundError(f'Replot requires existing output: {path}')
    audit=json.loads(required[3].read_text())
    if audit.get('display_timezone')!=DISPLAY_TIMEZONE:
        raise ValueError('Saved display timezone differs from the plot configuration.')
    with xr.open_dataset(required[0]) as ds:
        lon,lat,xd,yd=grid(ds)
        missing=field2d(ds['missing_fraction_percent'],yd,xd)
    table=pd.read_csv(required[1],dtype={'date':str})
    monthly=pd.read_csv(required[2],index_col='month')
    plot_products(lon,lat,missing,table,monthly)
    print('Replotted saved statistics; raw inputs and denominators were not changed.')


def savefig(fig,stem):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUTPUT_DIR/f'{stem}.pdf',bbox_inches='tight')
    fig.savefig(OUTPUT_DIR/f'{stem}.png',dpi=PNG_DPI,bbox_inches='tight')
    plt.close(fig);print(f'Figures: {OUTPUT_DIR}/{stem}.pdf and .png')


def seasonal_maps():
    records=[];fields=[]
    for season,label in SEASONS:
        path=seasonal_path(season);name=f'GEMS_{season}_missing_rate'
        with xr.open_dataset(path) as ds:
            lon,lat,xd,yd=grid(ds)
            data=field2d(ds[name],yd,xd)
            units=str(ds[name].attrs.get('units','')).lower()
        if SEASONAL_RATE_UNIT=='fraction':
            if '%' in units or 'percent' in units:
                raise ValueError(f'{path}: metadata indicates percent; verify SEASONAL_RATE_UNIT')
            data=data*100
        elif SEASONAL_RATE_UNIT!='percent':
            raise ValueError('SEASONAL_RATE_UNIT must be fraction or percent')
        v=data[np.isfinite(data)]
        if len(v)==0 or np.any((v<0)|(v>100)):
            raise ValueError(f'{path}: no valid rates or rates outside 0--100%. Verify upstream definitions.')
        fields.append((lon,lat,data,label))
        records.append({'season':label,'source_file':str(path),'variable':name,
            'n_finite_cells':len(v),'minimum_percent':float(v.min()),
            'maximum_percent':float(v.max()),'n_undefined_cells':int((~np.isfinite(data)).sum())})
    fig,axes=plt.subplots(2,2,figsize=(7.15,5.5))
    fig.subplots_adjust(left=.08,right=.98,bottom=.18,top=.98,hspace=.15,wspace=.20)
    for i,(ax,(lon,lat,data,label)) in enumerate(zip(axes.flat,fields)):
        mesh=map_panel(ax,lon,lat,100.-data,f'({chr(97+i)})',label)
    cb=fig.colorbar(mesh,ax=axes.ravel().tolist(),orientation='horizontal',
                    fraction=.045,pad=.11,aspect=40)
    cb.set_label('Valid-data fraction (%)')
    fig.text(.5,.025,'Gray: undefined or outside the source data domain.',ha='center',fontsize=8)
    savefig(fig,f'GEMS_NO2_seasonal_valid_coverage_{YEAR}')
    pd.DataFrame(records).to_csv(OUTPUT_DIR/f'GEMS_NO2_seasonal_missingness_{YEAR}_audit.csv',index=False)
    note={'year':YEAR,'input_rate_unit':SEASONAL_RATE_UNIT,
          'source':'Existing seasonal missing-rate files; no rate recalculation',
          'denominator':'Not established from plotting code. Confirm upstream count calculation.',
          'annual_map':'Not derived by averaging seasonal rate maps.',
          'winter_definition':'Not established. Confirm months/year convention upstream.',
          'domain':'Source grid displayed at the configured extent; no China-land mask inferred.'}
    (OUTPUT_DIR/f'GEMS_NO2_seasonal_missingness_{YEAR}_audit.json').write_text(
        json.dumps(note,indent=2),encoding='utf-8')


def timestamps(values):
    idx=pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is None:idx=idx.tz_localize(SOURCE_TIMEZONE)
    return idx.tz_convert('UTC')


def input_times(ds):
    values=np.asarray(ds[TIME_VAR].values)
    if np.issubdtype(values.dtype,np.number):
        # Explicit working interpretation for the supplied int64 values with
        # no time units. Example: 1640998800 -> 2022-01-01 01:00 UTC.
        idx=pd.DatetimeIndex(pd.to_datetime(values,unit='s',origin='unix',utc=True))
    else:
        idx=timestamps(values)
    if idx.hasnans or not np.all(np.abs(idx.tz_convert(DISPLAY_TIMEZONE).year-YEAR)<=1):
        raise ValueError('Time values are incompatible with the configured year. Check the Unix-seconds interpretation.')
    return idx


def nlt_domain(ds,yd,xd):
    if NLT_VAR not in ds:
        raise KeyError(f'Missing {NLT_VAR}; no automatic fallback to an unrestricted domain')
    var=ds[NLT_VAR]
    td=ds[TIME_VAR].dims[0]
    if td in var.dims:var=var.isel({td:0})
    return np.isfinite(field2d(var,yd,xd))


def record_fields(ref):
    """Read just the NO2 and NLT fields for one duplicate record."""
    with xr.open_dataset(ref['file'],decode_times=True) as ds:
        _,_,xd,yd=grid(ds);td=ds[TIME_VAR].dims[0]
        arrays=[]
        for name in [NO2_VAR,NLT_VAR]:
            var=ds[name]
            if td in var.dims:var=var.isel({td:int(ref['time_index'])})
            arrays.append(field2d(var,yd,xd))
        return arrays


def audit_record_times(refs,inventory,missing_file_dates,audit_only=False):
    """Never silently discard conflicting records or rewrite dates from names."""
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    stem=f'GEMS_NO2_spatiotemporal_missingness_{YEAR}'
    records=pd.DataFrame(refs)
    records['timestamp_utc']=records['timestamp_utc'].astype(str)
    records['duplicate_timestamp']=records.duplicated('timestamp_utc',keep=False)
    records['duplicate_action']='unique'
    records.loc[records.duplicate_timestamp,'duplicate_action']='not_checked'
    records['selected_if_time_audit_passes']=False
    groups={}
    for i,ref in enumerate(refs):groups.setdefault(ref['timestamp_utc'],[]).append(i)
    selected=set();n_conflicts=0;n_merged=0
    date_mismatch=~records.filename_matches_utc_or_local_date
    for indices in groups.values():
        first=indices[0]
        if len(indices)==1:
            records.loc[first,'selected_if_time_audit_passes']=True
            selected.add((refs[first]['file'],refs[first]['time_index']))
            continue
        if audit_only:continue
        if date_mismatch.loc[indices].any():
            records.loc[indices,'duplicate_action']='filename_date_mismatch'
            continue
        reference=record_fields(refs[first]);equal=True
        for i in indices[1:]:
            fields=record_fields(refs[i])
            if not all(np.array_equal(a,b,equal_nan=True) for a,b in zip(reference,fields)):
                equal=False
        if equal:
            records.loc[first,'duplicate_action']='keep_identical_copy'
            records.loc[indices[1:],'duplicate_action']='skip_identical_copy'
            records.loc[first,'selected_if_time_audit_passes']=True
            selected.add((refs[first]['file'],refs[first]['time_index']))
            n_merged+=len(indices)-1
        else:
            records.loc[indices,'duplicate_action']='conflicting_NO2_or_NLT'
            n_conflicts+=1
    # These files are written BEFORE any validation exception.
    records.to_csv(OUTPUT_DIR/f'{stem}_time_records.csv',index=False)
    records.loc[records.duplicate_timestamp].to_csv(OUTPUT_DIR/f'{stem}_duplicate_timestamps.csv',index=False)
    pd.DataFrame(inventory).to_csv(OUTPUT_DIR/f'{stem}_file_inventory.csv',index=False)
    pd.DataFrame({'missing_daily_file_date':missing_file_dates.strftime('%Y-%m-%d')}).to_csv(
        OUTPUT_DIR/f'{stem}_missing_daily_files.csv',index=False)
    summary={'n_input_time_records':len(refs),'n_unique_timestamps':len(groups),
        'n_duplicate_timestamp_groups':sum(len(g)>1 for g in groups.values()),
        'n_extra_duplicate_records':len(refs)-len(groups),
        'n_filename_date_mismatch_records':int(date_mismatch.sum()),
        'n_identical_duplicate_records_merged':n_merged,
        'n_conflicting_duplicate_groups':n_conflicts,
        'n_duplicate_groups_not_compared':sum(
            len(g)>1 and (audit_only or bool(date_mismatch.loc[g].any()))
            for g in groups.values()),
        'audit_only':audit_only,
        'policy':'Merge only exact NO2 and NLT copies with plausible filename dates. Never overwrite timestamps using filenames.',
        'filename_date_check':'Filename date must match either UTC date or display-timezone date. A mismatch requires upstream review.'}
    (OUTPUT_DIR/f'{stem}_time_diagnostics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Timestamp diagnostics:',json.dumps(summary,ensure_ascii=False))
    print(f'Timestamp audit files: {OUTPUT_DIR}/{stem}_time_records.csv and _duplicate_timestamps.csv')
    if audit_only:return selected,summary
    if date_mismatch.any() or n_conflicts:
        raise ValueError(
            f'Time audit found {int(date_mismatch.sum())} filename/date mismatches and '
            f'{n_conflicts} conflicting duplicate groups. No figures were generated in this run. '
            f'See {OUTPUT_DIR}/{stem}_time_records.csv, _duplicate_timestamps.csv and _time_diagnostics.json. '
            'Do not drop conflicting records or reconstruct dates from filenames without checking the upstream time writer.')
    return selected,summary


def hourly_analysis(audit_only=False):
    files=[];file_dates=[]
    for file in sorted(RAW_DIR.glob(RAW_PATTERN)):
        match=re.fullmatch(r'merged_0\.1_(\d{8})_all_features_required\.nc',file.name)
        if match and int(match[1][:4])==YEAR:
            files.append(file);file_dates.append(pd.Timestamp(match[1]))
    if not files:raise FileNotFoundError(f'No raw files for {YEAR}: {RAW_DIR}/{RAW_PATTERN}')
    calendar=pd.date_range(f'{YEAR}-01-01',f'{YEAR}-12-31')
    missing_file_dates=calendar.difference(pd.DatetimeIndex(file_dates))
    refs=[];inventory=[];reference_nlt=None;mask_changes=[]
    # Metadata pass: determine actual timestamps, inventories and mask stability.
    for file in files:
        with xr.open_dataset(file,decode_times=True) as ds:
            gx,gy,gxd,gyd=grid(ds)
            if reference_nlt is None:
                lon,lat,xd,yd=gx,gy,gxd,gyd
                reference_nlt=nlt_domain(ds,yd,xd)
            elif not np.array_equal(gx,lon) or not np.array_equal(gy,lat):
                raise ValueError(f'Grid mismatch: {file}')
            different=int(np.count_nonzero(reference_nlt!=nlt_domain(ds,gyd,gxd)))
            if different:mask_changes.append({'file':file.name,'n_different_cells':different})
            all_times=input_times(ds)
            in_year=all_times.tz_convert(DISPLAY_TIMEZONE).year==YEAR
            t=all_times[in_year]
            if len(t)==0:raise ValueError(f'{file}: no timestamps in the configured local year')
            filename_date=re.search(r'_(\d{8})_',file.name)[1]
            for j in np.flatnonzero(in_year):
                utc=all_times[j];local=utc.tz_convert(DISPLAY_TIMEZONE)
                refs.append({'file':str(file),'filename_date':filename_date,'time_index':int(j),
                    'raw_time_value':str(ds[TIME_VAR].values[j]),
                    'timestamp_utc':utc,'timestamp_local':str(local),
                    'filename_matches_utc_or_local_date':filename_date in
                        [utc.strftime('%Y%m%d'),local.strftime('%Y%m%d')]})
            inventory.append({'file':file.name,'n_times_in_year':len(t),
                'first_time_utc':str(t.min()),'last_time_utc':str(t.max()),
                'local_hours':','.join(str(h) for h in sorted(set(t.tz_convert(DISPLAY_TIMEZONE).hour))),
                'n_NLT_cells_different_from_reference':different})
    selected_records,time_diagnostics=audit_record_times(refs,inventory,missing_file_dates,audit_only)
    if audit_only:return
    available=pd.DatetimeIndex([r['timestamp_utc'] for r in refs
        if (r['file'],r['time_index']) in selected_records]).sort_values()
    scheduled=EXPECTED_TIMES_CSV is not None
    expected=(timestamps(pd.read_csv(EXPECTED_TIMES_CSV)['timestamp']).sort_values()
              if scheduled else available)
    if expected.empty or expected.has_duplicates:
        raise ValueError('Expected timestamps must be nonempty and unique')
    if not (expected.tz_convert(DISPLAY_TIMEZONE).year==YEAR).all():
        raise ValueError('Expected schedule contains timestamps outside YEAR in the display timezone')
    # cos(latitude) area weights are appropriate for regular lat/lon spacing.
    if not all(np.allclose(np.diff(a),np.diff(a)[0],rtol=1e-5,atol=1e-7) for a in [lon,lat]):
        raise ValueError('Hourly regional aggregation requires a regular lat/lon grid')
    xx,yy=np.meshgrid(lon,lat)
    domain=reference_nlt&(xx>=EXTENT[0])&(xx<=EXTENT[1])&(yy>=EXTENT[2])&(yy<=EXTENT[3])
    if DOMAIN_MASK_FILE:
        with xr.open_dataset(DOMAIN_MASK_FILE) as ds:
            mx,my,mxd,myd=grid(ds)
            if not np.array_equal(mx,lon) or not np.array_equal(my,lat):
                raise ValueError('Domain mask grid differs from raw data')
            m=field2d(ds[DOMAIN_MASK_VAR],myd,mxd)
            domain &= np.isfinite(m)&(m==1)
    weights=np.where(domain,np.cos(np.deg2rad(yy)),0.)
    if weights.sum()<=0:raise ValueError('Empty analysis domain')
    counts=np.zeros(domain.shape,dtype=np.uint32)
    seen=np.zeros(len(expected),dtype=bool)
    coverage=np.zeros(len(expected),dtype=float)
    lookup={t:i for i,t in enumerate(expected)}
    for file in files:
        with xr.open_dataset(file,decode_times=True) as ds:
            gx,gy,gxd,gyd=grid(ds)
            if not np.array_equal(gx,lon) or not np.array_equal(gy,lat):
                raise ValueError(f'Grid mismatch in {file}')
            times=input_times(ds);td=ds[TIME_VAR].dims[0]
            for j,t in enumerate(times):
                if (str(file),j) not in selected_records:continue
                if t not in lookup:continue
                i=lookup[t]
                if seen[i]:raise ValueError(f'Duplicate input timestamp: {t}')
                seen[i]=True
                data=field2d(ds[NO2_VAR].isel({td:j}),gyd,gxd)
                valid=np.isfinite(data)&(data>=0)&domain
                counts+=valid.astype(np.uint32)
                coverage[i]=100*weights[valid].sum()/weights.sum()
        print(f'Processed {file.name}')
    if not seen.any():
        raise ValueError('No input timestamps match the expected schedule. Check time units, timezone, exact scan times and RAW_DIR.')
    missing=np.where(domain,100*(1-counts/len(expected)),np.nan)
    local=expected.tz_convert(DISPLAY_TIMEZONE)
    table=pd.DataFrame({'timestamp_utc':expected.astype(str),
        'timestamp_local':local.astype(str),'date':local.strftime('%Y-%m-%d'),
        'month':local.month,'hour':local.hour,'record_present':seen,
        'valid_coverage_percent':coverage,'missing_fraction_percent':100-coverage})
    monthly=table.groupby('month').agg(n_denominator_records=('record_present','size'),
        n_present_times=('record_present','sum'),
        missing_fraction_percent=('missing_fraction_percent','mean')).reindex(range(1,13))
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    stem=f'GEMS_NO2_spatiotemporal_missingness_{YEAR}'
    table.to_csv(OUTPUT_DIR/f'{stem}_hourly.csv',index=False)
    monthly.to_csv(OUTPUT_DIR/f'{stem}_monthly.csv',index_label='month')
    pd.DataFrame(inventory).to_csv(OUTPUT_DIR/f'{stem}_file_inventory.csv',index=False)
    pd.DataFrame({'missing_daily_file_date':missing_file_dates.strftime('%Y-%m-%d')}).to_csv(
        OUTPUT_DIR/f'{stem}_missing_daily_files.csv',index=False)
    xr.Dataset({'missing_fraction_percent':(('latitude','longitude'),missing),
                'valid_count':(('latitude','longitude'),np.where(domain,counts,np.nan)),
                'denominator_count':(('latitude','longitude'),np.where(domain,len(expected),np.nan)),
                'analysis_domain':(('latitude','longitude'),domain.astype(np.int8))},
               coords={'longitude':lon,'latitude':lat},attrs={'scope':ANALYSIS_SCOPE}).to_netcdf(OUTPUT_DIR/f'{stem}_maps.nc')
    audit={'scope':ANALYSIS_SCOPE,'quality_control':QC_DESCRIPTION,
        'expected_schedule':str(EXPECTED_TIMES_CSV),'source_timezone':SOURCE_TIMEZONE,
        'display_timezone':DISPLAY_TIMEZONE,'n_expected':len(expected),'n_present':int(seen.sum()),
        'n_absent_records':int((~seen).sum()),'denominator_mode':'explicit_schedule' if scheduled else 'existing_records',
        'n_input_files':len(files),'missing_daily_file_dates':missing_file_dates.strftime('%Y-%m-%d').tolist(),
        'time_diagnostics':time_diagnostics,
        'absent_timestamp_policy':('Included as unavailable in explicit schedule.' if scheduled else
            'Absent files and unsaved timestamps are not counted as pixel missingness. See inventory.'),
        'numeric_time_interpretation':'Unix seconds since 1970-01-01 UTC, inferred from supplied integers and date consistency; metadata has no units.',
        'nlt_mask_reference_file':str(files[0]),'NLT_mask_change_files':mask_changes,
        'domain_mask':str(DOMAIN_MASK_FILE),'extent':EXTENT,
        'region':'Fixed first-file NLT-valid mask intersected with extent and optional explicit mask.',
        'validity':'Finite GEMS_NO2 >= 0 after CF fill-value decoding. Zero is valid.',
        'heatmap':'Mean area-weighted coverage in each local date/hour. Gray means no denominator record, not zero coverage.',
        'warning':'Temporal availability includes unobserved areas within the selected window; it is not a cloud-only missing rate.'}
    (OUTPUT_DIR/f'{stem}_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    plot_products(lon,lat,missing,table,monthly)
    print(f'Input files: {len(files)}. Missing daily filenames: {missing_file_dates.strftime("%Y-%m-%d").tolist()}')
    print(f'Time range: {local.min()} to {local.max()}; local hours: {sorted(set(local.hour))}')
    print(f'Files with a different first-time NLT mask: {len(mask_changes)}. Fixed reference mask used throughout.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect',action='store_true')
    parser.add_argument('--seasonal',action='store_true')
    parser.add_argument('--hourly',action='store_true')
    parser.add_argument('--audit-time',action='store_true',help='Export timestamps and duplicate sources without reading duplicate NO2 fields or generating figures')
    parser.add_argument('--replot',action='store_true',help='Redraw existing maps and CSV without scanning raw files')
    args=parser.parse_args();style()
    default=not any([args.inspect,args.seasonal,args.hourly,args.audit_time,args.replot])
    if args.inspect or default:inspect_inputs()
    if args.replot:replot_saved()
    if args.seasonal:seasonal_maps()
    if args.audit_time:hourly_analysis(audit_only=True)
    if args.hourly or default:hourly_analysis()


if __name__=='__main__':main()

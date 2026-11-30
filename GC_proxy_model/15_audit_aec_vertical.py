#!/usr/bin/env python3
"""Read-only sampled audit of native GEOS-Chem MLHourly files.
Requires numpy and netCDF4. Output: summary.json, levels.csv, slices.csv.
Does not define total aerosol optics, tropopause, or a final layer cutoff.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

BASE = ['AODHyg532nm_' + x for x in ('SO4','SALA','SALC','OCPI','BCPI')]
DUST = ['AODDust532nm_bin' + str(i) for i in range(1,8)]
SOA = 'AODSOAfromAqIsoprene532nm'
COMPONENTS = BASE + [SOA] + DUST

def geometry(dz, pressure):
    """AGL layer edges from positive thickness; invalid layer propagates upward."""
    dz = np.where(np.isfinite(dz) & (dz > 0), dz, np.nan)
    top = np.cumsum(dz, axis=0) / 1000.0
    center = top - dz / 2000.0
    bad_order = np.isfinite(pressure[1:]) & np.isfinite(pressure[:-1]) & (pressure[1:] >= pressure[:-1])
    if np.any(bad_order):
        raise ValueError('Pressure must decrease upward; check native vertical order.')
    return center, top

def compare(actual, expected, rtol=2e-5, atol=1e-8):
    valid = np.isfinite(actual) & np.isfinite(expected)
    diff = np.abs(actual[valid] - expected[valid])
    return {'compared': int(valid.sum()),
            'validity_mismatch': int(np.count_nonzero(np.isfinite(actual) != np.isfinite(expected))),
            'failed': int(np.count_nonzero(diff > atol + rtol*np.abs(expected[valid]))),
            'max_abs_error': float(diff.max()) if diff.size else None}

def area_weights(lat, lon):
    # Rectilinear global grid, with pole rows treated as finite-area caps.
    if len(lat)<2 or len(lon)<2 or not np.all(np.diff(lat)>0) or not np.all(np.diff(lon)>0):
        raise ValueError('Expected increasing global lat/lon coordinates.')
    edges = np.r_[-90., (lat[:-1]+lat[1:])/2, 90.]
    if lat[0] > -85 or lat[-1] < 85 or not np.allclose(np.diff(lon),360/len(lon),atol=1e-3):
        raise ValueError('This audit expects the global grid; regional areas need explicit cell bounds.')
    return np.broadcast_to(np.diff(np.sin(np.deg2rad(edges)))[:,None],(len(lat),len(lon))).copy()

def describe(x):
    v=x[np.isfinite(x)]
    return [float(a) for a in np.percentile(v,[0,5,50,95,100])] if v.size else [None]*5

def finite_extreme(values, fn):
    values=[v for v in values if v is not None and np.isfinite(v)]
    return fn(values) if values else None

def save_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(args):
    from netCDF4 import Dataset, num2date
    out=Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    if any((out/n).exists() for n in ('summary.json','levels.csv','slices.csv')):
        raise FileExistsError('Report already exists. Select a new --output-dir.')
    root=Path(args.data_dir)
    paths=[root/f'GEOSChem.MLHourly.{y}{m:02d}{args.day:02d}.nc4'
           for y in args.years for m in args.months]
    missing=[str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Requested sampled files missing:\n'+'\n'.join(missing))
    rows=[];checks=[];aggregate=None;grid=None;metadata=None
    for path in paths:
        with Dataset(path,'r') as ds:
            required=COMPONENTS+['AEC532_selected','AOD532_selected_layer',
                               'AOD532_selected_column','Met_BXHEIGHT','Met_PMID','Met_PHIS']
            absent=[v for v in required if v not in ds.variables]
            if absent: raise KeyError(f'{path.name}: missing {absent}')
            lat=np.asarray(ds['lat'][:]);lon=np.asarray(ds['lon'][:]);lev=np.asarray(ds['lev'][:])
            if grid is None:
                grid=(lat,lon,lev);weights=area_weights(lat,lon)
                aggregate=np.zeros((len(lev),2),dtype=np.float64)
            elif any(not np.array_equal(a,b) for a,b in zip(grid,(lat,lon,lev))):
                raise ValueError(f'Grid changed: {path}')
            for name,unit in [('Met_BXHEIGHT','m'),('Met_PHIS','m'),('Met_PMID','hPa'),('AEC532_selected','km-1')]:
                if ds[name].units != unit: raise ValueError(f'{name}: expected {unit}, got {ds[name].units}')
            listed=ds['AOD532_selected_layer'].getncattr('components').split(',')
            if set(listed)!=set(COMPONENTS): raise ValueError('Selected AOD components changed.')
            metadata={'components':listed,'aec_units':ds['AEC532_selected'].units,
                      'vertical_grid':getattr(ds,'vertical_grid','unknown'),
                      'tropopause_candidates':[n for n in ds.variables if 'trop' in n.lower()]}
            times=num2date(ds['time'][:],ds['time'].units,calendar=getattr(ds['time'],'calendar','standard'))
            if any(f'{t.year:04d}{t.month:02d}{t.day:02d}' != path.name.split('.')[-2] for t in times):
                raise ValueError(f'Timestamp date does not match filename: {path}')
            for hour in args.hours:
                ix=[i for i,t in enumerate(times) if t.hour==hour and t.minute==0 and t.second==0]
                if len(ix)!=1: raise ValueError(f'{path}: no unique timestamp at {hour}:00')
                ti=ix[0]
                def read(name, dims=('lev','lat','lon')):
                    var=ds[name]
                    if var.dimensions != ('time',)+dims: raise ValueError(f'{name}: unexpected dimensions {var.dimensions}')
                    return np.asarray(np.ma.filled(np.ma.asarray(var[ti],dtype=np.float64),np.nan))
                dz=read('Met_BXHEIGHT');pressure=read('Met_PMID')
                aec=read('AEC532_selected');layer=read('AOD532_selected_layer')
                column=read('AOD532_selected_column',('lat','lon'))
                phis=read('Met_PHIS',('lat','lon'))
                center,top=geometry(dz,pressure)
                total=np.zeros_like(layer);soa=None
                for name in COMPONENTS:
                    v=read(name);total+=v
                    if name==SOA: soa=v
                expected=np.full_like(total,np.nan)
                np.divide(total*1000,dz,out=expected,where=np.isfinite(dz)&(dz>0))
                record={'file':path.name,'time':str(times[ti]),
                        'components_vs_layer':compare(layer,total),
                        'aec_formula':compare(aec,expected),
                        'column_sum':compare(column,np.sum(layer,axis=0))}
                checks.append(record)
                # Complete, nonnegative columns ONLY for interpretable optical fractions.
                good=np.all(np.isfinite(layer)&(layer>=0),axis=0)
                good &= np.all(np.isfinite(top),axis=0)
                ww=weights*good
                amount=np.sum(np.where(good[None],layer,0)*weights[None],axis=(1,2))
                aggregate[:,0]+=amount;aggregate[:,1]+=ww.sum()
                denom=amount.sum()
                retained=np.cumsum(amount)/denom if denom>0 else np.full(len(lev),np.nan)
                for k in range(len(lev)):
                    row={'file':path.name,'time':str(times[ti]),'level_1based':k+1,'lev_coordinate':float(lev[k]),
                         'aec_invalid_fraction':float(np.mean(~np.isfinite(aec[k]))),
                         'aec_negative_count':int(np.sum(np.isfinite(aec[k])&(aec[k]<0))),
                         'aec_finite_count':int(np.sum(np.isfinite(aec[k]))),
                         'aec_min':describe(aec[k])[0],
                         'aec_max':describe(aec[k])[-1],
                         'bad_thickness_count':int(np.sum(~np.isfinite(dz[k])|(dz[k]<=0))),
                         'complete_nonnegative_column_area_fraction':float(ww.sum()/weights.sum()),
                         'selected_aod_retained_fraction':float(retained[k]),
                         'soa_selected_column_fraction':float(np.sum(np.where(good,soa.sum(axis=0),0)*weights)/denom) if denom>0 else None}
                    for name,v in [('center_agl_km',center[k]),('top_agl_km',top[k]),
                                   ('center_asl_km',center[k]+phis/1000),('pressure_hpa',pressure[k])]:
                        row.update({name+'_'+q:value for q,value in zip(['min','p05','median','p95','max'],describe(v))})
                    rows.append(row)
        print(f'Audited {path.name}',flush=True)
    amounts=aggregate[:,0];denom=amounts.sum();levels=[]
    for k in range(len(amounts)):
        subset=[r for r in rows if r['level_1based']==k+1]
        levels.append({'level_1based':k+1,'lev_coordinate':float(grid[2][k]),
                       'selected_aod_retained_fraction':float(amounts[:k+1].sum()/denom) if denom>0 else None,
                       'top_agl_km_min':finite_extreme([r['top_agl_km_min'] for r in subset],min),
                       'top_agl_km_max':finite_extreme([r['top_agl_km_max'] for r in subset],max),
                       'aec_negative_count':sum(r['aec_negative_count'] for r in subset),
                       'aec_finite_count':sum(r['aec_finite_count'] for r in subset)})
    summary={'status':'REVIEW_REQUIRED' if any(v['failed'] or v['validity_mismatch'] or not v['compared'] for r in checks for v in [r['components_vs_layer'],r['aec_formula'],r['column_sum']]) or any(r['aec_negative_count'] or r['aec_invalid_fraction'] or r['bad_thickness_count'] for r in rows) else 'SAMPLED_CHECKS_PASSED',
             'sampling':vars(args),'files':len(paths),'time_slices':len(checks),'metadata_last_file':metadata,
             'checks':checks,'notes':[
                 'Sampled audit, not full-year validation; all spatial cells read at selected hours.',
                 'Selected-component AEC only; agreement of formulas does not prove complete aerosol optical coverage.',
                 'Heights use cumulative hourly mean thickness; centers use geometric midpoint approximation.',
                 'Optical fractions use complete nonnegative columns and grid-cell area weighting; no negative clipping.',
                 'Global retained optical fraction alone must not select a cutoff: inspect altitude coverage and upper-boundary effects.',
                 'No tropopause mask is derived. No data, cache, normalization or model files are modified.',
                 'SOA fraction is a diagnostic of this selected sum, not proof of difference from old GEOS-Chem optics.']}
    def clean(obj):
        if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items()}
        if isinstance(obj,list):return [clean(v) for v in obj]
        if isinstance(obj,float) and not np.isfinite(obj):return None
        return obj
    save_csv(out/'slices.csv',rows);save_csv(out/'levels.csv',levels)
    (out/'summary.json').write_text(json.dumps(clean(summary),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(summary['status'],out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--years',type=int,nargs='+',default=[2018,2019,2020])
    p.add_argument('--months',type=int,nargs='+',default=list(range(1,13)))
    p.add_argument('--day',type=int,default=15)
    p.add_argument('--hours',type=int,nargs='+',default=[0,6,12,18])
    a=p.parse_args()
    if not 1<=a.day<=28 or any(not 1<=m<=12 for m in a.months) or any(not 0<=h<=23 for h in a.hours):p.error('Invalid date/hour selection; day must be 1..28.')
    if len(set(a.years))!=len(a.years) or len(set(a.months))!=len(a.months) or len(set(a.hours))!=len(a.hours):p.error('Duplicate selections are not allowed.')
    run(a)

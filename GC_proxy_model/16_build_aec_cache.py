#!/usr/bin/env python3
"""Build an AEC sidecar aligned exactly with a geoschem_memmap_cache_v1 cache.

Dependencies: numpy, netCDF4. No torch/GPU required.
aec.npy: raw float32 [unique_state, 1, level, lat, lon], km-1.
samples.csv: unchanged parent sample IDs, including state_input_id/state_target_id.
Only train computes per-level state/delta moments (equal gridpoint weights).
Validation/test copies the training normalization verbatim.
--resume verifies build signature and input file size/mtime, then resumes by file.
Does not overwrite parent cache. This sidecar requires an AEC-aware training loader;
the old 18-species training scripts cannot consume it directly.
"""
import argparse
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import time
import numpy as np
from netCDF4 import Dataset, num2date

VARIABLE='AEC532_selected'
COMPONENTS=['AODHyg532nm_'+s for s in ('SO4','SALA','SALC','OCPI','BCPI')]+['AODSOAfromAqIsoprene532nm']+['AODDust532nm_bin'+str(i) for i in range(1,8)]

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def atomic_json(path,obj):
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def dt(s):
    t=datetime.fromisoformat(s.replace('Z','+00:00'))
    return t.replace(tzinfo=None) if t.tzinfo is None else t.astimezone(timezone.utc).replace(tzinfo=None)

class Moments:
    def __init__(self,L):self.n=0;self.mean=np.zeros(L);self.m2=np.zeros(L)
    def add(self,x):
        x=np.asarray(x,dtype=np.float64).reshape(len(self.mean),-1)
        n=x.shape[1];mean=x.mean(axis=1);m2=np.sum((x-mean[:,None])**2,axis=1)
        delta=mean-self.mean;total=self.n+n
        self.m2+=m2+delta**2*self.n*n/total
        self.mean+=delta*n/total;self.n=total
    def result(self,floor):
        raw=np.sqrt(np.maximum(self.m2/self.n,0))
        return dict(count_per_level=self.n,mean=self.mean.tolist(),std_raw=raw.tolist(),
                    std=np.maximum(raw,floor).tolist(),std_floor=floor)

def prepare(a):
    base=Path(a.base_cache).resolve();out=Path(a.output_dir).resolve()
    if base==out or base in out.parents or out in base.parents:
        raise ValueError('Use a separate sibling output directory, not inside the base cache.')
    m=json.loads((base/'manifest.json').read_text())
    if m.get('status')!='COMPLETE' or (base/'.INCOMPLETE').exists():raise ValueError('Base cache incomplete')
    if m.get('format_version')!='geoschem_memmap_cache_v1':raise ValueError('Unsupported parent cache format')
    split=m['split'];shape=m['groups']['state']['shape']
    if not 1<=a.levels<=shape[2]:raise ValueError('Invalid levels')
    coords={k:np.load(base/m['coordinate_files'][k],allow_pickle=False) for k in ('lev','lat','lon')}
    if [len(coords[k]) for k in ('lev','lat','lon')]!=shape[2:]:raise ValueError('Parent coordinate shape mismatch')
    refs_path=base/m['groups']['state']['refs_file'];samples_path=base/m['samples_file']
    refs=csv_rows(refs_path);samples=csv_rows(samples_path)
    if len(refs)!=shape[0] or len(samples)!=m['samples']:raise ValueError('Parent row count mismatch')
    refs.sort(key=lambda r:int(r['cache_index']))
    if [int(r['cache_index']) for r in refs]!=list(range(len(refs))):raise ValueError('State IDs not contiguous')
    if len({(r['source_path'],r['time_index']) for r in refs})!=len(refs):raise ValueError('Duplicate state refs')
    expected={};pairs=[];seen=set()
    for i,r in enumerate(samples):
        if int(r['cache_sample_index'])!=i or r['split']!=split:raise ValueError('Sample order/split mismatch')
        t0,t1=dt(r['input_time_utc']),dt(r['target_time_utc'])
        if t1-t0!=timedelta(hours=1) or t0.year!=t1.year:raise ValueError('Invalid hourly pair or annual boundary')
        if t0 in seen:raise ValueError('Duplicate input time')
        seen.add(t0);pair=[]
        for col,t in [('state_input_id',t0),('state_target_id',t1)]:
            k=int(r[col]);pair.append(k)
            if not 0<=k<len(refs):raise ValueError('Out of range state ID')
            if k in expected and expected[k]!=t:raise ValueError('Conflicting reference time')
            expected[k]=t
        pairs.append(pair)
    if len(expected)!=len(refs):raise ValueError('Unreferenced states')
    groups={};mapping={}
    for r in refs:
        original=r['source_path'];p=(Path(a.data_dir)/Path(original).name).resolve() if a.data_dir else Path(original).resolve()
        if str(p) in mapping and mapping[str(p)]!=original:raise ValueError('Basename collision under --data-dir')
        mapping[str(p)]=original
        groups.setdefault(str(p),[]).append((int(r['cache_index']),int(r['time_index'])))
    sources={}
    for p in groups:
        st=Path(p).stat();sources[p]={'size':st.st_size,'mtime_ns':st.st_mtime_ns}
    norm=None;norm_path=None
    if split=='train':
        if a.train_cache:raise ValueError('Train must compute its own normalization')
    else:
        if not a.train_cache:raise ValueError('Validation/test requires --train-cache')
        train=Path(a.train_cache).resolve();tm=json.loads((train/'manifest.json').read_text())
        if tm.get('status')!='COMPLETE' or (train/'.INCOMPLETE').exists() or tm['split']!='train':raise ValueError('Training AEC cache incomplete')
        norm_path=train/'normalization.json'
        if sha(norm_path)!=tm['normalization_sha256']:raise ValueError('Training normalization hash mismatch')
        norm=json.loads(norm_path.read_text())
        if norm['variable']!=VARIABLE or norm['levels']!=a.levels:raise ValueError('Training normalization incompatible')
        for k in coords:
            v=coords[k][:a.levels] if k=='lev' else coords[k]
            if not np.array_equal(v,np.load(train/(k+'.npy'),allow_pickle=False)):raise ValueError('Train/validation grid differs')
        if norm['time_end']>=min(t.isoformat() for t in expected.values()):raise ValueError('Evaluation must be after the training period')
    signature={'format_version':'aec_sidecar_v1','variable':VARIABLE,'units':'km-1','levels':a.levels,
               'base_cache':str(base),'base_manifest_sha256':sha(base/'manifest.json'),
               'refs_sha256':sha(refs_path),'samples_sha256':sha(samples_path),
               'sources':sources,'std_floor':a.std_floor,'script_sha256':sha(__file__),
               'training_normalization_sha256':sha(norm_path) if norm_path else None}
    return base,out,m,coords,refs_path,samples_path,refs,samples,expected,pairs,groups,signature,norm_path

def build(a):
    started=time.time()
    base,out,m,coords,rp,sp,refs,samples,expected,pairs,groups,sig,norm_path=prepare(a)
    shape=(len(refs),1,a.levels,len(coords['lat']),len(coords['lon']))
    size=int(np.prod(shape))*4
    logging.info('split=%s samples=%d shape=%s AEC=%.2f GiB',m['split'],len(samples),shape,size/2**30)
    if a.dry_run:
        print(json.dumps({'shape':shape,'array_GiB':size/2**30,'output':str(out),'source_files':len(groups)},indent=2));return
    out.mkdir(parents=True,exist_ok=True)
    # flock automatically releases after exit/kill; prevents simultaneous writers.
    import fcntl
    with (out/'.build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        progress=out/'progress.json'
        if progress.exists():
            if not a.resume:raise FileExistsError('Output exists; use --resume with identical options')
            state=json.loads(progress.read_text())
            if state['signature']!=sig:raise ValueError('Resume signature changed; choose a new output directory')
            if (out/'manifest.json').exists():
                final=json.loads((out/'manifest.json').read_text())
                if final['status']=='COMPLETE' and not (out/'.INCOMPLETE').exists():
                    logging.info('Already COMPLETE: %s',out);return
            arr=np.load(out/'aec.npy',mmap_mode='r+',allow_pickle=False)
            if arr.shape!=shape or arr.dtype!=np.float32:raise ValueError('Partial array shape/dtype mismatch')
        else:
            if any(p.name!='.build.lock' for p in out.iterdir()):raise FileExistsError('Output nonempty without valid progress; choose a new directory')
            if shutil.disk_usage(out).free<size+2**30:raise OSError('Insufficient free disk space (AEC array plus 1 GiB reserve)')
            (out/'.INCOMPLETE').write_text('AEC cache building\n')
            arr=np.lib.format.open_memmap(out/'aec.npy',mode='w+',dtype='float32',shape=shape)
            state={'signature':sig,'done':[],'audit':{}};atomic_json(progress,state)
        done=set(state['done'])
        for n,(path,items) in enumerate(groups.items(),1):
            if path in done:continue
            st=Path(path).stat()
            if {'size':st.st_size,'mtime_ns':st.st_mtime_ns}!=sig['sources'][path]:raise ValueError('Input file changed during build')
            lo=float('inf');hi=-float('inf');count=0
            with Dataset(path,'r') as ds:
                for k in coords:
                    v=np.asarray(ds[k][:])
                    if v.shape!=coords[k].shape or not np.allclose(v,coords[k],rtol=1e-6,atol=1e-7):raise ValueError(f'Coordinate mismatch {path}: {k}')
                var=ds[VARIABLE]
                if var.dimensions!=('time','lev','lat','lon') or var.units!='km-1':raise ValueError('AEC dimensions/units mismatch')
                comp=ds['AOD532_selected_layer'].getncattr('components').split(',')
                if comp!=COMPONENTS:raise ValueError('Optical component definition changed')
                times=num2date(ds['time'][:],ds['time'].units,calendar=getattr(ds['time'],'calendar','standard'))
                # Read the AEC day once to avoid repeatedly decompressing time chunks.
                raw=np.ma.asarray(var[:,:a.levels,:,:],dtype=np.float32)
                raw=np.asarray(raw.filled(np.nan),dtype=np.float32)
                for k,ti in items:
                    t=times[ti];actual=datetime(t.year,t.month,t.day,t.hour,t.minute,t.second)
                    if actual!=expected[k]:raise ValueError(f'Time mismatch: {path}, state {k}')
                    x=raw[ti]
                    if not np.isfinite(x).all():raise ValueError(f'Nonfinite/fill AEC: {path}, time {ti}')
                    if np.any(x<0):raise ValueError(f'Negative AEC: {path}, time {ti}, min={x.min()}')
                    arr[k,0]=x;lo=min(lo,float(x.min()));hi=max(hi,float(x.max()));count+=x.size
            arr.flush()
            done.add(path);state['done']=sorted(done);state['audit'][path]={'min':lo,'max':hi,'values':count}
            atomic_json(progress,state)
            logging.info('AEC files %d/%d | %s | %.1f min',n,len(groups),Path(path).name,(time.time()-started)/60)
        arr.flush()
        shutil.copyfile(rp,out/'refs_state.csv');shutil.copyfile(sp,out/'samples.csv')
        for k,v in coords.items():np.save(out/(k+'.npy'),v[:a.levels] if k=='lev' else v)
        if m['split']=='train':
            logging.info('Computing training-only per-level moments: state and hourly delta')
            sm=Moments(a.levels);dm=Moments(a.levels)
            for i in range(len(refs)):
                sm.add(arr[i,0])
                if (i+1)%1000==0:logging.info('State moments %d/%d',i+1,len(refs))
            for i,(t0,t1) in enumerate(pairs):
                dm.add(np.asarray(arr[t1,0],dtype=np.float64)-np.asarray(arr[t0,0],dtype=np.float64))
                if (i+1)%1000==0:logging.info('Delta moments %d/%d',i+1,len(pairs))
            norm={'format_version':'aec_normalization_v1','variable':VARIABLE,'units':'km-1',
                  'levels':a.levels,'fit_split':'train','time_start':min(expected.values()).isoformat(),
                  'time_end':max(expected.values()).isoformat(),'state':sm.result(a.std_floor),'delta':dm.result(a.std_floor),
                  'transform':'none','weighting':'equal gridpoint, per level; population standard deviation',
                  'state_definition':'all unique referenced states, once each',
                  'delta_definition':'target minus input, using sample pairs only (no annual bridge)',
                  'broadcast_shape':[1,a.levels,1,1],
                  'base_manifest_sha256':sig['base_manifest_sha256']}
            atomic_json(out/'normalization.json',norm)
        else:shutil.copyfile(norm_path,out/'normalization.json')
        # Check source metadata again before publishing COMPLETE.
        for path,old in sig['sources'].items():
            st=Path(path).stat()
            if old!={'size':st.st_size,'mtime_ns':st.st_mtime_ns}:raise ValueError('Source changed; do not use partial cache')
        final={'format_version':'aec_sidecar_v1','status':'COMPLETE','split':m['split'],
               'variable':VARIABLE,'units':'km-1','components':COMPONENTS,'shape':list(shape),'dtype':'float32',
               'storage':'raw_physical_values','array_file':'aec.npy','array_bytes':size,
               'levels_1based':[1,a.levels],'samples':len(samples),'unique_states':len(refs),
               'samples_file':'samples.csv','refs_file':'refs_state.csv',
               'index_contract':'aec index equals parent state index; use state_input_id and state_target_id',
               'base_cache':str(base),'base_manifest_sha256':sig['base_manifest_sha256'],
               'samples_sha256':sha(out/'samples.csv'),'refs_sha256':sha(out/'refs_state.csv'),
               'normalization_file':'normalization.json','normalization_sha256':sha(out/'normalization.json'),
               'time_start':min(expected.values()).isoformat(),'time_end':max(expected.values()).isoformat(),
               'audit':{'finite_nonnegative':True,'checked_values':sum(v['values'] for v in state['audit'].values()),
                        'min':min(v['min'] for v in state['audit'].values()),'max':max(v['max'] for v in state['audit'].values())},
               'notes':['Selected optical components, not certified total aerosol extinction.',
                        'Formula consistency was sampled separately; builder checks every cached AEC value.',
                        '37 levels are a computational domain, not a diagnosed tropopause mask.',
                        'Read parent meteorology/emissions with copied sample IDs; slice 3D forcings to retained levels.',
                        'Old 18-species normalization is unchanged; use this separate AEC normalization.'],
               'elapsed_seconds':time.time()-started}
        atomic_json(out/'manifest.json',final);(out/'.INCOMPLETE').unlink(missing_ok=True)
        logging.info('COMPLETE: %s | %.2f GiB',out,size/2**30)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base-cache',required=True,help='Existing split cache containing manifest.json and refs_state.csv')
    p.add_argument('--output-dir',required=True)
    p.add_argument('--data-dir',help='Optional relocated MLHourly directory; resolves original basenames here')
    p.add_argument('--levels',type=int,default=37)
    p.add_argument('--train-cache',help='Completed AEC training cache required for validation/test')
    p.add_argument('--std-floor',type=float,default=1e-8,help='Per-level normalization scale lower bound, km-1')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true',help='Validate parent tables and source existence; print required space without writing')
    a=p.parse_args()
    if not np.isfinite(a.std_floor) or a.std_floor<=0:p.error('--std-floor must be finite and positive')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    build(a)

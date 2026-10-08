#!/usr/bin/env python3
"""Read-only recheck of audited RT gaps against current production products."""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib
import numpy as np
import h5py
import hdf5plugin

BASE=Path('/orcd/home/002/yuanbian/project/LyC')
CATS=Path('/orcd/pool/008/yuanbian/LyC/catalogs_newgc')
SRC=BASE/'figures/halo_selection_verification_20260909'
OUT=BASE/'figures/rt_recovery_20260910'
SNAPS=[24,36,48,57,66,74,80,86,92,97,102,106,111,116,121]

def stamp(path):
    s=path.stat()
    return {'path':str(path),'size_bytes':s.st_size,'mtime_ns':s.st_mtime_ns,
            'mtime_utc':datetime.fromtimestamp(s.st_mtime,timezone.utc).isoformat(),
            'inode':s.st_ino,'nlink':s.st_nlink}

def scan_gid(ds,wanted):
    sha=hashlib.sha256(); found=[]; prev=None; sorted_unique=True
    for begin in range(0,len(ds),1_000_000):
        g=np.asarray(ds[begin:begin+1_000_000],dtype=np.int64)
        sha.update(g.tobytes())
        if g.size==0:continue
        if np.any(g[1:]<=g[:-1]) or (prev is not None and g[0]<=prev):sorted_unique=False
        prev=int(g[-1])
        if wanted.size:
            sg=np.sort(g)
            q=wanted[(wanted>=sg[0])&(wanted<=sg[-1])]
            i=np.searchsorted(sg,q)
            if len(q):found.extend(q[sg[i]==q].tolist())
    return {'count':len(ds),'gid_sha256_int64':sha.hexdigest(),
            'strictly_sorted':sorted_unique,'matches':sorted(set(found))}

result={'created_utc':datetime.now(timezone.utc).isoformat(),
        'source_audit':str(SRC),'snapshots':[]}
for snap in SNAPS:
    wanted=np.sort(np.load(SRC/f'reconciliation_{snap:03d}_rt_missing.npy').astype(np.int64))
    row={'snap':snap,'audited_missing_count':len(wanted),'catalogs':{},'partials':{}}
    for dust in ('dtm','dustfree'):
        p=CATS/f'ion_{snap:03d}_{dust}.hdf5'; before=stamp(p)
        with h5py.File(p,'r') as f:
            cat={'file':before,'main':scan_gid(f['gid'],wanted),
                 'outside_only':scan_gid(f['outside_only/gid'],wanted)}
            if 'massive_gid' in f:cat['massive']=scan_gid(f['massive_gid'],wanted)
        cat['unchanged_during_read']=before==stamp(p)
        alias=CATS.parent/'catalogs'/p.name
        cat['catalogs_alias_same_inode']=alias.exists() and alias.stat().st_ino==p.stat().st_ino
        represented=set(cat['main']['matches'])|set(cat['outside_only']['matches'])
        remaining=np.array([x for x in wanted if x not in represented],dtype=np.int64)
        np.save(OUT/f'inventory_{snap:03d}_{dust}_still_missing.npy',remaining)
        cat['still_missing_count']=len(remaining);row['catalogs'][dust]=cat
        print('CAT',snap,dust,'missing',len(remaining),'main',cat['main']['count'],flush=True)
    row['dust_membership_matches']={k:row['catalogs']['dtm'][k]['gid_sha256_int64']==row['catalogs']['dustfree'][k]['gid_sha256_int64'] for k in ('main','outside_only')}
    for dust in ('dtm','dustfree'):
        pdir=CATS/f'partial_snap{snap:03d}_{dust}'
        partial={'directory':str(pdir),'exists':pdir.exists(),'file_count':0,
                 'matching_rows':[],'read_errors':[],'newest_mtime_utc':None,
                 'files_newer_than_20260909':0}
        newest=0
        for j,p in enumerate(sorted(pdir.glob('*.hdf5'))):
            partial['file_count']+=1; st=p.stat();newest=max(newest,st.st_mtime)
            if st.st_mtime>=datetime(2026,9,9,tzinfo=timezone.utc).timestamp():partial['files_newer_than_20260909']+=1
            try:
                with h5py.File(p,'r') as f:
                    if 'gid' not in f:continue
                    g=np.asarray(f['gid'],dtype=np.int64)
                    if not wanted.size or not g.size:continue
                    idx=np.searchsorted(wanted,g);np.clip(idx,0,len(wanted)-1,out=idx)
                    match=np.flatnonzero(wanted[idx]==g)
                    for i in match:
                        partial['matching_rows'].append({'gid':int(g[i]),'path':str(p),
                           'Ndot_int':float(f['Ndot_int'][i]) if 'Ndot_int' in f else None})
            except Exception as e:partial['read_errors'].append({'path':str(p),'error':str(e)})
            if (j+1)%500==0:print('PART',snap,dust,j+1,flush=True)
        if newest:partial['newest_mtime_utc']=datetime.fromtimestamp(newest,timezone.utc).isoformat()
        row['partials'][dust]=partial
        print('PARTDONE',snap,dust,partial['file_count'],'matches',len(partial['matching_rows']),'errors',len(partial['read_errors']),flush=True)
    result['snapshots'].append(row)
    (OUT/'inventory_current.json').write_text(json.dumps(result,indent=2)+'\n')
result['total_audited_missing']=sum(r['audited_missing_count'] for r in result['snapshots'])
result['still_missing_by_variant']={d:sum(r['catalogs'][d]['still_missing_count'] for r in result['snapshots']) for d in ('dtm','dustfree')}
result['complete']=True
(OUT/'inventory_current.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# Current RT recovery inventory (2026-09-10)','',
       'Read-only recheck of the 2026-09-09 audited missing-RT GIDs against current production catalogs and existing partial catalogs. GID arrays were streamed in chunks; no production data were written.','',
       '| Snapshot | Audited gaps | Still absent DTM | Still absent dust-free | Matching partial rows DTM / dust-free |',
       '|---:|---:|---:|---:|---:|']
for r in result['snapshots']:
    lines.append(f"| {r['snap']:03d} | {r['audited_missing_count']:,} | {r['catalogs']['dtm']['still_missing_count']:,} | {r['catalogs']['dustfree']['still_missing_count']:,} | {len(r['partials']['dtm']['matching_rows'])} / {len(r['partials']['dustfree']['matching_rows'])} |")
lines += ['',f"Total audited missing GIDs: {result['total_audited_missing']:,}; current variants: {result['still_missing_by_variant']}.",
          'The JSON preserves source-file metadata and inode/link counts, SHA-256 hashes of every main/outside-only GID array, stream sortedness checks, all partial read errors, and matching partial rows.']
(OUT/'inventory_current.md').write_text('\n'.join(lines)+'\n')
print('DONE',result['still_missing_by_variant'],flush=True)

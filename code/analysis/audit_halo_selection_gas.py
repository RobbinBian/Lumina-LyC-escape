#!/usr/bin/env python3
"""Exact gas-count/EoS-occupancy audit; production catalogues remain read-only."""
import argparse
import json
import time
from pathlib import Path
import h5py
import numpy as np
try:
    import hdf5plugin
except ImportError:
    pass
ROOT = Path(__file__).resolve().parents[2]
SIM = Path('/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75')
CAT = Path('/orcd/pool/008/yuanbian/LyC/catalogs_newgc')
OUT = ROOT/'figures/halo_selection_verification_20260909'
CAP = 4096

def median_hist(hist):
    c = np.cumsum(hist); n = int(c[-1])
    if not n: return None
    m = float((np.searchsorted(c,(n+1)//2)+np.searchsorted(c,n//2+1))/2)
    assert m < CAP
    return m

def source(p):
    p=Path(p).resolve(); st=p.stat()
    return dict(path=str(p),size=st.st_size,mtime_ns=st.st_mtime_ns)

def audit(snap,chunk,ncheck):
    gp=SIM/f'group_files/fof_subhalo_tab_{snap:03d}.hdf5'
    cp=CAT/f'ion_{snap:03d}_dustfree.hdf5'
    with h5py.File(cp,'r') as f: gids=f['gid'][:]
    gids.sort(); assert np.all(gids[1:]>gids[:-1])
    hist={k:np.zeros(CAP+1,dtype=np.int64) for k in ('fof_candidates','main_rt')}
    stats={k:dict(zero_group_sfr=0,marginal_count=0,marginal_zero_sfr=0,invalid_sfr=0) for k in hist}
    examples={False:[],True:[]}; marginal=[]; not_eligible=0; t0=time.monotonic()
    with h5py.File(gp,'r') as f:
        g=f['Group']; ds=g['GroupLenType']; z=float(f['Header'].attrs['Redshift'])
        for start in range(0,len(ds),chunk):
            stop=min(start+chunk,len(ds)); a=ds[start:stop,:]
            gas=a[:,0]; sfr=g['GroupSFR'][start:stop]
            eligible=(gas>=4)&(a[:,4]>=1)
            lo,hi=np.searchsorted(gids,[start,stop]); ix=gids[lo:hi]-start
            not_eligible+=int(np.count_nonzero(~eligible[ix]))
            for key,sel in [('fof_candidates',eligible),('main_rt',ix)]:
                ns,sf=gas[sel],sfr[sel]; small=(ns>=4)&(ns<20)
                hist[key]+=np.bincount(np.minimum(ns,CAP),minlength=CAP+1)
                stats[key]['zero_group_sfr']+=int(np.count_nonzero(sf==0))
                stats[key]['invalid_sfr']+=int(np.count_nonzero(~np.isfinite(sf)|(sf<0)))
                stats[key]['marginal_count']+=int(small.sum())
                stats[key]['marginal_zero_sfr']+=int(np.count_nonzero(small&(sf==0)))
            idx=np.flatnonzero(eligible&(gas<20))
            if len(idx): marginal.append(np.column_stack((start+idx,gas[idx],sfr[idx])))
            for positive in (False,True):
                take=idx[(sfr[idx]>0)==positive][:max(0,ncheck-len(examples[positive]))]
                examples[positive].extend((int(start+i),int(gas[i]),float(sfr[i])) for i in take)
            if start%(chunk*25)==0: print('groups',snap,stop,'seconds',round(time.monotonic()-t0,1),flush=True)
        checks=[]
        with h5py.File(SIM/f'snapshots/snap_{snap:03d}.hdf5','r',rdcc_nbytes=256*1024**2) as sf:
            ds=sf['PartType0/StarFormationRate']
            for gid,n,expected in sorted(examples[False]+examples[True]):
                off=int(g['GroupOffsetType'][gid,0]); v=ds[off:off+n]
                valid=bool(np.all(np.isfinite(v)) and np.all(v>=0))
                occupancy=valid and bool(np.any(v>0))==bool(expected>0)
                same_sum=valid and bool(np.isclose(v.sum(dtype=np.float64),expected,rtol=2e-5,atol=1e-12))
                checks.append(dict(gid=gid,n_gas=n,group_sfr=expected,cell_sfr_sum=float(v.sum(dtype=np.float64)),eos_cells=int(np.count_nonzero(v>0)),occupancy_agrees=bool(occupancy),sum_agrees=bool(same_sum)))
                print('particle-check',snap,gid,occupancy,same_sum,flush=True)
        assert all(c['occupancy_agrees'] and c['sum_agrees'] for c in checks)
    for key,s in stats.items():
        s['n_halo']=int(hist[key].sum()); s['median_total_gas_cells']=median_hist(hist[key])
        s['fraction_marginal_no_eos']=s['marginal_zero_sfr']/s['marginal_count'] if s['marginal_count'] else None
        s['median_eos_cells_is_zero']=s['zero_group_sfr']>s['n_halo']/2
        assert s['invalid_sfr']==0
    assert stats['main_rt']['n_halo']==len(gids)
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/f'gas_snap{snap:03d}.npz',marginal_gid_ngas_group_sfr=np.vstack(marginal),**{f'{k}_hist':v for k,v in hist.items()})
    result=dict(snapshot=snap,redshift=z,group_source=source(gp),catalog_source=source(cp),populations=stats,main_rt_not_fof_eligible=not_eligible,no_eos_definition='GroupSFR == 0; sum of nonnegative gas-cell SFR; EoS marker SFR > 0',particle_checks=checks)
    (OUT/f'gas_snap{snap:03d}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(stats),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snaps',nargs='+',type=int,default=[116,121,106])
    p.add_argument('--chunk',type=int,default=2000000)
    p.add_argument('--checks-per-class',type=int,default=8)
    a=p.parse_args()
    for v in ([1,2,2],[4,8,12,16],[87]*4): assert median_hist(np.bincount(v,minlength=CAP+1))==np.median(v)
    for snap in a.snaps: audit(snap,a.chunk,a.checks_per_class)

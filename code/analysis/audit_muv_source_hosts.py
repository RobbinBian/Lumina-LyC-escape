#!/usr/bin/env python3
"""Read-only exhaustive formation-time/MUV host audit using actual FoF offsets."""
import argparse,json,time
from pathlib import Path
import numpy as np
import h5py
try:
 import hdf5plugin
except ImportError:
 pass
BASE=Path('/orcd/home/002/yuanbian/project/LyC')
CATS=Path('/orcd/pool/008/yuanbian/LyC/catalogs_newgc')
OUT=BASE/'figures/halo_selection_verification_20260909'
def audit(snap):
 t=time.time()
 with h5py.File(CATS/f'muv_{snap:03d}.hdf5') as f:
  gid=f['gid'][:]; ns=f['n_star'][:]
  sim=Path(str(f.attrs['simpath'])); p4=Path(str(f.attrs['parttype4_path']))
 assert np.all(np.diff(gid)>0)
 source_hosts=0; source_stars=0; mismatch=0; muv_missing=0; muv_extraneous=0; nonfinite=0; zeroform=0; examples=[]; prev_stop=None; offset_errors=0
 with h5py.File(sim/f'fof_subhalo_tab_{snap:03d}.hdf5') as f, h5py.File(p4) as p:
  lens=f['Group/GroupLenType']; offs=f['Group/GroupOffsetType']; af=p['GFM_StellarFormationTime']; ngrp=lens.shape[0]
  for g0 in range(0,ngrp,1000000):
   g1=min(ngrp,g0+1000000); n=lens[g0:g1,4].astype(np.int64); o=offs[g0:g1,4].astype(np.int64)
   offset_errors+=int(np.count_nonzero(o[1:]!=o[:-1]+n[:-1]))
   if prev_stop is not None:offset_errors+=int(o[0]!=prev_stop)
   lo=int(o[0]); hi=int(o[-1]+n[-1]); prev_stop=hi
   if offset_errors:raise ValueError('FoF offsets are not contiguous; cannot use grouped prefix reduction')
   a=af[lo:hi]; real=a>0; nonfinite+=int(np.count_nonzero(~np.isfinite(a))); zeroform+=int(np.count_nonzero(a==0))
   cs=np.empty(len(a)+1,dtype=np.int64); cs[0]=0; np.cumsum(real,out=cs[1:])
   counts=cs[o+n-lo]-cs[o-lo]
   source_hosts+=int(np.count_nonzero(counts)); source_stars+=int(counts.sum())
   j0,j1=np.searchsorted(gid,[g0,g1]); expected=np.zeros(g1-g0,dtype=np.int64); expected[gid[j0:j1]-g0]=ns[j0:j1]
   bad=np.flatnonzero(counts!=expected); mismatch+=len(bad)
   muv_missing+=int(np.count_nonzero((counts>0)&(expected==0))); muv_extraneous+=int(np.count_nonzero((counts==0)&(expected>0)))
   for j in bad[:max(0,20-len(examples))]:examples.append({'gid':int(g0+j),'source_n_star':int(counts[j]),'muv_n_star':int(expected[j])})
   if g0%10000000==0 or g1==ngrp:print('HOSTS',snap,g1,ngrp,'stars',source_stars,'mismatch',mismatch,'seconds',round(time.time()-t,1),flush=True)
 summary={'snap':snap,'method':'All FoF groups; real stars are GFM_StellarFormationTime>0 in actual GroupOffsetType/GroupLenType intervals. Exact integer star counts compared with MUV n_star, treating absent rows as zero only for this test.','group_count':ngrp,'muv_rows':len(gid),'source_star_host_count':source_hosts,'source_real_stars':source_stars,'muv_nstar_sum':int(ns.sum(dtype=np.int64)),'nstar_mismatch_groups':mismatch,'source_hosts_missing_muv':muv_missing,'muv_hosts_without_source_stars':muv_extraneous,'formation_time_nonfinite':nonfinite,'formation_time_zero':zeroform,'group_offsets_noncontiguous':offset_errors,'examples':examples,'source_fof':str(sim/f'fof_subhalo_tab_{snap:03d}.hdf5'),'source_parttype4':str(p4),'elapsed_seconds':time.time()-t}
 OUT.mkdir(exist_ok=True,parents=True);(OUT/f'muv_source_hosts_{snap:03d}.json').write_text(json.dumps(summary,indent=2)+'\n');print('HOSTS DONE',summary,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--snaps',nargs='+',type=int,default=[121,106]);args=p.parse_args()
 for snap in args.snaps:audit(snap)

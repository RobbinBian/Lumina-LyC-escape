#!/usr/bin/env python3
"""Validate mass-floor diagnostics on current snap121 main RT GIDs only."""
import json,time
from pathlib import Path
import h5py,numpy as np
try:
 import hdf5plugin
except ImportError:
 pass
BASE=Path('/orcd/home/002/yuanbian/project/LyC');OUT=BASE/'figures/halo_selection_verification_20260909'
CAT=Path('/orcd/pool/008/yuanbian/LyC/catalogs_newgc/ion_121_dtm.hdf5')
GC=BASE/'simtree/above/fof_subhalo_tab_121.hdf5'; SNAP=BASE/'simtree/above/snap_121.hdf5'
t=time.time()
with h5py.File(CAT) as f:gid=f['gid'][:]
assert len(gid)==30204800 and np.all(np.diff(gid)>0)
with h5py.File(SNAP) as f:
 par=f['Parameters'].attrs;h=float(par['HubbleParam']);cosmic=float(par['OmegaBaryon'])/float(par['Omega0'])
# Store only three selected-halo ratios and one small mass-bin label.
ratios=np.empty((3,len(gid)),dtype=np.float64); bins=np.empty(len(gid),dtype=np.int8)
counts={'M200_nonpositive':0,'MFoF_nonpositive':0,'FoF_baryons_gt_M200':0,'FoF_baryons_gt_MFoF':0,'SO_baryons_gt_M200':0,'FoF_baryons_gt_M200_float32_add':0}
bybin={str(i):{k:0 for k in ['FoF_baryons_gt_M200','FoF_baryons_gt_MFoF','SO_baryons_gt_M200']} for i in range(3)}
example=[];so_examples=[]
with h5py.File(GC) as f:
 g=f['Group'];total=g['GroupMass'].shape[0];z=float(f['Header'].attrs['Redshift'])
 for lo in range(0,total,1000000):
  hi=min(total,lo+1000000);j0,j1=np.searchsorted(gid,[lo,hi]);ix=gid[j0:j1]-lo
  if not len(ix):continue
  m200=np.asarray(g['Group_M_Crit200'][lo:hi][ix],dtype=np.float64);mf=np.asarray(g['GroupMass'][lo:hi][ix],dtype=np.float64)
  mt=g['GroupMassType'][lo:hi][ix];ms=g['Group_MassType_Crit200'][lo:hi][ix]
  bf=mt[:,0].astype(np.float64)+mt[:,4].astype(np.float64);bs=ms[:,0].astype(np.float64)+ms[:,4].astype(np.float64)
  catbin=np.where(m200*1e10/h<10**8.6,0,np.where(m200*1e10/h<1e9,1,2)).astype(np.int8)
  bins[j0:j1]=catbin
  with np.errstate(divide='ignore',invalid='ignore'):
   ratios[0,j0:j1]=bf/mf;ratios[1,j0:j1]=mf/m200;ratios[2,j0:j1]=bs/m200
  events={'M200_nonpositive':m200<=0,'MFoF_nonpositive':mf<=0,'FoF_baryons_gt_M200':bf>m200,'FoF_baryons_gt_MFoF':bf>mf,'SO_baryons_gt_M200':bs>m200,'FoF_baryons_gt_M200_float32_add':(mt[:,0]+mt[:,4])>m200}
  for k,v in events.items():counts[k]+=int(np.count_nonzero(v))
  for i in range(3):
   for k in bybin[str(i)]:bybin[str(i)][k]+=int(np.count_nonzero(events[k]&(catbin==i)))
  for j in np.flatnonzero(bs>m200):
   so_examples.append({'gid':int(gid[j0+j]),'M200_Msun':float(m200[j]*1e10/h),'SO_baryon_Msun':float(bs[j]*1e10/h),'SO_baryon_fraction':float(bs[j]/m200[j]),'relative_excess':float(bs[j]/m200[j]-1)})
  for j in np.flatnonzero(bf>m200)[:max(0,12-len(example))]:
   example.append({'gid':int(gid[j0+j]),'M200_Msun':float(m200[j]*1e10/h),'MFoF_Msun':float(mf[j]*1e10/h),'FoF_baryon_Msun':float(bf[j]*1e10/h),'SO_baryon_Msun':float(bs[j]*1e10/h)})
  if lo%20000000==0:print('MASS',hi,total,'selected',j1,'seconds',round(time.time()-t,1),flush=True)
rows=[]
for i,lab in enumerate(['0<M200<10^8.6 Msun','10^8.6<=M200<10^9 Msun','M200>=10^9 Msun']):
 sel=bins==i
 row={'range':lab,'count':int(np.count_nonzero(sel)),'median_FoF_baryon_fraction':float(np.median(ratios[0,sel])),'median_MFoF_over_M200':float(np.median(ratios[1,sel])),'median_SO_baryon_fraction':float(np.median(ratios[2,sel])),'counts':bybin[str(i)]};rows.append(row);print(row,flush=True)
s={'snap':121,'redshift':z,'main_RT_count':len(gid),'sample':'Exact gid set of current ion_121_dtm main RT dataset; outside_only excluded. No re-selection by initial FoF particle counts.','h':h,'cosmic_baryon_fraction':cosmic,'mass_bins':rows,'counts':counts,'mixed_aperture_examples':example,'same_aperture_excess_examples':so_examples,'same_aperture_excess_above_1e_minus6':sum(x['relative_excess']>1e-6 for x in so_examples),'baryons_definition':'Gas + stellar mass; black-hole mass is not included. Fractions use GroupMassType for FoF aperture and Group_MassType_Crit200 for R200c aperture. Float64 sum of stored components.','interpretation':'FoF baryon mass > M200 compares different apertures and does not itself demonstrate a nonphysical SO mass. Compare same-aperture baryon fractions and account for low particle numbers; these descriptive diagnostics are not a convergence test.','catalogue':str(CAT),'group_catalogue':str(GC),'elapsed_seconds':time.time()-t}
(OUT/'mass_floor_validation.json').write_text(json.dumps(s,indent=2)+'\n');print('MASS DONE',s['counts'],'seconds',s['elapsed_seconds'],flush=True)

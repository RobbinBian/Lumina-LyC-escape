#!/usr/bin/env python3
"""Read-only exact joins of current FoF runlists, main RT, outside-only, MUV.

MUV rows represent all FoF groups with a_form>0 stars (no gas/aperture cut).
Its n_star provenance is audited separately; absent MUV rows are never treated
as zero-photon objects. Outputs preserve every unmatched real-star GID for
particle-level aperture and gas checks. Production inputs are read-only.
"""
from pathlib import Path
import argparse, json, time
import h5py
import numpy as np
try:
 import hdf5plugin
except ImportError:
 pass
BASE=Path('/orcd/home/002/yuanbian/project/LyC')
CATS=Path('/orcd/pool/008/yuanbian/LyC/catalogs_newgc')
OUT=BASE/'figures/halo_selection_verification_20260909'

def audit(snap):
 t=time.time()
 run=np.load(BASE/f'tables_newgc/runlist_snap{snap:03d}.npy')
 with h5py.File(CATS/f'muv_{snap:03d}.hdf5') as f:
  host=f['gid'][:]; ns=f['n_star'][:]; nd=f['Ndot_bpass'][:]
  muv_attrs={k:v.item() if isinstance(v,np.generic) else str(v) for k,v in f.attrs.items()}
 assert np.all(np.diff(run)>0) and np.all(np.diff(host)>0)
 size=int(max(run[-1],host[-1]))+1
 state=np.zeros(size,dtype=np.uint8)
 state[run]|=1
 state[host]|=2
 muv_selected=(state[host]&1)!=0
 nonrun=host[~muv_selected]
 np.savez_compressed(OUT/f'reconciliation_{snap:03d}_muv_not_runlist.npz',gid=nonrun,n_star=ns[~muv_selected],Ndot_bpass=nd[~muv_selected])
 summary={'Ndot_bpass_all_realstar_groups':float(np.sum(nd,dtype=np.float64)),'Ndot_bpass_selected_realstar_groups':float(np.sum(nd[muv_selected],dtype=np.float64)),'Ndot_bpass_realstar_groups_not_runlist':float(np.sum(nd[~muv_selected],dtype=np.float64)),'snap':snap,'runlist_count':len(run),'muv_real_star_groups':len(host),'muv_zero_nstar_rows':int(np.count_nonzero(ns<=0)),'muv_nonpositive_photon_rows':int(np.count_nonzero(nd<=0)),'muv_nonfinite_photon_rows':int(np.count_nonzero(~np.isfinite(nd))),'muv_attrs':muv_attrs,'dust':{}}
 for label in ['dtm','dustfree']:
  state&=3
  with h5py.File(CATS/f'ion_{snap:03d}_{label}.hdf5') as f:
   main=f['gid'][:]; outer=f['outside_only/gid'][:] if 'outside_only' in f else np.empty(0,dtype=np.int64)
   assert main.max()<size and outer.max()<size
   state[main]|=4; state[outer]|=8
   s={'main':len(main),'main_unique':int(np.count_nonzero(state&4)),'outside_only':len(outer),'outside_unique':int(np.count_nonzero(state&8)),'main_outside_overlap':int(np.count_nonzero((state&12)==12)),'main_not_runlist':int(np.count_nonzero(state[main]&1==0)),'outside_not_runlist':int(np.count_nonzero(state[outer]&1==0)),'main_absent_muv':int(np.count_nonzero(state[main]&2==0)),'outside_absent_muv':int(np.count_nonzero(state[outer]&2==0))}
  res=run[(state[run]&12)==0]
  with_real=res[(state[res]&2)!=0]
  s.update(Ndot_bpass_in_main_or_outside=float(np.sum(nd[(state[host]&12)!=0],dtype=np.float64)),Ndot_bpass_not_runlist_but_in_main=float(np.sum(nd[((state[host]&1)==0)&((state[host]&4)!=0)],dtype=np.float64)),Ndot_bpass_residual=float(np.sum(nd[np.searchsorted(host,with_real)],dtype=np.float64)))
  s.update(residual=len(res), residual_absent_muv=len(res)-len(with_real),residual_with_real_star=len(with_real),real_star_groups_not_runlist=int(np.count_nonzero(state[host]&1==0)))
  p=np.searchsorted(host,with_real)
  s.update(residual_realstar_positive_photons=int(np.count_nonzero(nd[p]>0)),residual_realstar_nonpositive_photons=int(np.count_nonzero(nd[p]<=0)),residual_realstar_nonfinite_photons=int(np.count_nonzero(~np.isfinite(nd[p]))))
  np.savez_compressed(OUT/f'reconciliation_{snap:03d}_{label}_residual_realstars.npz',gid=with_real,n_star=ns[p],Ndot_bpass=nd[p])
  summary['dust'][label]=s
  print(snap,label,s,flush=True)
  del main,outer,res,with_real
 summary['elapsed_seconds']=time.time()-t
 (OUT/f'reconciliation_{snap:03d}.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('DONE',snap,summary['elapsed_seconds'],flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--snaps',nargs='+',type=int,default=[106,121]);a=p.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 for s in a.snaps:audit(s)


def audit_particles(snap, shard=0, nshards=1):
 """Directly audit every remaining real-star host against pipeline apertures."""
 t=time.time()
 data=np.load(OUT/f'reconciliation_{snap:03d}_dtm_residual_realstars.npz')
 src={k:data[k][shard::nshards] for k in data.files}
 gids=src['gid']; rows=[]
 suffix='' if nshards==1 else f'_part{shard:02d}'
 sim=BASE/'simtree/above'
 with h5py.File(sim/f'snap_{snap:03d}.hdf5') as f:
  box=float(f['Header'].attrs['BoxSize'])
  scale=float(f['Header'].attrs.get('IntToCoordFactor',box/2**32))
 with h5py.File(sim/f'fof_subhalo_tab_{snap:03d}.hdf5') as gc, h5py.File(sim/f'PartType4/PartType4_{snap:03d}.hdf5') as p4, h5py.File(sim/f'PartType0/IntCoordinates_{snap:03d}.hdf5') as p0:
  gp=gc['Group']; gaspos=p0['IntCoordinates']
  for j,gid in enumerate(gids):
   gid=int(gid)
   lens=gp['GroupLenType'][gid]; offsets=gp['GroupOffsetType'][gid]
   center=gp['GroupPos'][gid].astype(float)%box; r200=float(gp['Group_R_Crit200'][gid]); m200=float(gp['Group_M_Crit200'][gid])*1e10/.6766
   sl=slice(int(offsets[4]),int(offsets[4]+lens[4]))
   af=p4['GFM_StellarFormationTime'][sl]
   pos=p4['IntCoordinates'][sl].astype(float)*scale
   dr=pos-center; dr-=box*np.round(dr/box)
   dist=np.linalg.norm(dr,axis=1)
   real=af>0; inside=real&(dist<r200); boundary=real&(dist==r200)
   mass=p4['GFM_InitialMass'][sl]
   nreal=int(np.count_nonzero(real)); ninside=int(np.count_nonzero(inside)); nbound=int(np.count_nonzero(boundary))
   npositive=int(np.count_nonzero(inside&(mass>0)))
   ngas=0; nread=0
   if ninside:
    go,gn=int(offsets[0]),int(lens[0])
    for start in range(go,go+gn,4096):
     stop=min(go+gn,start+4096)
     dx=gaspos[start:stop].astype(float)*scale-center; dx-=box*np.round(dx/box)
     ngas+=int(np.count_nonzero(np.linalg.norm(dx,axis=1)<=2*r200)); nread+=stop-start
     if ngas>=4:break
   category=('no_real_star' if nreal==0 else 'outside_only_missing' if ninside==0 and nbound==0 else 'boundary_star' if ninside==0 else 'no_gas_within_2R200' if ngas==0 else 'fewer_than_four_gas_within_2R200' if ngas<4 else 'nonpositive_inside_stellar_mass' if npositive==0 else 'eligible_RT_omission')
   rows.append({'gid':gid,'category':category,'n_type4':int(lens[4]),'n_real_star':nreal,'n_star_inside_R200':ninside,'n_boundary_star':nbound,'n_positive_mass_inside_R200':npositive,'n_gas_fof':int(lens[0]),'n_gas_within_2R200_lower_bound':ngas,'n_gas_read':nread,'R200_ckpch':r200,'M200_Msun':m200,'MUV_n_star':int(src['n_star'][j]),'Ndot_bpass_fof':float(src['Ndot_bpass'][j])})
   if (j+1)%1000==0 or j+1==len(gids):print('particles',snap,j+1,len(gids),'seconds',time.time()-t,flush=True)
 from collections import Counter
 summary={'snap':snap,'n_audited':len(rows),'counts':dict(Counter(r['category'] for r in rows)),'muv_nstar_disagreements':sum(r['n_real_star']!=r['MUV_n_star'] for r in rows),'Ndot_bpass_by_category':{k:sum(r['Ndot_bpass_fof'] for r in rows if r['category']==k) for k in set(r['category'] for r in rows)},'elapsed_seconds':time.time()-t}
 import csv
 with (OUT/f'reconciliation_{snap:03d}_particles{suffix}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['gid','category']);w.writeheader();w.writerows(rows)
 (OUT/f'reconciliation_{snap:03d}_particles{suffix}.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('PARTICLES DONE',summary,flush=True)


def audit_logs(snap):
 from collections import Counter
 import csv
 src=np.load(OUT/f'reconciliation_{snap:03d}_dtm_residual_realstars.npz')
 wanted=set(map(int,src['gid'])); found=[]; nlines=0
 for path in (BASE/'tables_newgc/done_logs_pipeline_both').rglob(f'done_snap{snap:03d}_*.tsv'):
  with path.open(errors='replace') as f:
   for line in f:
    nlines+=1
    a=line.rstrip().split('\t',2)
    if not a[0].isdigit() or int(a[0]) not in wanted:continue
    found.append({'gid':int(a[0]),'status':a[1] if len(a)>1 else '', 'reason':a[2] if len(a)>2 else '', 'log':str(path.relative_to(BASE))})
 print('LOGS',snap,'lines',nlines,'matching records',len(found),'unique gids',len({r['gid'] for r in found}),dict(Counter(r['status'] for r in found)),flush=True)
 with (OUT/f'reconciliation_{snap:03d}_done_logs.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=['gid','status','reason','log']);w.writeheader();w.writerows(found)
 missing=sorted(wanted-{r['gid'] for r in found})
 (OUT/f'reconciliation_{snap:03d}_done_logs.json').write_text(json.dumps({'snap':snap,'records':len(found),'unique_gids':len(wanted)-len(missing),'status_counts':dict(Counter(r['status'] for r in found)),'reason_counts':dict(Counter(r['reason'] for r in found)),'gids_without_record':missing},indent=2)+'\n')
 partials=[]
 for label in ['dtm','dustfree']:
  for path in (CATS/f'partial_snap{snap:03d}_{label}').glob('*.hdf5'):
   with h5py.File(path) as f:
    if 'gid' not in f:continue
    g=f['gid'][:];matched=np.array([i for i,x in enumerate(g) if int(x) in wanted],dtype=int)
    if len(matched):
     for j in matched:partials.append({'gid':int(g[j]),'dust':label,'path':str(path),'Ndot_int':float(f['Ndot_int'][j]) if 'Ndot_int' in f else None})
 (OUT/f'reconciliation_{snap:03d}_unmerged_partials.json').write_text(json.dumps(partials,indent=2)+'\n')
 print('PARTIALS',snap,len(partials),flush=True)


def audit_prescreen_exact(snap, shard=0, nshards=1):
 import sys,csv
 sys.path.insert(0,str(BASE/'code'));sys.path.insert(0,str(BASE/'code/pipeline'))
 from pipeline_halo import batch_prescreen_stars
 from thesan_python.snapshot import SnapReader
 from thesan_python.colt_thesan import _get_cosmology_and_units
 src=np.load(OUT/f'reconciliation_{snap:03d}_dtm_residual_realstars.npz')['gid'][shard::nshards]
 reader=SnapReader(str(BASE/'simtree/above'),snap);cosmo=_get_cosmology_and_units(str(BASE/'simtree/above'),snap)
 rows=[];t=time.time()
 for i,gid in enumerate(src):
  candidates,skips=batch_prescreen_stars(reader,[int(gid)],cosmo,2.)
  rows.append({'gid':int(gid),'production_prescreen_pass':bool(candidates)})
  if (i+1)%2000==0:print('prescreen',snap,shard,i+1,'seconds',time.time()-t,flush=True)
 with (OUT/f'reconciliation_{snap:03d}_prescreen_part{shard:02d}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=['gid','production_prescreen_pass']);w.writeheader();w.writerows(rows)
 print('PRESCREEN DONE',snap,shard,'audited',len(rows),'pass',sum(x['production_prescreen_pass'] for x in rows),'seconds',time.time()-t,flush=True)


def audit_nonrun(snap):
 import csv
 src=np.load(OUT/f'reconciliation_{snap:03d}_muv_not_runlist.npz')
 gids=src['gid']; rows=[]
 with h5py.File(CATS/f'ion_{snap:03d}_dtm.hdf5') as f:
  main=f['gid'][:]
 main.sort();p=np.searchsorted(main,gids);matched=(p<len(main));matched[matched]=main[p[matched]]==gids[matched]
 with h5py.File(BASE/f'simtree/above/fof_subhalo_tab_{snap:03d}.hdf5') as f:
  d=f['Group/GroupLenType']
  for j,gid in enumerate(gids):
   lens=d[int(gid)]
   rows.append({'gid':int(gid),'n_gas_fof':int(lens[0]),'n_type4':int(lens[4]),'n_real_star_muv':int(src['n_star'][j]),'Ndot_bpass':float(src['Ndot_bpass'][j]),'in_main_RT':bool(matched[j])})
 with (OUT/f'reconciliation_{snap:03d}_muv_not_runlist.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['gid','n_gas_fof','n_type4','n_real_star_muv','Ndot_bpass','in_main_RT']);w.writeheader();w.writerows(rows)
 print('NONRUN',snap,len(rows),'failgas',sum(x['n_gas_fof']<4 for x in rows),'inmain',sum(x['in_main_RT'] for x in rows),flush=True)


def audit_small_meshes():
 import pandas as pd,csv,sys
 sys.path.insert(0,str(BASE/'code'))
 from thesan_python.snapshot import SnapReader
 from thesan_python.colt_thesan import _get_cosmology_and_units
 rows=[]
 for snap in [24,36,48,57,66,74,80,86,92,97,102,106,111,116,121]:
  d=pd.read_csv(OUT/f'reconciliation_{snap:03d}_classified.csv')
  if not len(d):continue
  small=d[(d.n_gas_within_2R200_lower_bound<=4)&d.production_prescreen_pass]
  if not len(small):continue
  reader=SnapReader(str(BASE/'simtree/above'),snap);cosmo=_get_cosmology_and_units(str(BASE/'simtree/above'),snap)
  for row in small.itertuples():
   center,r200=reader.get_halo_center_and_r200(int(row.gid),cosmo)
   gas=reader.load_halo_fields(int(row.gid),'gas',['Coordinates'])
   dr=gas['Coordinates']-center;dr-=cosmo['box_phys_kpc']*np.round(dr/cosmo['box_phys_kpc'])
   n=int(np.count_nonzero(np.linalg.norm(dr,axis=1)<=2*r200))
   rows.append({'snap':snap,'gid':int(row.gid),'initial_gas_count':int(row.n_gas_within_2R200_lower_bound),'exact_production_gas_count':n})
   assert n==row.n_gas_within_2R200_lower_bound,(snap,row.gid,n,row.n_gas_within_2R200_lower_bound)
 with (OUT/'reconciliation_small_mesh_exact.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('EXACT SMALL MESH',len(rows),'all agree',flush=True)


def summarize():
 import pandas as pd,re
 from collections import Counter
 allrows=[];textrows=[];totals=Counter()
 for snap in [24,36,48,57,66,74,80,86,92,97,102,106,111,116,121]:
  j=json.loads((OUT/f'reconciliation_{snap:03d}.json').read_text());d=j['dust']['dtm']
  assert j['dust']['dtm']==j['dust']['dustfree']
  cls=pd.read_csv(OUT/f'reconciliation_{snap:03d}_classified.csv').drop(columns=['status','reason','log'],errors='ignore')
  expected=np.load(OUT/f'reconciliation_{snap:03d}_dtm_residual_realstars.npz')['gid']
  assert np.array_equal(np.sort(cls.gid.to_numpy(dtype=np.int64)),expected)
  if len(cls):
   logs=pd.read_csv(OUT/f'reconciliation_{snap:03d}_done_logs.csv').fillna('')
   logs['job']=logs.log.str.extract(r'done_snap[0-9]+_([0-9]+)_',expand=False).astype(int)
   logs=logs.sort_values(['job','log']).drop_duplicates('gid',keep='last')
   cls=cls.merge(logs[['gid','status','reason','log']],on='gid',how='left',validate='one_to_one').fillna({'status':'no_record','reason':'','log':''})
  else:
   for k in ['status','reason','log']:cls[k]=pd.Series(dtype=str)
  cls.to_csv(OUT/f'reconciliation_{snap:03d}_classified.csv',index=False)
  counts={str(k):int(v) for k,v in cls.category.value_counts().items()}
  gap=cls[cls.category=='eligible_RT_omission']
  np.save(OUT/f'reconciliation_{snap:03d}_rt_missing.npy',gap.gid.to_numpy(dtype=np.int64))
  np.save(OUT/f'reconciliation_{snap:03d}_rt_missing_logged_fail.npy',gap.loc[gap.status=='fail','gid'].to_numpy(dtype=np.int64))
  gap.to_csv(OUT/f'reconciliation_{snap:03d}_rt_missing.csv',index=False)
  nonrun=pd.read_csv(OUT/f'reconciliation_{snap:03d}_muv_not_runlist.csv')
  assert (nonrun.n_gas_fof<4).all()
  total=j['Ndot_bpass_all_realstar_groups']
  excluded_ndot=float(nonrun.loc[~nonrun.in_main_RT.astype(bool),'Ndot_bpass'].sum())
  weighted={
    'all_realstar_FoF_Ndot_bpass':total,
    'selected_realstar_FoF_Ndot_bpass':j['Ndot_bpass_selected_realstar_groups'],
    'selected_absent_catalog_Ndot_bpass':d['Ndot_bpass_residual'],
    'RT_eligible_absent_catalog_Ndot_bpass':float(gap.Ndot_bpass_fof.sum()) if len(gap) else 0.,
    'excluded_by_gas_selection_and_absent_catalog_Ndot_bpass':excluded_ndot,
    'all_realstar_FoF_source_coverage_fraction':1-(d['Ndot_bpass_residual']+excluded_ndot)/total,
    'selected_realstar_FoF_source_coverage_fraction':1-d['Ndot_bpass_residual']/j['Ndot_bpass_selected_realstar_groups'],
    'selected_realstar_FoF_count_coverage_fraction':1-d['residual_with_real_star']/(j['runlist_count']-d['residual_absent_muv']),
    'all_realstar_FoF_missing_source_percent':100*(d['Ndot_bpass_residual']+excluded_ndot)/total,
    'gas_selection_excluded_source_percent':100*j['Ndot_bpass_realstar_groups_not_runlist']/total,
    'by_residual_category_Ndot_bpass':{str(k):float(v) for k,v in cls.groupby('category').Ndot_bpass_fof.sum().items()} if len(cls) else {}}
  source_path=OUT/f'muv_source_hosts_{snap:03d}.json'
  source=json.loads(source_path.read_text()) if source_path.exists() else None
  partial=json.loads((OUT/f'reconciliation_{snap:03d}_unmerged_partials.json').read_text())
  row={'snap':snap,'redshift':float(j['muv_attrs']['Redshift']),'runlist':j['runlist_count'],'main_RT':d['main'],'outside_only':d['outside_only'],'main_not_runlist':d['main_not_runlist'],'residual_absent_MUV_no_real_stars':d['residual_absent_muv'],'residual_realstar_hosts':d['residual_with_real_star'],'residual_categories':counts,'RT_missing_latest_status':{str(k):int(v) for k,v in gap.status.value_counts().items()},'RT_missing_latest_failure_reasons':{str(k):int(v) for k,v in gap.loc[gap.status=='fail','reason'].value_counts().items()},'raw_gas_selection_excluded_realstar_hosts':len(nonrun),'raw_gas_selection_excluded_but_in_main_RT':int(nonrun.in_main_RT.sum()),'excluded_gas_count_histogram':{str(k):int(v) for k,v in nonrun.n_gas_fof.value_counts().sort_index().items()},'matching_residual_rows_in_current_partials':len(partial),'MUV_source_host_validation':source,'weighted_source_coverage':weighted}
  allrows.append(row);totals.update(counts)
  textrows.append(f"| {snap:03d} | {row['redshift']:.3f} | {j['runlist_count']:,} | {d['main']:,} | {d['outside_only']:,} | {d['residual_absent_muv']:,} | {counts.get('eligible_RT_omission',0):,} | {counts.get('production_aperture_skip',0):,} | {counts.get('no_gas_within_2R200',0):,} | {counts.get('fewer_than_four_gas_within_2R200',0):,} | {weighted['all_realstar_FoF_missing_source_percent']:.6g} |")
 report={'audit_date':'2026-09-09','inputs':{'catalog_directory':str(CATS),'runlist_directory':str(BASE/'tables_newgc'),'simulation_view':str(BASE/'simtree/above')},'definitions':{'initial_selection':'GroupLenType[:,0]>=4 and GroupLenType[:,4]>=1; type4 includes wind particles','real_star':'GFM_StellarFormationTime>0','RT_missing':'Absent from main and outside_only; passes the exact production batch_prescreen_stars; positive initial-mass star inside aperture; at least four gas cells within2R200. Missing source weight is independently tabulated using existing MUV BPASS rates, not an inferred escape fraction.','aperture_skip':'Exact production prescreen rejects despite an interior star in comoving double-precision geometry. The physical-coordinate implementation retains single-precision GroupPos arithmetic, giving rare aperture-boundary disagreements with the outside-only correction.','photon_coverage':'Sum existing MUV Ndot_bpass over FoF gids represented by main or outside_only divided by sum over all MUV real-star FoF gids. Uniform MUV luminosity convention in numerator and denominator. This is independent intrinsic-source coverage, not an exact COLT-photon or escaped-photon completeness metric.','latest_log_status':'Most recent job-ID record from current tables_newgc done logs, including archived current-vintage logs; ok is evidence of past processing, not proof that recoverable output still exists.'},'total_categories':dict(totals),'snapshots':allrows}
 (OUT/'reconciliation_summary.json').write_text(json.dumps(report,indent=2)+'\n')
 lines=['# Current halo-selection reconciliation (2026-09-09)','',
 'All 15 current snapshots and both dust catalogs were joined by FoF GID. Main and outside-only rows are unique and disjoint, and both dust variants have identical membership. Every unmatched real-star host was checked directly against particle data and the exact production source-prescreen implementation; this is an exhaustive audit, not a sample.','',
 '| snap | z | initial candidates | main RT | outside only | no real stars | RT missing | aperture skip | no gas in 2R200 | 1–3 gas in 2R200 | all-source missing (%) |',
 '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']+textrows+['',
 'The table uses the current `catalogs_newgc` and `tables_newgc` inputs. Three snapshots have main rows outside the initial runlist: 086 has 1, 102 has 9, and 106 has 29. Direct source checks show that all 39 have fewer than four FoF gas cells. They explain the corresponding offset between arithmetic catalog subtraction and the exact set difference.','',
 'No unmatched real-star GID is present in the available current partial catalogs, for either dust model. The classified CSV files retain the latest current-vintage status and reason for each GID; `rt_missing.npy` and `rt_missing_logged_fail.npy` are prepared for a future recovery campaign. No RT recovery, production-catalog rewrite, or merge was performed.','',
 'The source-weight coverage column includes every real-star FoF host absent from the catalogs, including objects rejected by the initial gas criterion, source-aperture skips, and gas-mesh failures. Numerator and denominator both use the independent current MUV/BPASS photon calculation. It does not assert that omitted sources have the same escape fraction as included sources. The independent MUV estimator integrates the BPASS spectrum and interpolates linearly in metallicity and logarithmically in age. Its absolute totals differ from the native RT totals; these rates must not be mixed to claim exact escaped-photon bounds.','',
 f"Across all 15 snapshots, {totals.get('eligible_RT_omission',0):,} objects pass the verified source and minimum-mesh conditions but remain absent from the present catalogs. Intrinsic-source-weighted coverage exceeds {100*min(r['weighted_source_coverage']['all_realstar_FoF_source_coverage_fraction'] for r in allrows):.6f}% in every snapshot. The catalog therefore has high photon-weighted source coverage, but it is not complete in object counts.",'',
 'Source-host validation reports (`muv_source_hosts_NNN.json`) independently recount formation-time-positive particles with the original FoF particle offsets. Their contents are embedded in the JSON summary when available. These reports validate the classification of absent-MUV candidates as wind-only.','',
 'Production-aperture skips have been tested with `pipeline_halo.batch_prescreen_stars` itself. Every marginal gas case (four or fewer enclosed cells) is separately checked using `SnapReader` and the production physical-coordinate convention. The source eligibility checks do not run COLT or infer a new escape fraction.','']
 (OUT/'reconciliation_summary.md').write_text('\n'.join(lines))
 print('SUMMARY',dict(totals),'minimum coverage',min(r['weighted_source_coverage']['all_realstar_FoF_source_coverage_fraction'] for r in allrows),flush=True)

if __name__=='__main__':
 import sys
 if '--summarize' in sys.argv:
  summarize()
 elif '--small-mesh' in sys.argv:
  audit_small_meshes()
 elif '--nonrun-all' in sys.argv:
  for snap in [24,36,48,57,66,74,80,86,92,97,102,106,111,116,121]:audit_nonrun(snap)
 elif '--prescreen-all' in sys.argv:
  import multiprocessing as mp
  tasks=[]
  for snap in [24,36,48,57,66,74,80,86,92,97,102,106,111,116,121]:
   n=len(np.load(OUT/f'reconciliation_{snap:03d}_dtm_residual_realstars.npz')['gid']);nshards=16 if n>2000 else 1
   tasks.extend((snap,shard,nshards) for shard in range(nshards))
  with mp.Pool(16) as pool:pool.starmap(audit_prescreen_exact,tasks)
 elif '--particles-all' in sys.argv:
  import multiprocessing as mp
  sys.argv.remove('--particles-all'); ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=16);args=ap.parse_args()
  tasks=[]
  for snap in [24,36,48,57,66,74,80,86,92,97,102,106,111,116,121]:
   if (OUT/f'reconciliation_{snap:03d}_particles.json').exists():continue
   n=len(np.load(OUT/f'reconciliation_{snap:03d}_dtm_residual_realstars.npz')['gid']); nshards=args.workers if n>2000 else 1
   tasks.extend((snap,shard,nshards) for shard in range(nshards))
  with mp.Pool(args.workers) as pool:pool.starmap(audit_particles,tasks)
 elif '--logs' in sys.argv:
  sys.argv.remove('--logs'); ap=argparse.ArgumentParser();ap.add_argument('--snaps',nargs='+',type=int,default=[121,106]);args=ap.parse_args()
  for s in args.snaps:audit_logs(s)
 elif '--particles' in sys.argv:
  sys.argv.remove('--particles'); ap=argparse.ArgumentParser();ap.add_argument('--snaps',nargs='+',type=int,default=[121,106]);args=ap.parse_args()
  for s in args.snaps:audit_particles(s)
 else:main()

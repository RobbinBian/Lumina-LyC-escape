import time, h5py, hdf5plugin, numpy as np, json
from scipy.stats import spearmanr
t0=time.time()
SNAP="/home/yuanbian/project/LyC/simtree/above/snap_116.hdf5"
d=np.load("bh_p5_band_snap116.npz"); c=np.load("fof116_cols.npz")
gid_b,lam_b,S_b=d["gid"].astype(np.int64),d["lam"],d["S"]
qm_b,mbh_b,m200=d["bh_cumegyinjection_qm"],d["bh_mass"],d["m200"]
box=float(c["box"]); lent0,offt0,sfr,pos,r200=c["lent0"],c["offt0"],c["sfr"],c["pos"],c["r200"]
ok=((sfr[gid_b]>0)&(r200[gid_b]>0)&(lent0[gid_b]>100)&np.isfinite(S_b)&(S_b>0.95))
slow=ok&(lam_b>0)&(lam_b<=0.02); rapid=ok&(lam_b>=0.08)
lm,ls=np.log10(m200),np.log10(sfr[gid_b]); rng=np.random.default_rng(42)
ps,pr=[],[]
for m0 in np.arange(10.5,11.5,0.1):
    im=(lm>=m0)&(lm<m0+0.1)
    for s0 in np.arange(-1.5,3.0,0.5):
        ic_=im&(ls>=s0)&(ls<s0+0.5)
        cs,cr=np.nonzero(ic_&slow)[0],np.nonzero(ic_&rapid)[0]
        if cs.size>=2 and cr.size>=2:
            k=min(12,cs.size,cr.size)
            ps+=list(rng.choice(cs,k,replace=False)); pr+=list(rng.choice(cr,k,replace=False))
ps,pr=np.array(ps),np.array(pr); print("picks",ps.size,pr.size,flush=True)
I2P=box/2.0**32; MU=4.0/(8.0-5.0*0.24)
rows=[]; order=np.concatenate([ps,pr]); side=np.array(["slow"]*ps.size+["rapid"]*pr.size)
with h5py.File(SNAP,"r") as f:
    f0=f["PartType0"]
    for j,k in enumerate(np.argsort(offt0[gid_b[order]])):
        idx=order[k]; g=gid_b[idx]; a,ln=offt0[g],lent0[g]; sl=slice(a,a+ln)
        u=f0["InternalEnergy"][sl].astype(np.float64); mass=f0["Masses"][sl].astype(np.float64)
        hii=f0["HII_Fraction"][sl].astype(np.float64); sf=f0["StarFormationRate"][sl]
        pos_=f0["IntCoordinates"][sl].astype(np.float64)*I2P
        dx=pos_-pos[g]; dx-=box*np.round(dx/box); r=np.sqrt((dx**2).sum(1))
        n=(r<0.25*r200[g])&(sf<=0)
        if n.sum()<10: continue
        T=(2.0/3.0)*u*1e10*MU*1.67262192e-24/1.380649e-16
        w,Tn,xn=mass[n],T[n],1.0-hii[n]
        cold=Tn<10**4.5; hot=~cold
        rows.append(dict(side=side[k],lam=float(lam_b[idx]),qm=float(qm_b[idx]),mbh=float(mbh_b[idx]),
            xhi_cold=float(np.average(xn[cold],weights=w[cold])) if cold.sum() else np.nan,
            xhi_hot=float(np.average(xn[hot],weights=w[hot])) if hot.sum() else np.nan,
            fcold=float(w[cold].sum()/w.sum()), xhi_all=float(np.average(xn,weights=w))))
        if (j+1)%100==0: print(f"[{time.time()-t0:.0f}s] {j+1}",flush=True)
json.dump(rows,open("partD_rows.json","w")); print("rows",len(rows))
def med(s,k):
    v=[r[k] for r in rows if r["side"]==s and np.isfinite(r[k])]; return np.median(v) if v else np.nan
print("\n=== x_HI split by thermal phase (non-EoS, <0.25 R200) ===")
print(f"{'quantity':>10} {'slow':>11} {'rapid':>11} {'ratio':>8}")
for k in ("fcold","xhi_cold","xhi_hot","xhi_all"):
    s_,r_=med("slow",k),med("rapid",k); print(f"{k:>10} {s_:11.5f} {r_:11.5f} {r_/s_:8.3f}")
X=lambda k: np.array([r[k] for r in rows])
m=np.isfinite(X("xhi_cold"))
print("\nrank corr vs x_HI(cold gas only):")
for k in ("lam","qm","mbh"):
    print(f"  {k:>4}: rho = {spearmanr(X(k)[m],X('xhi_cold')[m]).correlation:+.3f}")

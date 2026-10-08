#!/usr/bin/env python3
"""f_esc--mass relation with M_FOF instead of M_200 (Oliver's test, 2026-08-31).

Same join-and-verify pattern as _diag_fbar_from_catalog.py: gid indexes the
group catalog, so first check the catalog's own M_200 against
Group_M_Crit200[gid] to prove the vintage matches, then join GroupMass.
Median (16-84) resolved f_esc and photon-weighted mean f_esc per 0.25 dex
mass bin, for both mass definitions, dust-free catalog.
"""
import numpy as np, h5py
try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAT = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_121_dustfree.hdf5"
GROUPCAT = "/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/group_files/fof_subhalo_tab_121.hdf5"
OUT = "/home/yuanbian/project/LyC/code/analysis/_diag_fesc_mass_mfof_snap121"
MIN_BIN = 40

with h5py.File(CAT, "r") as f:
    h = float(f.attrs["HubbleParam"]); z = float(f.attrs["Redshift"])
    gid = f["gid"][:]
    m200 = np.asarray(f["M_200"][:], np.float64)
    fesc = np.asarray(f["f_esc"][:], np.float64)
    ndot = np.asarray(f["Ndot_int"][:], np.float64)
print(f"catalog rows {gid.size:,}  z={z:.3f}  h={h}", flush=True)

with h5py.File(GROUPCAT, "r") as f:
    g = f["Group"]
    m200_gc = np.asarray(g["Group_M_Crit200"][:], np.float32)[gid].astype(np.float64)
    mfof = np.asarray(g["GroupMass"][:], np.float32)[gid].astype(np.float64)

d = np.abs(m200_gc - m200) / np.maximum(np.abs(m200), 1e-30)
bad = d > 1e-6
print(f"VINTAGE CHECK: mismatch>1e-6: {bad.sum():,} ({bad.mean():.3%})  max rel {d.max():.2e}")
if bad.sum():
    raise SystemExit("group catalog vintage does NOT match -- join invalid")
print("  -> vintage OK, gid join valid\n")
del m200_gc, d, bad

to_msun = 1e10 / h
lg200 = np.log10(np.maximum(m200 * to_msun, 1))
lgfof = np.log10(np.maximum(mfof * to_msun, 1))

edges = np.arange(8.0, 13.01, 0.25)
mid = 0.5 * (edges[:-1] + edges[1:])

def binned(lgm):
    idx = np.digitize(lgm, edges) - 1
    med = np.full(mid.size, np.nan); p16 = np.full(mid.size, np.nan)
    p84 = np.full(mid.size, np.nan); wme = np.full(mid.size, np.nan)
    cnt = np.zeros(mid.size, int)
    for i in range(mid.size):
        m = idx == i
        n = int(m.sum()); cnt[i] = n
        if n < MIN_BIN: continue
        fe = fesc[m]
        med[i], p16[i], p84[i] = np.median(fe), *np.percentile(fe, [16, 84])
        w = ndot[m]; sw = w.sum()
        wme[i] = (fe * w).sum() / sw if sw > 0 else np.nan
    return cnt, med, p16, p84, wme

c200, med200, p16_200, p84_200, w200 = binned(lg200)
cfof, medfof, p16_fof, p84_fof, wfof = binned(lgfof)

# ratio M_FOF/M_200 per M_200 bin
idx = np.digitize(lg200, edges) - 1
rat = np.full(mid.size, np.nan)
ok = m200 > 0
for i in range(mid.size):
    m = (idx == i) & ok
    if m.sum() >= MIN_BIN:
        rat[i] = np.median(mfof[m] / m200[m])

print(f"{'logM':>6} | {'N_200':>9} {'med200':>7} {'wmean200':>8} | {'N_FOF':>9} {'medFOF':>7} {'wmeanFOF':>8} | {'MFOF/M200':>9}")
for i in range(mid.size):
    print(f"{mid[i]:6.2f} | {c200[i]:9,d} {med200[i]:7.3f} {w200[i]:8.3f} | "
          f"{cfof[i]:9,d} {medfof[i]:7.3f} {wfof[i]:8.3f} | {rat[i]:9.2f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.fill_between(mid, p16_200, p84_200, alpha=0.18, color="C0")
ax.plot(mid, med200, "-o", ms=3, color="C0", label=r"$M_{200}$")
ax.plot(mid, medfof, "--s", ms=3, color="C3", label=r"$M_{\rm FoF}$")
ax.set(xlabel=r"$\log_{10} M\,[\mathrm{M_\odot}]$", ylabel=r"median $f_{\rm esc}^{\rm resolved}$",
       title=f"snap 121  z={z:.2f}  dust-free")
ax.legend()
ax = axes[1]
ax.plot(mid, w200, "-o", ms=3, color="C0", label=r"$M_{200}$")
ax.plot(mid, wfof, "--s", ms=3, color="C3", label=r"$M_{\rm FoF}$")
ax.set(xlabel=r"$\log_{10} M\,[\mathrm{M_\odot}]$", ylabel=r"$\dot N_{\rm int}$-weighted mean $f_{\rm esc}^{\rm resolved}$")
ax.legend()
ax = axes[2]
ax.plot(mid, rat, "-o", ms=3, color="k")
ax.axhline(1.0, ls=":", color="gray")
ax.set(xlabel=r"$\log_{10} M_{200}\,[\mathrm{M_\odot}]$", ylabel=r"median $M_{\rm FoF}/M_{200}$")
for ax in axes: ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT + ".png", dpi=150)
print(f"\nsaved {OUT}.png")

#!/bin/bash
#SBATCH --job-name=aggregate
#SBATCH --output=/home/yuanbian/project/LyC/logs/aggregate_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/aggregate_%j.err
#SBATCH --partition=ou_mki,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00

PYTHON="$HOME/.conda/envs/astro/bin/python3"

# Unbuffered output so logs appear in real-time
export PYTHONUNBUFFERED=1

"${PYTHON}" << 'PYEOF'
import numpy as np, h5py, os, time
from multiprocessing import Pool

cat_dir = '/orcd/pool/008/yuanbian/LyC/catalogs/partial_snap121'
out = '/home/yuanbian/project/LyC/notebooks/snap121_catalog_full.npz'
NWORKERS = 16
t0 = time.time()

print("Listing files...")
all_files = sorted(f for f in os.listdir(cat_dir) if f.startswith('partial_') and f.endswith('.hdf5'))
print(f'Found {len(all_files)} files ({time.time()-t0:.1f}s)')

def read_one(fn):
    """Read a single partial catalog, return tuple or None on error."""
    fp = os.path.join(cat_dir, fn)
    try:
        with h5py.File(fp, 'r') as f:
            return (f['gid'][:], f['f_esc'][:], f['f_abs'][:],
                    f['f_HI'][:], f['f_HeI'][:], f['L_int'][:], f['Ndot_int'][:])
    except Exception:
        return None

# Process in chunks to show progress
CHUNK = 20000
all_gid, all_fesc, all_fabs, all_fHI, all_fHeI, all_Lint, all_Ndot = [], [], [], [], [], [], []
errors = 0

with Pool(NWORKERS) as pool:
    for start in range(0, len(all_files), CHUNK):
        chunk = all_files[start:start+CHUNK]
        results = pool.map(read_one, chunk)
        for r in results:
            if r is None:
                errors += 1
            else:
                all_gid.append(r[0])
                all_fesc.append(r[1])
                all_fabs.append(r[2])
                all_fHI.append(r[3])
                all_fHeI.append(r[4])
                all_Lint.append(r[5])
                all_Ndot.append(r[6])
        done = min(start + CHUNK, len(all_files))
        print(f'  {done}/{len(all_files)} ({time.time()-t0:.0f}s, errors={errors})')

print(f'Read complete: {time.time()-t0:.0f}s, errors={errors}')

gid = np.concatenate(all_gid)
f_esc = np.concatenate(all_fesc)
f_abs = np.concatenate(all_fabs)
f_HI = np.concatenate(all_fHI)
f_HeI = np.concatenate(all_fHeI)
L_int = np.concatenate(all_Lint)
Ndot_int = np.concatenate(all_Ndot)

print(f'Total entries before dedup: {len(gid)}')
_, idx = np.unique(gid, return_index=True)
gid, f_esc, f_abs, f_HI, f_HeI, L_int, Ndot_int = (
    gid[idx], f_esc[idx], f_abs[idx], f_HI[idx], f_HeI[idx], L_int[idx], Ndot_int[idx])

np.savez(out, gid=gid, f_esc=f_esc, f_abs=f_abs, f_HI=f_HI, f_HeI=f_HeI,
         L_int=L_int, Ndot_int=Ndot_int)
print(f'\nDone: {len(gid)} unique halos -> {out} ({time.time()-t0:.0f}s)')
PYEOF

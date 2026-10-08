#!/bin/bash
#SBATCH --job-name=bench_v2
#SBATCH --output=/home/yuanbian/project/LyC/logs/bench_v2_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/bench_v2_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem-per-cpu=1500
#SBATCH --time=03:00:00

source ~/colt/colt_env.sh
cd /home/yuanbian/project/LyC/code/pipeline

# Clean compute-node's local cache so old binary works
rm -f /dev/shm/colt_cache/spec_Z_age_cache.hdf5

$HOME/.conda/envs/astro/bin/python3 - <<'PYEOF'
import sys, time, os, tempfile, shutil, subprocess
sys.path.insert(0, '/home/yuanbian/project/LyC/code/pipeline')
from build_ics import build_ic_for_halo
from pipeline_halo import generate_colt_config, cache_to_shm, BPASS_FILE, DUST_MODEL
from config import get_simpath

snap, gid = 121, 4
shm_src = cache_to_shm(BPASS_FILE)
shm_dust = cache_to_shm(DUST_MODEL)
tmpdir = tempfile.mkdtemp(prefix='bench_', dir='/dev/shm')
os.makedirs(f"{tmpdir}/output/tmp_g4", exist_ok=True)
os.makedirs(f"{tmpdir}/config", exist_ok=True)
ic = build_ic_for_halo(get_simpath(snap), snap, gid, tmpdir, 2.0, verbose=False)
cfg = generate_colt_config(snap, gid, ic, f"{tmpdir}/output/tmp_g4",
    f"{tmpdir}/config", Lx=0.0, Ly=0.0, Lz=0.0,
    dust_model=shm_dust, source_file=shm_src, dust_to_metal=0.04)

print(f"\n{'Binary':<10} {'Threads':<8} {'Time':<10} {'Speedup':<10} {'rc'}")
print("-" * 50)

results = {}
# Run OLD first so its first run regenerates fresh cache without "Already cached" warnings
for label, binary in [("OLD", "/home/yuanbian/colt/colt.old"),
                       ("NEW", "/home/yuanbian/colt/colt.new")]:
    for nt in [1, 4, 16]:
        shutil.rmtree(f"{tmpdir}/output/tmp_g4", ignore_errors=True)
        os.makedirs(f"{tmpdir}/output/tmp_g4", exist_ok=True)
        env = dict(os.environ); env['OMP_NUM_THREADS'] = str(nt)
        t0 = time.time()
        proc = subprocess.run([binary, cfg], env=env, capture_output=True, text=True, timeout=2400)
        t1 = time.time()
        elapsed = t1 - t0
        rc = proc.returncode
        results[(label, nt)] = (elapsed, rc)
        # speedup vs OLD same threads
        if label == "NEW" and ("OLD", nt) in results:
            old_t, old_rc = results[("OLD", nt)]
            speedup = old_t / elapsed if elapsed > 0 and old_rc == 0 else 0
            print(f"{label:<10} {nt:<8} {elapsed:>6.1f}s    {speedup:>5.2f}x      {rc}", flush=True)
        else:
            print(f"{label:<10} {nt:<8} {elapsed:>6.1f}s    -          {rc}", flush=True)
shutil.rmtree(tmpdir, ignore_errors=True)
PYEOF
echo "Done at $(date)"

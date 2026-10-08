#!/bin/bash
#SBATCH --job-name=bench_scale
#SBATCH --output=/home/yuanbian/project/LyC/logs/bench_scale_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/bench_scale_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem-per-cpu=1500
#SBATCH --time=02:00:00

source ~/colt/colt_env.sh
cd /home/yuanbian/project/LyC/code/pipeline

$HOME/.conda/envs/astro/bin/python3 - <<'PYEOF'
import sys, time, os, tempfile, shutil, subprocess
sys.path.insert(0, '/home/yuanbian/project/LyC/code/pipeline')
from build_ics import build_ic_for_halo
from pipeline_halo import generate_colt_config, cache_to_shm, BPASS_FILE, DUST_MODEL
from config import get_simpath

snap, gid = 121, 4
shm_src = cache_to_shm(BPASS_FILE)
shm_dust = cache_to_shm(DUST_MODEL)

# Build IC once, reuse
tmpdir = tempfile.mkdtemp(prefix='bench_', dir='/dev/shm')
os.makedirs(f"{tmpdir}/output/tmp_g4", exist_ok=True)
os.makedirs(f"{tmpdir}/config", exist_ok=True)
ic = build_ic_for_halo(get_simpath(snap), snap, gid, tmpdir, 2.0, verbose=False)

# Generate config
cfg = generate_colt_config(snap, gid, ic, f"{tmpdir}/output/tmp_g4",
    f"{tmpdir}/config", Lx=0.0, Ly=0.0, Lz=0.0,
    dust_model=shm_dust, source_file=shm_src, dust_to_metal=0.04)

print(f"\n{'='*60}\nScaling test: snap121 gid=4, colt=NEW (~/colt/colt.new)\n{'='*60}")
print(f"{'Threads':<10} {'Time':<12} {'Speedup vs 1T':<15}")

t_1thread = None
for nt in [1, 2, 4, 8, 16]:
    env = dict(os.environ)
    env['OMP_NUM_THREADS'] = str(nt)
    t0 = time.time()
    proc = subprocess.run(["/home/yuanbian/colt/colt.new", cfg],
                          env=env, capture_output=True, text=True, timeout=2400)
    t1 = time.time()
    elapsed = t1 - t0
    if nt == 1: t_1thread = elapsed
    su = t_1thread / elapsed if t_1thread else 1
    status = "OK" if proc.returncode == 0 else f"FAIL rc={proc.returncode}"
    print(f"{nt:<10} {elapsed:>6.1f}s     {su:>5.2f}x         {status}")

shutil.rmtree(tmpdir, ignore_errors=True)
PYEOF
echo "Done at $(date)"

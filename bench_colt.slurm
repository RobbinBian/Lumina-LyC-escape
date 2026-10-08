#!/bin/bash
#SBATCH --job-name=colt_bench
#SBATCH --output=/home/yuanbian/project/LyC/logs/colt_bench_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/colt_bench_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem-per-cpu=1500
#SBATCH --time=00:30:00

source ~/colt/colt_env.sh
cd /home/yuanbian/project/LyC/code/pipeline
$HOME/.conda/envs/astro/bin/python3 - <<'PYEOF'
import sys, time, os, tempfile, shutil, subprocess
sys.path.insert(0, '/home/yuanbian/project/LyC/code/pipeline')
from build_ics import build_ic_for_halo
from pipeline_halo import generate_colt_config, cache_to_shm, BPASS_FILE, DUST_MODEL
from config import get_simpath

snap, gid = 121, 4
tmpdir = tempfile.mkdtemp(prefix='bench_', dir='/dev/shm')
os.makedirs(f"{tmpdir}/output/tmp_g4", exist_ok=True)
os.makedirs(f"{tmpdir}/config", exist_ok=True)

shm_src = cache_to_shm(BPASS_FILE)
shm_dust = cache_to_shm(DUST_MODEL)

t0 = time.time()
ic = build_ic_for_halo(get_simpath(snap), snap, gid, tmpdir, 2.0, verbose=False)
t1 = time.time()
print(f"[IC]   {t1-t0:6.1f}s")

cfg = generate_colt_config(
    snap, gid, ic, f"{tmpdir}/output/tmp_g4", f"{tmpdir}/config",
    Lx=0.0, Ly=0.0, Lz=0.0,
    dust_model=shm_dust, source_file=shm_src, dust_to_metal=0.04)
print(f"[CFG]  {cfg}")

env = dict(os.environ)
env['OMP_NUM_THREADS'] = '16'
t2 = time.time()
proc = subprocess.run(
    ["/home/yuanbian/colt/colt", cfg],
    env=env, capture_output=True, text=True, timeout=900)
t3 = time.time()
print(f"[COLT] {t3-t2:6.1f}s, rc={proc.returncode}")
print("--- stdout last 15 lines ---")
print('\n'.join(proc.stdout.splitlines()[-15:]))
if proc.returncode != 0:
    print("--- stderr last 15 ---")
    print('\n'.join(proc.stderr.splitlines()[-15:]))
shutil.rmtree(tmpdir, ignore_errors=True)
PYEOF
echo "Done at $(date)"

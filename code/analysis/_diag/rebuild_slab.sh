#!/bin/bash
# Rebuild every fig00 column. Submit through SLURM rather than running here, one
# job per snapshot, since a single slab takes about seven hours.
#
# --center is mandatory. make_showcase_slab.py otherwise centres on each
# snapshot's own most-massive halo, and at snap 092 that pick flipped to a
# cluster 100 cMpc away (M200 2.521e2 against 2.223e2, a 12% margin), so that
# column showed an unrelated region. 0.785434 is the snap-111 centre.
CENTER=0.785434
for s in 57 74 86 97 111 121; do
  sbatch --export=ALL,SNAP=$s,CENTER=$CENTER "$HOME/project/LyC/code/pipeline/showcase_slab.slurm"
done

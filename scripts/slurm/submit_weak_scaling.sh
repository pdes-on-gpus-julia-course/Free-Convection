#!/bin/bash
# Submit the weak scaling series on daint: the same local grid per GPU on 1, 2, 4, 8, ... GPUs.
# Each job writes its own CSV under out/benchmarks/weak_scaling/.
#
# Usage, from the repository root:
#   bash scripts/slurm/submit_weak_scaling.sh                 # LOCAL_N=256, 1 2 4 8 16 GPUs
#   LOCAL_N=128 bash scripts/slurm/submit_weak_scaling.sh 1 2 4 8
#   SOLVER=smooth HIDE_COMM=true  bash scripts/slurm/submit_weak_scaling.sh   # smooth version, communication hidden
#   SOLVER=smooth HIDE_COMM=false bash scripts/slurm/submit_weak_scaling.sh   # smooth version, without hiding
# One node has 4 GPUs, so up to 4 processes run on one node, more use ceil(n/4) nodes.

set -euo pipefail
export LOCAL_N=${LOCAL_N:-256}
export NT=${NT:-0}
export MACHINE=${MACHINE:-gh200}
export SOLVER=${SOLVER:-mpi}
export HIDE_COMM=${HIDE_COMM:-true}
if (($# == 0)); then set -- 1 2 4 8 16; fi

for n in "$@"; do
    if [ "$n" -le 4 ]; then
        nodes=1; per_node=$n
    else
        nodes=$(( (n + 3) / 4 )); per_node=4
    fi
    echo "submitting $n GPUs ($nodes node(s), $per_node per node), local ${LOCAL_N}^3, SOLVER=$SOLVER, HIDE_COMM=$HIDE_COMM"
    sbatch --nodes=$nodes --ntasks=$n --ntasks-per-node=$per_node --job-name="fc3d_weak_${SOLVER}_$n" \
           scripts/slurm/sbatch_mpi_gpu.sh benchmark/weak_scaling_mpi.jl
done

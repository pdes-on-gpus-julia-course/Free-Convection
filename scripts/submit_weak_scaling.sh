#!/bin/bash
# Submit the weak scaling series on daint: the same local grid per GPU on 1, 2, 4, 8, ... GPUs.
# Every job appends one line to out/benchmark_weak_scaling/weak_scaling_${MACHINE}.csv.
#
# Usage, from the repository root:
#   bash scripts/submit_weak_scaling.sh                 # LOCAL_N=256, 1 2 4 8 16 GPUs
#   LOCAL_N=128 bash scripts/submit_weak_scaling.sh 1 2 4 8
# One node has 4 GPUs, so up to 4 processes run on one node, more use ceil(n/4) nodes.

export LOCAL_N=${LOCAL_N:-256}
export NT=${NT:-0}
export MACHINE=${MACHINE:-gh200}
NPROCS=${@:-1 2 4 8 16}

for n in $NPROCS; do
    if [ "$n" -le 4 ]; then
        nodes=1; per_node=$n
    else
        nodes=$(( (n + 3) / 4 )); per_node=4
    fi
    echo "submitting $n GPUs ($nodes node(s), $per_node per node), local ${LOCAL_N}^3"
    sbatch --nodes=$nodes --ntasks=$n --ntasks-per-node=$per_node --job-name="fc3d_weak_$n" \
           scripts/sbatch_mpi_gpu.sh scripts/weak_scaling_mpi.jl
done

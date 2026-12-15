#!/bin/bash -l
# Run a (multi-)GPU Julia script on daint (one MPI rank per GPU).
#
# Usage, from the repository root:
#   sbatch scripts/slurm/sbatch_mpi_gpu.sh examples/run_convection.jl          # 1 node, 4 GPUs
#   sbatch --ntasks-per-node=1 scripts/slurm/sbatch_mpi_gpu.sh <script.jl>         # 1 GPU
#   sbatch --nodes=2 scripts/slurm/sbatch_mpi_gpu.sh <script.jl>                   # 2 nodes, 8 GPUs
# Command-line options of sbatch override the #SBATCH lines below.
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name="fc3d_mpi"
#SBATCH --output=fc3d_mpi.%j.o
#SBATCH --error=fc3d_mpi.%j.e
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --constraint=gpu

set -euo pipefail
export USE_GPU=true
# CUDA-aware MPI: halos are sent directly from GPU memory
export MPICH_GPU_SUPPORT_ENABLED=1
export IGG_CUDAAWARE_MPI=1

srun --uenv julia/26.3:v1 --view=juliaup --uenv-passthrough=ignore julia --project=. "$@"

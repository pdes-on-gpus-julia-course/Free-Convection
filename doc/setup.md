# Setup and running

Requirements: Julia 1.12 and, for GPU runs, an NVIDIA GPU. All output is written to `out/` (not tracked by git).

## 1. Local

```bash
git clone https://github.com/qy-lu/Free-Convection.git
cd Free-Convection
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Run all commands from the repository root. `USE_GPU=true` selects the GPU; without it the CPU (Threads) backend is used. In PowerShell write `$env:USE_GPU="true"; <command>`.

| Task | Command | Output |
|---|---|---|
| Single-GPU simulation | `USE_GPU=true julia --project=. free_convection_3d_xpu.jl` | `free_convection_3d_xpu.mp4` |
| MPI version, one process | `USE_GPU=true julia --project=. free_convection_3d_xpu_mpi.jl` | `out/free_convection_3d_xpu_mpi/` |
| MPI version, smooth initial noise | `USE_GPU=true julia --project=. free_convection_3d_xpu_mpi_smooth.jl` | `out/free_convection_3d_xpu_mpi_smooth/` |
| Performance vs grid size | `USE_GPU=true MACHINE=rtx5070ti julia --project=. scripts/benchmark_scaling.jl` | `out/benchmark_scaling/scaling_<MACHINE>.csv` |
| Plot the performance | `julia --project=. scripts/plot_scaling.jl` | `out/benchmark_scaling/scaling_*.png` |

`benchmark_scaling.jl` reads `SIZES` (default `32,64,96,128,192,256`) and `NT` (default 5). Multi-process MPI runs are done on the cluster.

## 2. Viewer

```bash
pip install pyvista pyvistaqt PySide6-Essentials
python scripts/view_pvd.py free_convection_3d_xpu_mpi_smooth
```

The argument can be a `.pvd` file, a folder, or a run name, which is looked up in `out/<name>/`.

## 3. Cluster (daint, GH200)

Submit every job from the repository root. `scripts/sbatch_mpi_gpu.sh` starts one MPI rank per GPU (4 GPUs per node). It sets `USE_GPU=true`, `MPICH_GPU_SUPPORT_ENABLED=1` and `IGG_CUDAAWARE_MPI=1`, and runs Julia inside the uenv.

| Task | Command |
|---|---|
| MPI run on 4 GPUs (1 node) | `sbatch --time=02:00:00 scripts/sbatch_mpi_gpu.sh free_convection_3d_xpu_mpi_smooth.jl` |
| MPI run on 1 GPU | `sbatch --ntasks-per-node=1 scripts/sbatch_mpi_gpu.sh free_convection_3d_xpu_mpi_smooth.jl` |
| MPI run on 8 GPUs (2 nodes) | `sbatch --nodes=2 scripts/sbatch_mpi_gpu.sh free_convection_3d_xpu_mpi_smooth.jl` |
| Single-GPU performance vs grid size | `MACHINE=gh200 SIZES=32,64,96,128,192,256,384 NT=2 sbatch --ntasks-per-node=1 --time=01:00:00 scripts/sbatch_mpi_gpu.sh scripts/benchmark_scaling.jl` |
| Weak scaling (1, 2, 4, 8, 16 GPUs) | `bash scripts/submit_weak_scaling.sh` (local size `LOCAL_N=256` by default) |

- Check jobs with `squeue --me`. The log files are `fc3d_mpi.<jobid>.o` and `fc3d_mpi.<jobid>.e` in the directory you submitted from.
- Interactive alternative: `salloc -C'gpu' -Apde-on-gpu-2026 -N1 --time=01:00:00`, then run `srun -n4 --gpus-per-task=1 --uenv julia/26.3:v1 --view=juliaup julia --project <script.jl>` with the same environment variables as in `sbatch_mpi_gpu.sh`.

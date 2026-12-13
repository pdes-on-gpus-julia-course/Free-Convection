# Free-Convection

[![CI](https://github.com/qy-lu/Free-Convection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/qy-lu/Free-Convection/actions/workflows/ci.yml)

Final project for the course "Solving PDEs on GPUs" (ETH Zürich, 2026), by Thomas Lu and David Doebel.

This is a 3D thermal convection solver (Rayleigh–Bénard type) written in Julia with
[ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl) and
[ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl). The same code runs on CPU threads, on one
GPU, or on many GPUs with MPI. All computations use Float64.

## Physics

The fluid is isoviscous and Boussinesq, with an infinite Prandtl number. In every time step a Stokes problem is solved for
the velocity and pressure, and then the temperature is advected and diffused:

$$
\nabla \cdot \tau - \nabla P + \rho g \alpha \, T \, \mathbf{e}_y = 0, \qquad \nabla \cdot \mathbf{V} = 0, \qquad
\frac{\partial T}{\partial t} + \mathbf{V} \cdot \nabla T = \lambda_{\rho C_p} \nabla^2 T + H_{\rho C_p}
$$

- The box is 20 × 10 × 10 m, $y$ points up, and $Ra = 10^6$.
- The bottom is hot ($+\Delta T/2$) and the top is cold ($-\Delta T/2$). The side walls are insulating, and all walls are free-slip.
- `free_convection_3d_xpu_mpi_smooth.jl` also offers internal heating: `heating = :bottom | :internal | :mixed`, with the rate `Hstar`.
  In `:internal` mode the bottom is insulating and the run starts from the conductive steady state.

## Numerics

- **Stokes solver.** An accelerated pseudo-transient solver with a dynamically updated damping β. The pressure is updated
  with the Powell–Hestenes method (δ = 8η), and a diagonal Gershgorin preconditioner is used. The solver iterates until
  the residuals are below εtol = 1e-8.
- **Temperature.** First-order upwind advection (finite volumes) and explicit diffusion. The time step is the
  minimum of the advection limit and the diffusion limit.
- **Kernels.** All kernels are in [`src/kernels_3d.jl`](src/kernels_3d.jl) and shared by the 3D scripts. The inner
  iteration is fused into 4 kernels: `compute_τ!`, `compute_R!`, `update_D!` and `boundary_V!`.
- **Multi-GPU.** ImplicitGlobalGrid does the halo exchange. With `@hide_communication` the exchange of V overlaps with
  the update of the inner points (switch: `HIDE_COMM=true|false`).

## Quick start

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
USE_GPU=true julia --project=. free_convection_3d_xpu_mpi_smooth.jl      # final solver, 1 GPU, writes out/…/*.pvd
mpiexec -n 4 julia --project=. free_convection_3d_xpu_mpi_smooth.jl      # 4 processes (CPU unless USE_GPU=true)
python scripts/view_pvd.py free_convection_3d_xpu_mpi_smooth              # interactive viewer of the result
```

Without `USE_GPU=true` the CPU (Threads) backend is used. In PowerShell write `$env:USE_GPU="true"`. Local, viewer and
cluster (Daint, GH200) instructions are in [`doc/setup.md`](doc/setup.md).

## Repository layout

| Path | Content |
|---|---|
| `free_convection_2d_template.jl` | step 1: 2D CPU version |
| `free_convection_3d.jl` | step 2: 3D CPU version (plain Julia arrays) |
| `free_convection_3d_xpu.jl` | step 3: single xPU with ParallelStencil (benchmarks, tolerance study) |
| `free_convection_3d_xpu_mpi.jl` | step 4: first multi-xPU version (ImplicitGlobalGrid, white noise initial T) |
| `free_convection_3d_xpu_mpi_smooth.jl` | **final solver**: smooth initial noise independent of the decomposition, communication hiding, heating modes |
| `src/kernels_3d.jl` | shared ParallelStencil kernels, with docstrings ([rendered](doc/md/kernels_3d.md)) |
| `scripts/` | benchmarks (`benchmark_*.jl`, `weak_scaling_mpi.jl`), plots (`plot_*.jl`), tolerance study, Slurm scripts, `view_pvd.py` |
| `test/` | unit and end-to-end tests (see below) |
| `results/` | raw CSV data of all measurements in the docs |
| `doc/` | [setup](doc/setup.md), [performance](doc/performance.md), [solver tolerance](doc/tolerance.md), figures, and [rendered scripts](doc/md/) (Literate.jl) |
| `*.mp4` | animations of the mid-plane temperature: [2D](free_convection_2d.mp4), [3D CPU](free_convection_3d.mp4), [3D xPU](free_convection_3d_xpu.mp4) |

Simulation and benchmark output goes to `out/`, which is not tracked by git.

## Results

Details are in [`doc/performance.md`](doc/performance.md) and [`doc/tolerance.md`](doc/tolerance.md).

- **Single GPU.** T_eff saturates at about 950 GB/s on a GH200 and about 300 GB/s on an RTX 5070 Ti. Kernel fusion makes one
  inner iteration 1.4–1.5× faster.
- **Weak scaling.** With a local grid of 256³ per GPU, the parallel efficiency is 0.96 on 16 GPUs (4 nodes) with communication
  hiding, and 0.82 without it.
- **Solver tolerance.** Loosening εtol from 1e-8 to 1e-6 makes the run 2.4× faster with a relative T error of 2e-4.
  Float32 gives no gain at 64³.

![Weak scaling with and without communication hiding](doc/figures/weak_scaling_hide_comm.png)

## Tests

The tests run on the CPU and need no GPU. They run on every push and pull request
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

```bash
julia --project=test    -e 'using Pkg; Pkg.instantiate()'
julia --project=test/e2e -e 'using Pkg; Pkg.instantiate()'
julia --project=test -t 2 test/runtests.jl          # kernel unit tests
julia --project=test/e2e test/smoke_single.jl        # single xPU, 16³, 3 steps
julia --project=test/e2e test/smoke_mpi.jl           # MPI version on 1 process == single xPU
julia --project=test/e2e test/smoke_smooth.jl        # final solver: hide_comm on/off, heating modes, T boundary conditions
julia --project=test/e2e test/smoke_decomp.jl        # reference run on 1 process ...
julia --project=test/e2e -e 'using MPI; run(`$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project=test/e2e test/smoke_decomp.jl`)'   # ... == 2 processes
```

- **Kernel tests** ([`test/runtests.jl`](test/runtests.jl), [`test/kernels_extra.jl`](test/kernels_extra.jl)):
  - analytic solutions (linear velocity and pressure, linear and parabolic temperature, a single hot cell);
  - fused vs. unfused reference kernels;
  - parallel vs. sequential velocity BC, and the BC with MPI face flags;
  - the heat source, buoyancy, upwinding in all directions, and conservation.
- **End-to-end tests:** short runs of the scripts, including a check that 2 MPI processes reproduce a 1-process run of the
  same global grid to 1e-8.

The decomposition test found a missing T halo exchange between the advection and the diffusion step (fixed in
commit `3907276`). Multi-process physics runs made before that commit have a small error at the process interfaces. The
benchmark numbers are not affected, because they time only the Stokes iteration.

## License

[MIT](LICENSE)

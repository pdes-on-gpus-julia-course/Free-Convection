# Free convection on GPUs

[![CI](https://github.com/pdes-on-gpus-julia-course/Free-Convection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/Free-Convection/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://pdes-on-gpus-julia-course.github.io/Free-Convection/dev/)

Qiyu Lu and David Doebel · ETH Zürich, autumn 2026

<p align="center"><img src="doc/media/convection_band.gif" width="700" alt="Hot plumes rising over 1200 time steps"></p>
<p align="center"><em>Hot (red) and cold (blue) plumes, bands 0.11 < |T| < 0.19, over 1200 time steps on a 96 × 48 × 48 grid at Ra = 10⁶, rendered with scripts/view_pvd.py.</em></p>

This is our final project for the ETH Zürich course "Solving PDEs on GPUs". It simulates thermal convection in a
3D box heated from below, from within, or both, and runs on a CPU, on a single GPU and on several GPUs.

## What the code does

- Three heating modes, chosen with `HEATING`: `bottom` (hot bottom plate), `internal` (uniform heat source, insulated bottom) and `mixed` (both).
- The solver grew step by step, from the 2D course template to a 3D CPU version, a single-device CPU/GPU version and the multi-GPU MPI version. All four are kept in the repository.
- A study of how the solver tolerance affects cost and accuracy.

<p align="center"><img src="doc/media/heating_modes.gif" width="900" alt="Bottom, internal and mixed heating side by side"></p>
<p align="center"><em>The three heating modes over 1200 time steps from the same initial perturbation (96 × 48 × 48 grid, Ra = 10⁶,
H* = 2 for internal and 15 for mixed heating). With internal heating the bottom is insulating, so the flow is
driven by cold sheets sinking from the top.</em></p>

## Project structure

| Folder | Content |
|---|---|
| `src/` | The solvers. `solver_mpi.jl` is the final multi-GPU solver. `kernels_3d.jl` holds the ParallelStencil kernels shared by all 3D solvers, and `numerics.jl` the time step and damping helpers. `solver_xpu.jl` (single device) and `solver_mpi_baseline.jl` (first MPI version) are the earlier stages. |
| `examples/` | Scripts to run: `run_convection.jl` (main entry point), `validation.jl` (long single-GPU run with heat-flux diagnostics), and the plain-array versions we started from, `free_convection_2d.jl` and `free_convection_3d_cpu.jl`. |
| `benchmark/` | Single-GPU grid sweep, kernel fusion, solver tolerance and weak-scaling measurements. |
| `scripts/` | Plotting (`plotting/plot_all.jl` rebuilds the performance figures from the CSVs, `plotting/plot_plumes.py` a still image of the final 3D field), Slurm jobs for Daint, and an interactive 3D viewer (`view_pvd.py`). |
| `results/` | Raw CSV data behind all figures, and the final temperature fields of the 300-step validation run and a 1200-step run. |
| `test/` | Kernel unit tests against analytic solutions and end-to-end runs, including the 1-rank vs. 2-rank comparison. |
| `doc/` | Reports and annotated source code (see below). |
| `docs/` | Builds the [documentation website](https://pdes-on-gpus-julia-course.github.io/Free-Convection/dev/) from this README, `doc/` and `doc/md/`. |

The documentation is split into a few short reports:

- [doc/model.md](doc/model.md): equations, boundary conditions and what happens in one time step
- [doc/performance.md](doc/performance.md): single-GPU throughput, kernel fusion and weak scaling
- [doc/tolerance.md](doc/tolerance.md): accuracy and cost of looser solver tolerances
- [doc/validation.md](doc/validation.md): the 300-step run and the physical checks
- [doc/setup.md](doc/setup.md): installation, all run options, Daint, tests

To read the code, start with `examples/run_convection.jl`, then `src/solver_mpi.jl` and `src/kernels_3d.jl`.
Rendered versions with docstrings (made with Literate.jl) are in [doc/md/](doc/md/).

## Physics and numerics

The fluid is isoviscous and Boussinesq with infinite Prandtl number, so at each time step the velocity follows
instantaneously from the current temperature:

$$
\nabla \cdot \tau - \nabla P + \rho g \alpha \, T \, \mathbf{e}_y = 0, \qquad \nabla \cdot \mathbf{V} = 0, \qquad
\frac{\partial T}{\partial t} + \nabla \cdot (T\mathbf{V}) = \kappa \nabla^2 T + H
$$

The box is 20 × 10 × 10 m with $Ra = 10^6$. The bottom is hot, the top cold, the side walls insulating and all walls
free-slip. With internal heating the bottom is insulating instead of hot.

<p align="center"><img src="doc/media/convection_slices.gif" width="600" alt="Temperature on three orthogonal slices over 1200 time steps"></p>

- **Stokes solver:** accelerated pseudo-transient iterations with a dynamically adapted damping factor, a diagonal
  (Gershgorin) preconditioner and Powell–Hestenes pressure updates, iterated to a tolerance of 10⁻⁸.
- **Temperature:** first-order upwind advection and explicit diffusion on a staggered grid. The time step is the
  smaller of the advective and diffusive limits.
- **Kernels:** the inner iteration is fused into four kernels, which avoids writing and rereading several full 3D arrays.
- **Multi-GPU:** ImplicitGlobalGrid handles the domain decomposition. With `@hide_communication` the velocity
  halo exchange overlaps with the update of the interior (`HIDE_COMM=true|false`).

## Running the code

Use Julia 1.12 from the repository root. A short CPU run needs no GPU:

```bash
julia --project=test/e2e -e 'using Pkg; Pkg.instantiate()'
julia --project=test/e2e -t 2 examples/run_convection.jl
```

On one NVIDIA GPU, with four MPI processes, and on Daint with one GPU per rank:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
USE_GPU=true NX=96 NY=48 NZ=48 NT=300 julia --project=. examples/run_convection.jl
mpiexec -n 4 julia --project=. examples/run_convection.jl
USE_GPU=true NT=30 sbatch --nodes=1 --ntasks-per-node=4 scripts/slurm/sbatch_mpi_gpu.sh examples/run_convection.jl
```

Output is written as ParaView files under `out/`, which can also be opened with `python scripts/view_pvd.py`.
Grid sizes are per rank. The solver expects each rank to see exactly one GPU, as on Daint. All options are
described in `doc/setup.md`.

## Results

### Performance

<p align="center">
<img src="doc/figures/scaling_T_eff.png" width="400" alt="Effective memory throughput against grid size">
<img src="doc/figures/weak_scaling_hide_comm.png" width="440" alt="Weak-scaling efficiency on up to 16 GPUs">
</p>

- On one GH200 the Stokes iteration reaches about 950 GB/s of effective memory throughput.
  Fusing the inner iteration into four kernels made it 1.4–1.5× faster.
- With 256³ cells per GPU on Daint, the weak-scaling efficiency on 16 GPUs is 0.96 when the halo exchange
  overlaps with computation, and 0.82 without overlap.

These numbers were measured before the final fixes to the time step, the insulating boundaries and the damping
update, so a new measurement may give slightly different iteration counts and timings. Details: `doc/performance.md`.

### Validation

A 300-step bottom-heated run on a 96 × 48 × 48 grid converged every Stokes solve below 10⁻⁸, kept the diffusive
flux through the insulating walls at zero, and ended with a Nusselt number of 15.2, still evolving.
Details: `doc/validation.md`.

### Solver tolerance

On a 64³ grid over 300 steps, compared with a run at the default tolerance of 10⁻⁸:

| tolerance | iterations / step | speed-up | relative temperature difference |
|---|---|---|---|
| 10⁻⁸ | 3984 | 1.0× | reference |
| 10⁻⁶ | 1674 | 2.4× | 1.8 × 10⁻⁴ |
| 10⁻⁴ | 438 | 9.5× | 1.1 × 10⁻² |

Each decade of tolerance changes the temperature by about one decade, so 10⁻⁶ is a reasonable choice for
exploratory runs. Details: `doc/tolerance.md`.

## Tests

The CPU tests check the kernels against analytic solutions and fused against unfused versions, and run short
simulations, including a check that two MPI processes reproduce a one-process run of the same global grid.
This test found a missing temperature halo exchange between advection and diffusion, which we fixed.
CI runs the tests on every push. The commands are listed in `doc/setup.md`. A separate GPU test
(`test/smoke_gpu.jl`) compares a CUDA run against the same reference solution.

## References

- The project started from the 2D free-convection template of the [course](https://pde-on-gpu.vaw.ethz.ch/).
- [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl), [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl)
  and [MPI.jl](https://github.com/JuliaParallel/MPI.jl).

## Use of AI tools

The 2D starting code is based on the course templates. Claude (Opus 5.5) wrote the Python viewer
(`scripts/view_pvd.py`) and the benchmark scripts (`benchmark/`), helped write some of the unit tests, helped with debugging and suggested many improvements to the code. OpenAI Codex (GPT 6.3 Astra) helped write many of the unit tests, helped with debugging and reviewed the
code in the final phase. We used AI for parts of the documentation, the plotting scripts and the CI setup, and as a tutor for Julia and Daint questions.

## License

[MIT](LICENSE)

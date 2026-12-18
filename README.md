# Free convection on GPUs

[![CI](https://github.com/pdes-on-gpus-julia-course/Free-Convection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/Free-Convection/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://pdes-on-gpus-julia-course.github.io/Free-Convection/dev/)

Qiyu Lu and David Doebel · ETH Zürich, autumn 2026

This is the final project in the ETH course PDEs on GPUs. The aim was to model the thermal convection in a box of 20 × 10 × 10 m on CPUs, GPUs and GPU clusters described by an incompressible Stokes equation coupled to the thermal advection-diffusion equation. This problem is inspired by the buoyancy-driven convection processes that happen in the mantle of the earth. 

<p align="center"><img src="doc/media/convection_band.gif" width="700" alt="Hot plumes rising over 1200 time steps"></p>
<p align="center"><em>Visualization of the simulated thermal plumes in a bottom-heated rectangular box with insulating, free-slip side walls, over 1200 time steps on a 96 × 48 × 48 grid at $Ra = 10^6$. The bands show the temperature anomaly $T$ from the mean, in units of $\Delta T$: between 0.11 and 0.19 in red and between −0.19 and −0.11 in blue. </em></p>

## Overview 
**Simulated problem**: Thermal convection of a highly viscous Boussinesq fluid at a very large Prandtl number (essentially infinite) in a 3D box with insulating, free-slip side walls. The heat source sits either at the bottom plate, uniformly within the box or both, with $Ra = 10^6$. 

**Heating modes**: The code supports three heating modes that can be set by environment variables. Besides the bottom heating of the assignment, internal and mixed heating were added, since the Earth's mantle is to a large part heated from within by radioactive decay and the slow cooling of the planet.
* `bottom`: a hot bottom plate at temperature anomaly $+\Delta T/2$ 
* `internal`: models a uniform heat source $H = H^{\star} \kappa \Delta T / l_y^2$ and insulating bottom
* `mixed`: both 

The environment variable can be set by `HEATING=bottom` (replace with your preferred heating mode) and `HSTAR=2` which is only used for `mixed` and `internal`.
So to run the simulation run for example: 
```bash 
HEATING=internal HSTAR=2 julia --project=. examples/run_convection.jl
```

**Hardware support**: The simulation can be run on a CPU, on one GPU and on many GPUs with message passing via MPI. This was tested on an RTX 5070 Ti, an RTX 3090 and the GH200 GPUs of Daint/Alps. 

## Project structure

| Folder | Content |
|---|---|
| `src/` | The solvers: `solver_mpi.jl` is the final multi-GPU solver, `kernels_3d.jl` holds the ParallelStencil kernels shared by all 3D solvers and `numerics.jl` the time step and damping helpers, while `solver_xpu.jl` (single device) and `solver_mpi_baseline.jl` (first MPI version) are the earlier stages. |
| `examples/` | `run_convection.jl` (main entry point), `validation.jl` (long run with heat-flux diagnostics), `verify_rayleigh_taylor.jl`, `verify_blankenbach.jl` (the two benchmarks) and `verify_onset.jl` (onset of convection), and the plain-array versions the project started from, `free_convection_2d.jl` and `free_convection_3d_cpu.jl`. |
| `benchmark/` | Single-GPU grid sweep, kernel fusion, solver tolerance and weak-scaling measurements. |
| `scripts/` | Plotting scripts, Slurm jobs for Daint and an interactive 3D viewer (`view_pvd.py`). |
| `results/` | Raw CSV data behind all figures. |
| `test/` | Kernel unit tests and end-to-end runs. |
| `doc/` | Detailed reports, figures and the source code rendered with Literate.jl (`doc/md/`). |
| `docs/` | Builds the [documentation website](https://pdes-on-gpus-julia-course.github.io/Free-Convection/dev/) from this README and `doc/`. |

The details are split into short reports, [doc/model.md](doc/model.md), [doc/performance.md](doc/performance.md), [doc/tolerance.md](doc/tolerance.md), [doc/validation.md](doc/validation.md) and [doc/setup.md](doc/setup.md), and the code is best read starting from `examples/run_convection.jl`, then `src/solver_mpi.jl` and `src/kernels_3d.jl`.

## Model 
**Computational domain**: A rectangular box of dimensions $20\times10\times10\,\mathrm{m}$, gravity along $-y$, which extends the 2D box of the assignment ($l_x\times l_y = 20\times10$) by a third direction $l_z = 10\,\mathrm{m}$, so that the hot and cold material can rise and sink as 3D plumes and sheets instead of the 2D rolls.

**Governing equations**: Starting from the Navier–Stokes equations, the Prandtl number $\mathrm{Pr} = \eta/(\rho_0\kappa)$, can be introduced, which quantifies how fast momentum diffuses in the fluid compared to heat, and which multiplies the whole inertia term as $1/\mathrm{Pr}$. For the Earth's mantle $\mathrm{Pr}\approx 10^{23}$, so momentum diffusion is practically instant and the inertia term can be dropped entirely, which leaves the Stokes equation, an instantaneous force balance between buoyancy, pressure and viscous stress without any time derivative: velocity and pressure have no memory and follow the current temperature field at every moment, and the heat equation is the only time-dependent part of the system. The Rayleigh number $\mathrm{Ra} = \rho_0 g\alpha\,\Delta T\,l_y^3/(\eta\kappa)$ quantifies the ratio between the buoyancy driving the flow and the viscous friction and heat diffusion damping it. Above a critical value, $\mathrm{Ra}_c \approx 657$ for an infinite layer with free-slip walls and about 761 in the simulated $20\times10\times10$ box, convection sets in, and at the simulated $\mathrm{Ra} = 10^6$ the flow forms thin boundary layers that shed hot and cold plumes. Numerically, the missing time derivative means that every time step needs a full steady Stokes solve, which is why the solver has an inner pseudo-transient iteration nested inside the physical time loop.

$$
\nabla\cdot\boldsymbol\tau - \nabla P + \rho_0 g\alpha\, T\, \mathbf e_y = 0, \qquad \nabla\cdot\mathbf v = 0, \qquad \boldsymbol\tau = 2\eta\,\dot{\boldsymbol\varepsilon}, \qquad \dot\varepsilon_{ij} = \frac{1}{2}\left(\frac{\partial v_i}{\partial x_j} + \frac{\partial v_j}{\partial x_i}\right)
$$

$$
\frac{\partial T}{\partial t} + \nabla\cdot(T\mathbf v) = \kappa\nabla^2 T + H
$$

where $\nabla\cdot(T\mathbf v)$ equals the advective form $\mathbf v\cdot\nabla T$ of the assignment since $\nabla\cdot\mathbf v = 0$, but conserves heat exactly when discretised with fluxes on the cell faces. $H$ is only nonzero for `internal` and `mixed` heating.

**Boundary and initial conditions**: All walls are free slip, the side walls are insulating and the top is held at $-\Delta T/2$, while the bottom is held at $+\Delta T/2$ for `bottom` and `mixed` heating and is insulating for `internal` heating. Instead of the uniformly random initial temperature of the assignment, the simulation starts from a sum of 64 smooth plane waves with fixed random seeds, evaluated in global coordinates, so that the initial field is the same no matter how the domain is split over MPI ranks, which makes it possible to test that a run on several GPUs reproduces the single GPU run exactly.

**Default Physical quantities**: 
 The default quantities used in the simulation below:

| Symbol | Meaning | Value |
|---|---|---|
| $l_x, l_y, l_z$ | domain size [m] | 20, 10, 10 |
| $\rho_0 g\alpha$ | buoyancy coefficient | 1 |
| $\Delta T$ | temperature difference bottom-top | 1 |
| $\eta$ | viscosity | 1 |
| $Ra$ | Rayleigh number | $10^6$ |
| $\kappa$ | thermal diffusivity | $10^{-3}$ |
| $H^\star$ | dimensionless internal heating rate | 2 (`internal`, `mixed`), 0 (`bottom`) |
| $\delta$ | Powell-Hestenes penalty parameter | $8\eta$ |

## Numerical method

**Grid**: The equations are discretised with finite differences on a staggered grid, where pressure and temperature live at the cell centres and each velocity component on the cell faces normal to its direction, so that the divergence of the velocity and the pressure gradient are computed from direct neighbours without any interpolation, and the advective heat fluxes naturally sit where the velocities are.

**Stokes solver**: Since the Stokes equation has no time derivative, it is solved at every time step for the current temperature with accelerated pseudo-transient iterations, where a damped pseudo-time is introduced only to iterate towards the steady solution and, as in the 2D course template, a search direction with a damping factor turns the plain pseudo-transient iteration, whose error spreads like diffusion and needs a number of iterations growing with the square of the cells per direction, into a damped wave that needs only a number growing linearly (lecture 3 of the course; Frankel 1950; Räss et al. 2022), which matches the measured counts of 3216 iterations per step at $32^3$ and 14464 at $256^3$, a factor of 4.5 for 8 times more cells per direction, the damping factor is adapted every 10 iterations from global dot products of the search direction and the change of the preconditioned residual and a diagonal (Gershgorin) preconditioner scales the update of each velocity component by its local stiffness, until both the momentum residual and the divergence drop below $10^{-8}$. The incompressibility is enforced with Powell–Hestenes iterations, where the pressure $P = P_0 - \delta\,\nabla\cdot\mathbf v$ penalises any divergence of the velocity, and the penalty parameter $\delta$ is a trade-off: a larger $\delta$ removes the divergence faster per iteration but makes the inner velocity solve stiffer, so each solve needs more iterations. After testing several values, $\delta = 8\eta$ is used instead of the $10\eta$ suggested in the assignment, since it gave the shortest total solve time.

**Heat transport**: With the new velocity the temperature is first advected with first-order upwind fluxes on the cell faces, where the sign of the face velocity decides from which cell the temperature is taken, and then diffused explicitly together with the internal heat source, with a time step limited by both processes,

$$
\Delta t = \min\left(\frac{0.9}{\max|v_x|/\Delta x + \max|v_y|/\Delta y + \max|v_z|/\Delta z},\ \frac{\min(\Delta x,\Delta y,\Delta z)^2}{6.1\,\kappa}\right).
$$

The advective limit adds the rates of all three directions since the upwind update is unsplit, with a safety factor of 0.9, and the diffusive limit is the stability limit $\Delta x^2/(6\kappa)$ of explicit diffusion in 3D with a small margin.

**GPU kernels**: Since the inner iteration is limited by memory traffic and not by arithmetic, it was fused from six into four kernels, which compute the strain rates directly inside the stress kernel and update the velocity together with the search direction instead of writing and reading back full 3D arrays in between, which made the iteration 1.4–1.5× faster.

**Multi-GPU**: The domain is split over the GPUs with ImplicitGlobalGrid, one MPI rank per GPU, and after every update the halo cells at the boundaries between neighbouring GPUs are exchanged, where for the velocity the outer layers are computed first and their exchange is hidden behind the computation of the interior with `@hide_communication`, so that the GPUs barely wait for the network.

## Results

**Heating modes**: The three heating modes evolve from the same initial field over 1200 time steps on a 96 × 48 × 48 grid at $\mathrm{Ra} = 10^6$, with $H^\star = 2$ for internal and $H^\star = 15$ for mixed heating. With bottom heating hot plumes rise from the bottom boundary layer and cold ones sink from the top, while with internal heating the bottom is insulating and the flow is driven only by cold sheets sinking from the top, and mixed heating combines both.

<p align="center"><img src="doc/media/heating_modes.gif" width="900" alt="Bottom, internal and mixed heating side by side"></p>
<p align="center"><em>Visualization of the three heating modes side by side, bottom, internal and mixed heating from left to right, starting from the same initial field and animated over 1200 time steps on a 96 × 48 × 48 grid at $Ra = 10^6$, with $H^\star = 2$ for internal and $H^\star = 15$ for mixed heating.</em></p>

**Verification**: The two benchmarks of the assignment are two-dimensional, so they were run with the full 3D solver on a single rank in a thin box of 6 cells in $z$ with free-slip and insulating $z$ faces and an initial temperature that does not depend on $z$. This is not an approximation but exact, since a 2D solution extended unchanged along $z$ with $v_z = 0$ makes every $z$ derivative vanish and satisfies all boundary conditions on the $z$ faces, so it also solves the 3D equations, and because the Stokes problem is linear with a unique solution and the heat equation then never creates any $z$ gradient, the flow stays two-dimensional for all time, which holds in the discrete code as well, where every $z$ stencil sees identical values in neighbouring layers. Perturbations that vary in $z$ could only come from round-off and are strongly damped in a box only 6 cells deep, and the parts of the code that act in $z$ are tested separately by the kernel tests against analytic 3D solutions and by the comparison of a 3D run on one and two MPI ranks.

For the Rayleigh–Taylor instability the growth rate $s = \max|v_y|/A$ after a single Stokes solve follows the linear theory over the whole range $kh = 0.25$–$8$, with a relative error of 0.5–4.5 % at $h/\Delta y = 64$ that decreases roughly linearly with the cell size, which most likely comes from the interface being represented by cell-averaged temperatures, so that its position is only resolved to $O(\Delta y)$, but this was not investigated further. For the steady-state benchmark of Blankenbach et al. (1989, case 1a) the Nusselt number and the rms velocity converge towards the reference values $\mathrm{Nu} = 4.8844$ and $v_{rms} = 42.865$ with resolution, down to −0.75 % and −4.3 % on a 64 × 64 grid, where the rms velocity converges at about first order as expected from the upwind advection and the temperature boundary values imposed at the first cell centres, and the Nusselt number even faster.

<p align="center"><img src="doc/figures/verification_rayleigh_taylor.png" width="800" alt="Rayleigh-Taylor growth rate against kh and its error against resolution"></p>
<p align="center"><em>Rayleigh–Taylor growth rate after a single Stokes solve, scaled by $\rho_0 g\alpha\Delta T h/(4\eta)$, against the wavenumber $kh$ for three resolutions compared with linear theory (left), and the relative error against the number of cells per layer for three wavenumbers, with a first-order reference line (right).</em></p>

<p align="center"><img src="doc/figures/verification_blankenbach.png" width="800" alt="Blankenbach case 1a time series and error against resolution"></p>
<p align="center"><em>Blankenbach case 1a at $Ra = 10^4$, the Nusselt number and the rms velocity over time on the 64 × 64 grid settling to steady values, with the benchmark values dashed (left), and their relative error against resolution for 32, 48 and 64 cells, with a first-order reference line (right).</em></p>

Beyond the two benchmarks of the assignment, the onset of convection was measured in a 2:1 free-slip box, starting from the conductive profile plus the single-roll perturbation of the Blankenbach initial condition with a small amplitude of $10^{-3}$. This perturbation dies out when viscous friction and heat diffusion win over buoyancy and grows into convection when buoyancy wins, so that the onset $\mathrm{Ra}_c$ is the Rayleigh number at which its growth rate, measured from $v_{rms}$ over several runs, changes sign. The linear stability analysis for free-slip plates (Rayleigh 1916; Christensen 2006, Lecture 3) gives $\mathrm{Ra}_c(k) = (k^2+\pi^2)^3/k^2$ for a roll of horizontal wavenumber $k$, one factor of $(k^2+\pi^2)$ for heat diffusion and two for viscous friction against $k^2$ for the buoyancy driven by horizontal temperature differences, with the minimum $27\pi^4/4 \approx 657.5$ for an infinite layer and $125\pi^4/16 \approx 761.0$ for the roll at $k = \pi/2$ that fills this box. The measured onset approaches it from above at first order, from 863 (+13.4 %) with 32 cells over the height to 792 (+4.1 %) with 96 cells.

<p align="center"><img src="doc/figures/verification_onset.png" width="800" alt="Growth rate against Ra and error of the measured onset against resolution"></p>
<p align="center"><em>Onset of convection in a 2:1 free-slip box, the growth rate of a small single-roll perturbation against $Ra$ for four resolutions, with the theoretical onset $Ra_c \approx 761$ dashed (left), and the relative error of the measured onset against the number of cells over the height, with a first-order reference line (right).</em></p>

**Validation run**: A 300-step bottom-heated run on a 96 × 48 × 48 grid converged every Stokes solve below $10^{-8}$, kept the heat flux through the insulating walls at zero and ended with a Nusselt number of 15.2, which is still evolving since the flow has not reached a statistically steady state.

**Performance**: On a single GH200 the Stokes iteration reaches an effective memory throughput of about 950 GB/s and about 300 GB/s on an RTX 5070 Ti, which is 33 % of the peak memory throughput $T_\mathrm{peak} = 2897$ GB/s measured with a 3D memory-copy kernel on the same GPU, since $T_\mathrm{eff}$ only counts the minimal traffic of 14 values per cell and iteration, while the fused kernels actually read and write about 38 values per cell, including the stored stresses and residuals, so the real traffic of about 2.6 TB/s is around 90 % of the peak and the solver is close to the memory limit. With 256³ cells per GPU on Daint the weak-scaling efficiency on 16 GPUs stays at 0.96 when the halo exchange is hidden behind the interior computation, compared with 0.82 without hiding. These measurements were taken before the final fixes to the time step, the insulating boundaries and the damping update, so new runs can give slightly different iteration counts and timings.

<p align="center"><img src="doc/figures/scaling_T_eff.png" width="400" alt="Effective memory throughput against grid size"> <img src="doc/figures/weak_scaling_hide_comm.png" width="440" alt="Weak-scaling efficiency on up to 16 GPUs"></p>
<p align="center"><em>Effective memory throughput $T_\mathrm{eff}$ of one Stokes iteration against the grid size on a GH200 and an RTX 5070 Ti, levelling off at large grids (left), and the weak-scaling efficiency on 1 to 16 GH200 GPUs with 256³ cells each, with and without hiding the halo exchange (right).</em></p>

**Solver tolerance**: On a 64³ grid over 300 steps, compared with a run at the default tolerance of $10^{-8}$, each decade of tolerance changes the temperature by about one decade, so $10^{-6}$ is a reasonable choice for exploratory runs, while Float32 brings no speed-up, because on a $64^3$ grid the GH200 is still far from its memory limit ($T_\mathrm{eff} \approx 430$ GB/s instead of 950 GB/s at $256^3$), so the iteration time is set by kernel launches and latency rather than by the number of bytes and stays the same, and below a tolerance of $10^{-4}$ the round-off of Float32 makes the solver need many more iterations.

| tolerance | iterations / step | speed-up | relative temperature difference |
|---|---|---|---|
| $10^{-8}$ | 3984 | 1.0× | reference |
| $10^{-6}$ | 1674 | 2.4× | $1.8\times10^{-4}$ |
| $10^{-4}$ | 438 | 9.5× | $1.1\times10^{-2}$ |

## Limitations and outlook

The temperature is advected with the first-order upwind scheme used in the course and the plate temperatures are imposed on the first and last cell centres, which limits the verifications to first-order convergence. A higher-order advection scheme, which the course did not cover, would be a natural next step for accuracy, and since the solver is memory-bound, its extra arithmetic would be nearly free on the GPU, while the wider stencil would need halos two cells wide. The viscosity is constant, while in the mantle it depends strongly on temperature, which is the most important missing piece of physics, and the heat flux through the core–mantle boundary is not uniform in reality, which could be added as a non-uniform bottom boundary condition. The performance measurements were taken before the final solver fixes and only weak scaling was measured, so new measurements with the final solver and a strong-scaling study would complete the picture.

## Running the code

The code needs Julia 1.12 or newer and is run from the repository root, where a short run on the CPU works without any GPU in the lightweight `test/e2e` environment, which writes three steps on a $40^3$ grid as ParaView files to `out/`:

```bash
julia --project=test/e2e -e 'using Pkg; Pkg.instantiate()'
julia --project=test/e2e -t 2 examples/run_convection.jl
```

On one NVIDIA GPU, with four MPI processes and on Daint with one GPU per rank, the main environment is used and the grid size, number of steps and heating mode are set with environment variables:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
USE_GPU=true NX=96 NY=48 NZ=48 NT=300 julia --project=. examples/run_convection.jl
mpiexec -n 4 julia --project=. examples/run_convection.jl
USE_GPU=true NT=30 sbatch --nodes=1 --ntasks-per-node=4 scripts/slurm/sbatch_mpi_gpu.sh examples/run_convection.jl
```

The grid sizes are given per rank and each rank expects to see exactly one GPU, as on Daint. The results can be opened in ParaView or with `python scripts/view_pvd.py`, and all options, the verification runs and the benchmark commands are described in [doc/setup.md](doc/setup.md) and [results/README.md](results/README.md).

## Tests

The tests are built in three layers. First every kernel is tested on a small CPU grid of 11 × 9 × 8 cells, with all three sizes different so that mixed-up indices show, against inputs whose discrete result is known exactly. A linear velocity field has to give the exact divergence, stresses and a residual that reduces to the pressure gradient and the buoyancy, a temperature step moved by a uniform velocity may only change the first downstream cell by exactly $u\,\Delta t/\Delta x$ in every direction, and linear temperature profiles, the conductive parabola of internal heating and fields without velocity must not change, while the fused kernels have to reproduce the original unfused ones to $10^{-13}$. Then short end-to-end runs check the whole solver, where every Stokes solve has to converge, the heat flux through the insulating walls has to be exactly zero, the temperature has to stay between the boundary values, pure conduction has to give $\mathrm{Nu} = 1$ and communication hiding must not change the result, and a run on two MPI processes has to reproduce a single-process run of the same global grid to $10^{-8}$, which found a missing temperature halo exchange between advection and diffusion that was then fixed. Finally a run on a CUDA GPU has to match a stored CPU reference solution, which shows that the GPU computes the same numbers. The CPU tests run on GitHub Actions on every push and pull request, which also checks that the rendered source pages in `doc/md/` are up to date, while the GPU test is run by hand. Details: [doc/validation.md](doc/validation.md), commands: [doc/setup.md](doc/setup.md).

## Use of AI

The 2D version was written by hand from the course template, with AI used to fix bugs, after working through the formulas first. The 3D extension of the solver was also written by hand, with AI used to fill in the repetitive $z$ components passage by passage once the pattern was set. The kernel fusion grew out of discussions with AI, and its boilerplate was written with AI once the mechanics were understood, then checked against the unfused kernels. Claude (Opus 5.5) wrote the Python viewer (`scripts/view_pvd.py`), the benchmark scripts (`benchmark/`), the verification scripts (`examples/verify_*.jl`, including the onset measurement) and the math conversion for the documentation website (`docs/make.jl`), helped write some of the unit tests and helped with debugging, and OpenAI Codex (GPT 6.3 Astra) helped write many of the unit tests, helped with debugging and reviewed the code in the final phase. AI was also used for the plotting scripts, the CI setup and as a tutor for Julia and Daint questions.

The first paragraphs of this README were written by hand, and the rest was drafted with Claude section by section, following their style. The content, structure and emphasis were decided by us, and every paragraph was reviewed against the code and the results and edited until it matched our understanding.

## References

- Rayleigh, Lord (1916). On convection currents in a horizontal layer of fluid, when the higher temperature is on the under side. *Phil. Mag.* 32, 529–546. [doi:10.1080/14786441608635602](https://doi.org/10.1080/14786441608635602)
- Frankel, S. P. (1950). Convergence rates of iterative treatments of partial differential equations. *Math. Tables Aids Comput.* 4, 65–75. [doi:10.1090/S0025-5718-1950-0046149-3](https://doi.org/10.1090/S0025-5718-1950-0046149-3)
- Räss, L., Utkin, I., Duretz, T., Omlin, S. and Podladchikov, Y. Y. (2022). Assessing the robustness and scalability of the accelerated pseudo-transient method. *Geosci. Model Dev.* 15, 5757–5786. [doi:10.5194/gmd-15-5757-2022](https://doi.org/10.5194/gmd-15-5757-2022)
- Christensen, U. (2006). *Fluid dynamics of Earth and planetary interiors*, lecture notes, Kyoto, Lecture 3 (linear stability analysis).
- Blankenbach, B. et al. (1989). A benchmark comparison for mantle convection codes. *Geophys. J. Int.* 98, 23–38.
- Turcotte, D. L. and Schubert, G. *Geodynamics*, chapter 6.
- The course [Solving PDEs in parallel on GPUs](https://pde-on-gpu.vaw.ethz.ch/) and its 2D free-convection template.
- [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl), [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) and [MPI.jl](https://github.com/JuliaParallel/MPI.jl).

## License

[MIT](LICENSE)

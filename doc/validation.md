# Validation

## A 300-step run

We ran 300 time steps of the bottom-heated case on a 96 × 48 × 48 grid at $Ra = 10^6$ on one RTX 5070 Ti.
The data are in `results/validation/`.

![Temperature at z = 0 and the evolution of heat flux and speed](figures/validation.png)

| Quantity | Value |
|---|---:|
| Physical time after 300 steps | 131 |
| Nusselt number at the end | 15.2 |
| Momentum residual and divergence | below 10⁻⁸ in every solve |
| Diffusive flux through the insulating walls | 0 |
| Failed Stokes solves | 0 of 300 |

The Nusselt number is the mean conductive flux through the top and bottom plates divided by the conductive flux
$\kappa\Delta T/H$. It starts high because the plate temperatures are imposed on a smooth initial field, then
stays between 15 and 17. The flow is still evolving after 300 steps, so this is not a steady-state value.
The Nu ≈ 16.3 in the [tolerance study](tolerance.md) comes from a different run with the single-device solver.

## Verification against the project benchmarks

The project description asks for two checks against known answers. Both scripts run on one rank and use a
thin box (6 cells in z, free slip on the z faces), so the flow is two-dimensional.

### Rayleigh–Taylor growth rate

A light layer (T = +ΔT/2) lies under a heavy one (T = −ΔT/2), each of thickness h = l_y/2, with the interface
$y = A \cos(2\pi x/\lambda)$, $A = 10^{-3} l_y$ and $\lambda = l_x$. Since A is smaller than a cell, the cells cut by
the interface get the volume fraction f below it, T = ΔT(f − 1/2). After the first Stokes solve the growth rate
$s = \max|v_y|/A$ is compared with linear theory for two layers between free-slip walls,

$$
s = \frac{\rho_0 g \alpha \Delta T h}{4\eta} \, \frac{\tanh(kh) - kh \, \mathrm{sech}^2(kh)}{kh}, \qquad k = \frac{2\pi}{\lambda}.
$$

![Growth rate against kh, and the error against resolution](figures/verification_rayleigh_taylor.png)

The growth rates follow the dispersion curve from kh = 0.25 to 8. The error halves with every doubling of the
resolution; at h/Δy = 64 it is between 0.5 % (near the fastest mode) and 4.5 % (shortest wave, 50 cells per wavelength).

### Blankenbach et al. (1989), case 1a

Square box, free slip everywhere, Ra = 10⁴, started from the conductive profile plus a small single-roll
perturbation and run to t = 0.3 l_y²/κ, where Nu and v_rms no longer change.

![Nu and v_rms against time, and the error against resolution](figures/verification_blankenbach.png)

| Grid | Nu (benchmark 4.8844) | v_rms l_y/κ (benchmark 42.865) |
|---|---:|---:|
| 32² | 4.614 (−5.5 %) | 39.44 (−8.0 %) |
| 48² | 4.785 (−2.0 %) | 40.47 (−5.6 %) |
| 64² | 4.848 (−0.75 %) | 41.03 (−4.3 %) |

Both quantities approach the benchmark values. The temperatures ±ΔT/2 are imposed on the first and last cell
centres rather than on the walls, which leaves a first-order error, most visible in v_rms.
The 32² run used an RTX 3090, the 48² and 64² runs one GH200 each on Daint.

### Onset of convection

Not part of the assignment: in a 2:1 box with free slip everywhere, the conductive profile plus the single-roll perturbation of the Blankenbach initial condition (amplitude $10^{-3}$) is run for $0.08\,l_y^2/\kappa$ at several Rayleigh numbers, the growth rate $\sigma$ is the slope of $\log v_{rms}$ over the second half of each run, and $\mathrm{Ra}_c$ is where $\sigma$ changes sign, interpolated linearly between neighbouring runs. Linear stability theory for free-slip plates gives $\mathrm{Ra}_c = (k^2+\pi^2)^3/k^2$ (Rayleigh 1916; Christensen 2006, Lecture 3), i.e. $125\pi^4/16 \approx 761.0$ for the roll at $k = \pi/2$ that fills this box.

![Growth rate against Ra and error of the measured onset against resolution](figures/verification_onset.png)

| Cells over the height | $\mathrm{Ra}_c$ | Error |
|---:|---:|---:|
| 32 | 863.2 | +13.4 % |
| 48 | 826.0 | +8.5 % |
| 64 | 808.6 | +6.3 % |
| 96 | 792.0 | +4.1 % |

Each resolution ran on one GH200 on Daint in 4 to 10 minutes.

## Tests

The tests are built in three layers: single kernels against inputs whose discrete result is known exactly, short end-to-end runs of the whole solver, and a GPU run against a stored CPU reference. Layers 1 and 2 run on GitHub Actions on every push and pull request; the GPU test is run by hand.

### Kernels ([test/runtests.jl](../test/runtests.jl), [test/kernels_extra.jl](../test/kernels_extra.jl))

All kernel tests use an 11 × 9 × 8 grid, with three different sizes so that swapped indices show up.

| Test | Input | Must hold |
|---|---|---|
| Stresses and residual | linear velocity $v_x = ax + sy$, $v_y = by$, $v_z = cz$, linear $P_0$ | $\nabla\cdot\mathbf v = a+b+c$, $P = P_0 - \delta(a+b+c)$, $\tau_{xx} = 2\eta a$ etc., $\tau_{xy} = \eta s$, $\tau_{xz} = \tau_{yz} = 0$; the residual reduces to $-\partial P/\partial x$ and $\rho g\alpha T$ |
| Buoyancy | random $T$, no flow | $R_y$ equals $\rho g\alpha$ times $T$ averaged to the $y$ faces |
| Fused stress kernel | random velocity and pressure | equals the old strain-rate + stress kernels to $10^{-13}$ |
| Fused velocity update | random fields | equals the old preconditioner + search direction + velocity update to $10^{-13}$ |
| Velocity BC | random velocity | parallel `boundary_V!` equals the old face-by-face version bit by bit; with MPI face flags only real walls are written |
| Advection at rest | random $T$, $\mathbf v = 0$ | $T$ unchanged |
| Uniform advection | uniform $T$ and $\mathbf v$ | $T$ unchanged (inflow = outflow) |
| Upwinding | hot/cold step, $\pm u$ in each direction | only the first downstream cell changes, by exactly $u\Delta t/\Delta x$ |
| CFL positivity | one hot cell, outflow in three directions | $T \ge 0$ and heat conserved with the 3D CFL step (the old step $1/2.1$ made it negative) |
| Conservation | random $T$ and $\mathbf v$, zero velocity on the walls | total heat in the interior unchanged |
| Diffusion, linear $T$ | $T = gx + 0.5$ | flux $= -\lambda g$, $T$ unchanged |
| Diffusion, hot cell | one hot cell, diffusive step limit | spreads, $T \ge 0$, heat conserved |
| Heat source | uniform $T$, source $H$ | rises by exactly $\Delta t\,H$ |
| Conductive parabola | internal-heating steady state | unchanged |
| Helpers | rates, dot products | $\Delta t = 0.9/\sum$ rates; damping keeps $\beta$ for a zero search direction; NaN, ∞ and negative inputs throw |

### End-to-end runs ([test/](../test/), `smoke_*.jl`)

| Test | Run | Must hold |
|---|---|---|
| Single device | `solver_xpu.jl`, 16³, 3 steps | every solve converges below $10^{-8}$, $T$ finite and within $\pm\Delta T/2$ |
| Zero buoyancy | alternating $T$ layers | fluid stays at rest, centre value changes only by diffusion, to exactly $0.5(1 - 4/6.1)$ |
| First MPI version | `solver_mpi_baseline.jl`, 1 rank | same iteration count as the single-device run, $T$ equal to $10^{-10}$ |
| Temperature BC | final solver | right values on top, bottom and insulating walls for each heating mode |
| Pure conduction | linear profile between the plates | unchanged, $\mathrm{Nu} = 1$ to $10^{-13}$, no lateral flux |
| Bottom heating | final solver, 1 rank | converges, wall flux exactly 0, $T$ within $\pm\Delta T/2$, top at $-\Delta T/2$ |
| Communication hiding | with and without `@hide_communication` | same iteration count, $T$ equal to $10^{-12}$ |
| Heating modes | `bottom`, `internal`, `mixed` | `bottom` ignores `Hstar`; `internal` has a zero-flux bottom and zero wall flux |
| Domain decomposition | 66 × 34 × 34 on 1 rank vs. 2 ranks | equal to $10^{-8}$ with and without hiding (not exact, because global sums run in a different order) |

The decomposition test found a missing temperature halo exchange between advection and diffusion, which is now fixed.

### GPU ([test/smoke_gpu.jl](../test/smoke_gpu.jl))

The final solver on one CUDA GPU (40³, 3 steps) must match a stored CPU reference ([test/reference_solution.jl](../test/reference_solution.jl)): the physical time to $10^{-8}$, three probe values of $T$ to $10^{-9}$ and the norm of $T$, with zero wall flux and converged solves.

## Reproduce

```bash
USE_GPU=true NT=300 julia --project=. examples/validation.jl
python scripts/plotting/plot_validation.py --data out/validation
```

Without `--data`, the plotting script uses the archived run in `results/validation/`.

The two verifications (each run writes to `out/verification/`, the archived data are in `results/verification/`):

```bash
USE_GPU=true julia --project=. examples/verify_rayleigh_taylor.jl     # NY=32, 64, 128 for the three resolutions
USE_GPU=true julia --project=. examples/verify_blankenbach.jl         # NYS=32,48,64
USE_GPU=true julia --project=. examples/verify_onset.jl              # NY=32, 48, 64, 96
FIGURES_DIR=doc/figures julia --project=. scripts/plotting/plot_verification.jl
```

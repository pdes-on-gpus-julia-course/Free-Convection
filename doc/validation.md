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

## Tests

| Test | What it checks |
|---|---|
| [Pure conduction](../test/smoke_smooth.jl) | A linear profile stays unchanged under diffusion, Nu = 1, no lateral flux |
| [Insulating walls](../test/smoke_smooth.jl) | Zero normal diffusive flux on the side walls (and on the bottom with internal heating) |
| [Upwind advection](../test/runtests.jl) | A hot cell moving along all three axes at once conserves heat |
| [Zero buoyancy](../test/smoke_single.jl) | A field with zero net buoyancy gives zero velocity without dividing by zero |
| [Fused kernels](../test/reference_kernels.jl) | Fused kernels match the original unfused operations |
| [Reference solution](../test/reference_solution.jl) | A 40³ run after three steps matches stored values on CPU and [CUDA](../test/smoke_gpu.jl) |
| [Domain decomposition](../test/smoke_decomp.jl) | A 66 × 34 × 34 grid on two ranks matches one rank to 10⁻⁸, with and without communication hiding |

The decomposition test found a missing temperature halo exchange between advection and diffusion, which is now fixed.

## Reproduce

```bash
USE_GPU=true NT=300 julia --project=. examples/validation.jl
python scripts/plotting/plot_validation.py --data out/validation
```

Without `--data`, the plotting script uses the archived run in `results/validation/`.

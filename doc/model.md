# Model and numerical method

## Equations

A fluid with constant viscosity fills a 20 × 10 × 10 m box, with gravity along $-y$. We use the Boussinesq
approximation at infinite Prandtl number, so the velocity $\mathbf V$ and pressure $P$ follow instantaneously
from the current temperature anomaly $T$:

$$
\nabla\cdot\boldsymbol{\tau} - \nabla P + \rho g\alpha T\,\mathbf{e}_y = 0,
\qquad \nabla\cdot\mathbf V = 0,
\qquad \boldsymbol{\tau}=\eta\left(\nabla\mathbf V + (\nabla\mathbf V)^T\right),
$$

$$
\partial_t T + \nabla\cdot(T\mathbf V) = \kappa\nabla^2 T + H.
$$

In model units $\Delta T$, $\eta$ and $\rho g\alpha$ are 1, and $Ra=\rho g\alpha\Delta T L_y^3/(\eta\kappa)=10^6$
gives $\kappa=10^{-3}$. All walls are free-slip, the side walls are insulating and the top is held at $-\Delta T/2$.
The bottom depends on the heating mode:

| Mode | Bottom | Volumetric heating |
|---|---|---|
| `bottom` | $+\Delta T/2$ | none |
| `internal` | insulating | $H=H^*\kappa\Delta T/L_y^2$ |
| `mixed` | $+\Delta T/2$ | as `internal` |

The initial perturbation is a sum of 64 seeded plane waves evaluated in global coordinates, so it does not
depend on the number of MPI processes. For internal heating it is added to the conductive profile.

## One time step

Pressure and temperature live at cell centres and each velocity component on the faces normal to its axis.

1. **Stokes solve at fixed temperature.** Accelerated pseudo-transient iterations with a diagonal (Gershgorin)
   preconditioner and a damping factor that is updated every ten iterations. The incompressibility constraint is
   enforced with Powell–Hestenes pressure corrections, $P=P^0-8\eta\,\nabla\cdot\mathbf V$. The solve stops when
   the momentum residual and the divergence are both below $10^{-8}$.
2. **Halo exchange.** With communication hiding, the outer slabs are updated first and the velocity halos are
   exchanged while the interior is computed.
3. **Heat transport.** First-order upwind advection, a temperature halo exchange, then explicit diffusion and the
   heat source. The time step is

$$
\Delta t = \min\left(
\frac{0.9}{\max |V_x|/\Delta x + \max |V_y|/\Delta y + \max |V_z|/\Delta z},
\frac{\min(\Delta x,\Delta y,\Delta z)^2}{6.1\kappa}
\right).
$$

The inner iteration uses four fused kernels (stress, residual, search direction and velocity update, velocity
boundary conditions), documented in [md/kernels_3d.md](md/kernels_3d.md).

## Solver versions

| File | Purpose |
|---|---|
| `src/solver_xpu.jl` | single device; used for the grid sweep, kernel fusion and tolerance study |
| `src/solver_mpi_baseline.jl` | first MPI version; used for the baseline weak scaling |
| `src/solver_mpi.jl` | final solver: smooth initial field, communication hiding, heating modes |

All three share the kernels in `src/kernels_3d.jl`.

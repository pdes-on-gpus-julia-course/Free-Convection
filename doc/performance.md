# Performance

Solver: `free_convection_3d_xpu.jl`, Float64, cubic grids n³, δ = 8η, εtol = 1e-8.

- **t_it, T_eff**: one full inner iteration (`compute!`) timed with BenchmarkTools.
- **Wall clock**: NT = 2 physical time steps after a warm-up run (no JIT time). This includes reductions, β updates and the temperature update.
- **A_eff** follows the course convention: unknown fields count twice (Vx, Vy, Vz, Dx, Dy, Dz), known fields count once (P0, T).

## RTX 5070 Ti

Machine: NVIDIA RTX 5070 Ti (16 GB, ~896 GB/s), Intel Core Ultra 7 265K, Windows 11, Julia 1.12.7, CUDA.jl 6.5.1, ParallelStencil 0.17.2.

| n | t_it [s] | T_eff [GB/s] | iter / step | T_eff wall [GB/s] |
|---|---|---|---|---|
| 32 | 4.92e-5 | 71 | 3216 | 32 |
| 64 | 9.61e-5 | 298 | 5568 | 186 |
| 96 | 3.26e-4 | 299 | 7440 | 230 |
| 128 | 7.75e-4 | 299 | 8896 | 245 |
| 192 | 2.56e-3 | 307 | 11520 | 256 |
| 256 | 6.13e-3 | 304 | 14464 | 259 |

![T_eff vs grid size](figures/scaling_T_eff_rtx5070ti.png)

![Time per iteration and total run time](figures/scaling_time_rtx5070ti.png)

- From 64³ upward, T_eff saturates at about 300 GB/s. The kernels also move the intermediate arrays (τ, P, θ̇, R), so the actual memory traffic is roughly 840 GB/s, close to the hardware limit.
- At 32³ the time is dominated by kernel launch overhead.
- The gap between wall-clock T_eff and BenchmarkTools T_eff comes from reductions and host synchronisation. The gap shrinks as the grid grows.
- The number of iterations per time step grows roughly linearly with n, as expected for an accelerated pseudo-transient solver.

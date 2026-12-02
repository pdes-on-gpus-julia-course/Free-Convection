# Performance

Solver: `free_convection_3d_xpu.jl`, Float64, cubic grids n³, δ = 8η, εtol = 1e-8.

- **t_it, T_eff**: one full inner iteration (`compute!`) timed with BenchmarkTools.
- **Wall clock**: NT = 2 physical time steps after a warm-up run (no JIT time). This includes reductions, β updates and the temperature update.
- **A_eff** follows the course convention: unknown fields count twice (Vx, Vy, Vz, Dx, Dy, Dz), known fields count once (P0, T).

Machines:

- **rtx5070ti**: NVIDIA RTX 5070 Ti (16 GB), Intel Core Ultra 7 265K, Windows 11, Julia 1.12.7, CUDA.jl 6.5.1, ParallelStencil 0.17.2.
- **gh200**: NVIDIA GH200 120GB, CSCS Alps (Daint).

## Results

| n | iter / step | t_it [s] 5070 Ti | t_it [s] GH200 | T_eff [GB/s] 5070 Ti | T_eff [GB/s] GH200 | T_eff wall [GB/s] 5070 Ti | T_eff wall [GB/s] GH200 | total [s] 5070 Ti | total [s] GH200 |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 3216 | 4.92e-5 | 4.79e-5 | 71 | 73 | 32 | 43 | 0.70 | 0.52 |
| 64 | 5568 | 9.61e-5 | 6.65e-5 | 298 | 430 | 186 | 295 | 1.72 | 1.08 |
| 96 | 7440 | 3.26e-4 | 1.41e-4 | 299 | 689 | 230 | 539 | 6.31 | 2.69 |
| 128 | 8896 | 7.75e-4 | 2.75e-4 | 299 | 842 | 245 | 713 | 16.8 | 5.79 |
| 192 | 11520 | 2.56e-3 | 8.68e-4 | 307 | 905 | 256 | 790 | 70.7 | 22.9 |
| 256 | 14464 | 6.13e-3 | 2.00e-3 | 304 | 933 | 259 | 835 | 208 | 64.6 |
| 384 | 19392 | – | 6.67e-3 | – | 947 | – | 853 | – | 287 |

![T_eff vs grid size](figures/scaling_T_eff.png)

![Time per iteration and total run time](figures/scaling_time.png)

## Observations

- **Saturation.** T_eff saturates at about 300 GB/s on the RTX 5070 Ti (from 64³) and at about 950 GB/s on the GH200 (from about 192³). The kernels also move the intermediate arrays (τ, P, θ̇, R), so the actual memory traffic is about 2.7 × A_eff. On the 5070 Ti this is roughly 840 GB/s, close to its hardware limit.
- **Speed-up.** The GH200 is about 3× faster at large grids (3.1× in t_it and 3.2× in total time at 256³). At small grids the speed-up drops to 1.4× at 32³, because a single iteration is then dominated by kernel launch and synchronisation latency, which is similar on both GPUs.
- **Wall clock vs BenchmarkTools.** The gap between wall-clock T_eff and BenchmarkTools T_eff comes from reductions and host synchronisation. It shrinks as the grid grows: it is 10% on the GH200 at 384³.
- **Iterations.** The number of iterations per time step is identical on both machines, and it grows roughly linearly with n, as expected for an accelerated pseudo-transient solver. The total run time therefore scales roughly as n⁴.

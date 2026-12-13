# Performance

Single-GPU solver: `free_convection_3d_xpu.jl`, Float64, cubic grids n³, δ = 8η, εtol = 1e-8.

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

## Kernel fusion (single GPU)

Comparison of one inner iteration before and after the kernel fusion, measured with `scripts/benchmark_fusion.jl` (both variants in the same run, same arrays, BenchmarkTools, Float64). Raw data: `results/fusion_<machine>.csv`, figure: `scripts/plot_fusion.jl`.

- **Before fusion** (`d335605^`): `update_V!`, 12 broadcast boundary updates, `compute_ε̇!`, `compute_τ!`, `compute_R!`, `precondition!`, `update_D!`. That is 17 launches per iteration, and the six strain rates ε̇ and the preconditioned residual Z are written to and read back from main memory.
- **After fusion** (HEAD): `compute_τ!` (strain rates computed on the fly), `compute_R!`, `update_D!` (preconditioner and velocity update included) and one `boundary_V!` kernel. That is 4 launches per iteration.
- **T_eff** uses the same A_eff for both variants (definition above), so the ratio of T_eff equals the speed-up. **Kernel traffic** counts every array that a kernel really reads or writes. For large n it is about 60 n³ values before fusion and 38 n³ after (4.3 × and 2.7 × A_eff), so a purely bandwidth-bound code can gain at most about 1.6 × from the fusion.

| n | t_it [s] before | t_it [s] after | speed-up | T_eff [GB/s] before | T_eff [GB/s] after | kernel traffic / t_it [GB/s] before | after |
|---|---|---|---|---|---|---|---|
| 128 | 4.21e-4 | 2.75e-4 | 1.53× | 550 | 842 | 2326 | 2254 |
| 256 | 2.73e-3 | 1.95e-3 | 1.40× | 685 | 956 | 2916 | 2576 |

Measured on the GH200 (Daint), raw data [`results/fusion_gh200.csv`](../results/fusion_gh200.csv).

- **Speed-up.** The fusion makes one inner iteration 1.53× faster at 128³ and 1.40× faster at 256³. At 256³ this is close to the bound of about 1.6× from the saved memory traffic, so the gain comes almost entirely from moving fewer bytes.
- **Kernel traffic.** Both variants move their real traffic at a similar rate (2.3–2.9 TB/s on the GH200's caches and HBM). The unfused code is not slower per byte, it simply moves about 1.6× more bytes. At 128³ the unfused version also pays for 17 instead of 4 launches per iteration, which is why the speed-up is larger there.

![Kernel fusion: time per iteration and T_eff](figures/fusion.png)

## Weak scaling (multi-GPU, GH200)

Solver: `free_convection_3d_xpu_mpi.jl` (ImplicitGlobalGrid, halo exchange in every inner iteration), Float64, fixed local grid 256³ per GPU, 4 GH200 per node on Daint. Run with `scripts/submit_weak_scaling.sh` (NT = 0, so only the BenchmarkTools timing of one inner iteration is measured; it includes the halo exchange). Raw data: [`results/weak_scaling_gh200.csv`](../results/weak_scaling_gh200.csv). Parallel efficiency is E = t_it(1) / t_it(N). T_eff is per GPU, with the same A_eff as above on the local grid.

| GPUs | nodes | dims | global grid | t_it [s] | T_eff per GPU [GB/s] | efficiency E |
|---|---|---|---|---|---|---|
| 1 | 1 | 1×1×1 | 256 × 256 × 256 | 1.95e-3 | 957 | 1.00 |
| 2 | 1 | 2×1×1 | 510 × 256 × 256 | 2.08e-3 | 900 | 0.94 |
| 4 | 1 | 2×2×1 | 510 × 510 × 256 | 2.15e-3 | 867 | 0.91 |
| 8 | 2 | 2×2×2 | 510 × 510 × 510 | 2.29e-3 | 816 | 0.85 |
| 16 | 4 | 4×2×2 | 1018 × 510 × 510 | 2.45e-3 | 760 | 0.79 |

The global sizes are d·(256 − 2) + 2 per direction, because neighbouring local grids overlap by two cells. The largest run solves 2.6·10⁸ cells, 16 times the single-GPU problem, in only 26% more time per iteration.

![Weak scaling on GH200](figures/weak_scaling.png)

- **Efficiency.** The efficiency is 94% with 2 GPUs, 91% on one full node (4 GPUs), 85% on 2 nodes and 79% on 4 nodes. It drops a little with every step, because each GPU gets more neighbours: 1 at 2 GPUs (2×1×1), 2 at 4 GPUs (2×2×1), 3 at 8 GPUs (2×2×2), and up to 4 at 16 GPUs (4×2×2). Every neighbour adds one halo exchange of Vx, Vy and Vz per inner iteration.
- **Where the time goes.** The first neighbour costs the most: from 1 to 2 GPUs (same node) the time per iteration grows by 0.12 ms, about 6%. Every further step adds 0.08 ms (2 → 4 GPUs, same node), 0.13 ms (4 → 8, 2 nodes) and 0.17 ms (8 → 16, 4 nodes). So most of the cost is the halo exchange itself, and the step to the inter-node network adds only a little.
- **Wall clock not measured.** The wall-clock columns are NaN, because the runs used NT = 0. The real time loop also does global reductions (`MPI.Allreduce` for the convergence check and β update), which are not in these numbers.
- **Possible improvement.** In this run the halo exchange is not overlapped with computation. With `@hide_communication` from ParallelStencil the boundary update can run while the inner points are computed; see the next subsection for the measured effect.

### With communication hiding (`@hide_communication`, GH200)

Solver: `free_convection_3d_xpu_mpi_smooth.jl` after the merge of `feature/mid-domain-heating` (commit 22948a8), same setup as above: Float64, local grid 256³ per GPU, NT = 0, 4 GH200 per node. With `HIDE_COMM=true`, `@hide_communication (16, 4, 4)` first updates the six boundary slabs in `update_D!`, then starts the halo exchange of Vx, Vy and Vz, and updates the inner points while the messages are in flight. The velocity BC (`boundary_V!` on the physical faces only) runs afterwards. `HIDE_COMM=false` runs the same script with a plain `update_D!` followed by `update_halo!`. Run with `SOLVER=smooth HIDE_COMM=true|false bash scripts/submit_weak_scaling.sh`. Raw data: [`results/weak_scaling_gh200_smooth_hide.csv`](../results/weak_scaling_gh200_smooth_hide.csv) and [`results/weak_scaling_gh200_smooth_nohide.csv`](../results/weak_scaling_gh200_smooth_nohide.csv).

| GPUs | nodes | dims | t_it hidden [s] | T_eff hidden [GB/s] | E hidden | t_it not hidden [s] | T_eff not hidden [GB/s] | E not hidden |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 1×1×1 | 2.04e-3 | 914 | 1.00 | 1.98e-3 | 945 | 1.00 |
| 2 | 1 | 2×1×1 | 2.09e-3 | 892 | 0.98 | – | – | – |
| 4 | 1 | 2×2×1 | 2.13e-3 | 878 | 0.96 | 2.17e-3 | 859 | 0.91 |
| 8 | 2 | 2×2×2 | 2.11e-3 | 885 | 0.97 | 2.29e-3 | 816 | 0.86 |
| 16 | 4 | 4×2×2 | 2.12e-3 | 880 | 0.96 | 2.40e-3 | 776 | 0.82 |

![Weak scaling with and without communication hiding on GH200](figures/weak_scaling_hide_comm.png)

- **The halo exchange is hidden.** With hiding, the time per iteration stays between 2.09 and 2.13 ms from 2 to 16 GPUs, so the efficiency stays at 0.96–0.98 up to 4 nodes. Without hiding it falls to 0.82. Going from 1 node to 4 nodes costs almost nothing extra, so the inter-node exchange is hidden too. The 8-GPU run is slightly faster than the 4-GPU run (2.11 vs 2.13 ms), which is within run-to-run noise.
- **Overhead on one GPU.** On 1 GPU the hidden version is 3.4% slower (2.04 vs 1.98 ms). It splits `update_D!` into the inner region and six boundary slabs even when there is no neighbour, so it launches more and smaller kernels. Part of the higher E hidden comes from this slower baseline. Measured against the faster 1-GPU time without hiding, the 16-GPU efficiency is 1.98 / 2.12 = 0.93, compared with 0.82. At 16 GPUs, hiding saves 12% of the time per iteration (2.12 vs 2.40 ms).
- **Consistent with the earlier run.** Without hiding, the smooth script gives almost the same efficiencies as the earlier `free_convection_3d_xpu_mpi.jl` run (0.91 / 0.86 / 0.82 vs 0.91 / 0.85 / 0.79 at 4 / 8 / 16 GPUs). That is expected, because the kernels are the same. The remaining differences are run-to-run variation and the BC, which now runs only on the physical faces.
- **Missing point.** The 2-GPU job without hiding left no line in the CSV, so that cell of the table is empty.
- **Not included.** As above, these numbers cover only the inner iteration. The global reductions of the time loop (`MPI.Allreduce`) are not hidden and are not measured here.

# Solver tolerance and precision

How much do the results change if the pseudo-transient Stokes solver stops earlier (looser tolerance εtol on the
absolute residual) or the fields are stored in Float32? Every run starts from the same initial noise and calls the
real model `free_convection_3d()`; only εtol or the precision changes. The reference is Float64 with εtol = 1e-8
(the project default). After every time step each run is compared with the reference at the same step.

- Script: `scripts/tolerance_study.jl` on branch `feature/solver-tolerance` (env `N`, `NT`, `TOLS`, `REF_TOL`,
  `PRECISION=Float64|Float32`; needs the keywords `εtol`, `T_init`, `callback` and the `PRECISION` switch of
  `free_convection_3d_xpu.jl` on that branch); plots: `scripts/plot_tolerance.jl`; data: `results/tolerance/steps_N64.csv`, `results/tolerance/summary_N64.csv`
- Setup: 64³ grid, box 20 × 10 × 10, Ra = 1e6, 300 time steps, 1 GH200 GPU (daint).
  The 300 steps cover the transient from noise to vigorous convection (Vrms·ly/κ grows from 62 to 1513, Nu = 16.3 at the end).
- Float32 is an experiment only: the project uses Float64. `PRECISION=Float32` changes the storage of all fields;
  scalars passed to the kernels stay Float64.

## Results

Last time step (300) compared with the reference; speedup = reference wall time / wall time of the time loop.

| precision | εtol | iterations / step | wall time [s] | speedup | time / iteration [µs] | ‖T−T_ref‖₂/‖T_ref‖₂ | ΔVrms (rel.) | ΔNu (rel.) |
|---|---|---|---|---|---|---|---|---|
| Float64 | 1e-8 | 3984 | 126.4 | 1.0× | 106 | reference | | |
| Float64 | 1e-7 | 2643 | 81.9 | 1.5× | 103 | 1.8e-5 | 2.3e-7 | 9.6e-7 |
| Float64 | 1e-6 | 1674 | 51.7 | 2.4× | 103 | 1.8e-4 | 2.7e-6 | 7.1e-6 |
| Float64 | 1e-5 | 890 | 27.3 | 4.6× | 102 | 1.3e-3 | 2.4e-4 | 9.1e-5 |
| Float64 | 1e-4 | 438 | 13.3 | 9.5× | 101 | 1.1e-2 | 2.7e-3 | 1.4e-3 |
| Float32 | 1e-4 | 577 | 17.3 | 7.3× | 100 | 1.1e-2 | 2.7e-3 | 1.5e-3 |
| Float32 | 1e-5 | 4240 | 124.5 | 1.0× | 98 | 6.2e-4 | 3.5e-5 | 9.6e-6 |
| Float32 | 1e-6 | 8714 | 256.8 | 0.5× | 98 | 2.5e-4 | 1.2e-5 | 2.5e-5 |

![Error vs. time step](figures/tolerance_error.png)

![Cost and accuracy](figures/tolerance_cost.png)

## Observations

- **The error scales with the tolerance.** One decade looser εtol gives about one decade larger error in T, both right
  after the first step and at the end. Vrms and Nu are 1-2 orders of magnitude less sensitive than the T field.
- **The error grows with the time steps, but it does not blow up.** It grows roughly like a power law, err ∝ step^p with
  p ≈ 0.6-1.1 (between steps 20 and 300), which is linear accumulation or slower, not exponential divergence.
  At εtol = 1e-4 the T error is 1e-3 after the first steps and 1e-2 after 300 steps.
  The 300 steps are still in the transient, before the flow becomes time-dependent. In the chaotic regime any
  perturbation (also round-off) grows exponentially, and then only statistics such as mean Nu and Vrms can be compared.
- **Cost is proportional to the iterations.** The time per iteration is the same (~100 µs) for all tolerances.
  εtol = 1e-6 is 2.4× faster with T error 2e-4 and Nu error 7e-6. εtol = 1e-4 is 9.5× faster with about 1 % in T and
  0.1-0.3 % in Vrms and Nu.
- **Float32 gives no gain here.**
  - At 64³ one iteration is limited by kernel launch latency and reductions, not by memory bandwidth.
    Halving the bytes therefore saves almost nothing (98 vs. 103 µs per iteration). A larger grid, where the code is
    bandwidth-bound, would show more.
  - The absolute tolerance comes close to the Float32 rounding floor of the residual. That floor rises as the flow gets
    stronger, so the solver needs many more iterations (Float32, εtol = 1e-5: 4240 per step, more than Float64 at 1e-8),
    and εtol = 1e-8 is never reached (the iteration cap is hit every step).
  - At εtol = 1e-4 the tolerance dominates the error, so Float32 and Float64 give the same error.
- **Conclusion:** keep Float64. If speed matters, εtol = 1e-6 is a safe trade-off (2.4× faster, T error 2e-4, which is probably far below the
  discretisation error at 64³; not measured here). A tolerance relative to the initial residual would avoid the Float32 floor problem.

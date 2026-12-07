# How much do the results change if the Stokes solver stops earlier (looser εtol) or the fields are Float32?
# Every run starts from the same initial noise and calls the real model free_convection_3d(); only εtol / precision
# differ. The reference run (Float64, εtol = REF_TOL) stores T after every time step; all other runs are compared
# with it step by step: rel. L2 and Linf error of T, plus Vrms, Nu, t and wall time per step.
#
# Usage, from the repository root (Float64 first: it writes the reference):
#   TOLS=1e-8,1e-7,1e-6,1e-5,1e-4 julia -t auto --project scripts/tolerance_study.jl
#   PRECISION=Float32 TOLS=1e-4,1e-5,1e-6 julia -t auto --project scripts/tolerance_study.jl
# Environment: N=64 (grid N³), NT=300 (time steps), TOLS, REF_TOL=1e-8, USE_GPU, PRECISION=Float64|Float32
# Output: results/tolerance/steps_N<N>.csv (one line per step and run), results/tolerance/summary_N<N>.csv (one per run);
#         reference snapshots in out/tolerance/ (not tracked)
ENV["USE_VISU"] = "false"
include(joinpath(@__DIR__, "..", "free_convection_3d_xpu.jl"))   # the model

const N       = parse(Int, get(ENV, "N", "64"))
const NT      = parse(Int, get(ENV, "NT", "300"))
const TOLS    = parse.(Float64, split(get(ENV, "TOLS", "1e-8,1e-7,1e-6,1e-5,1e-4"), ","))
const REF_TOL = parse(Float64, get(ENV, "REF_TOL", "1e-8"))
const RES_DIR = joinpath(@__DIR__, "..", "results", "tolerance")
const REF_DIR = joinpath(@__DIR__, "..", "out", "tolerance", "ref_N$(N)_tol$(REF_TOL)")
const Ra, ly  = 1e6, 10.0                    # model defaults (box 20 × 10 × 10, y vertical)
const κ       = ly^3 / Ra                    # ρgα = ΔT = η = 1 in free_convection_3d

Random.seed!(1234)
const T0 = rand(N, N, N) .- 0.5              # identical initial noise for every run and both precisions
ref_file(it) = joinpath(REF_DIR, "T_$(lpad(it, 5, '0')).bin")

# Vrms·ly/κ (velocities summed on their own grids), Nu from the conductive flux at bottom and top (T = ±1/2 sit on
# the first/last cell centres, conduction profile → Nu = 1)
vrms(Vx, Vy, Vz) = sqrt((sum(abs2, Vx) + sum(abs2, Vy) + sum(abs2, Vz)) / N^3) * ly / κ
nusselt(T) = (N - 1) / 2 * (sum(T[2:end-1, 1, 2:end-1] .- T[2:end-1, 2, 2:end-1]) +
                            sum(T[2:end-1, end-1, 2:end-1] .- T[2:end-1, end, 2:end-1])) / (N - 2)^2

function run(εtol, io_steps)
    is_ref = PRECISION == Float64 && εtol == REF_TOL
    is_ref && mkpath(REF_DIR)
    Tref = zeros(N, N, N)
    t_cb = 0.0                                # time spent in the diagnostics, excluded from the wall time
    t_last = Base.time()
    function diagnostics(it, t, T, Vx, Vy, Vz)
        tic = Base.time()
        dt_wall = tic - t_last
        Th = Array{Float64}(Array(T))
        if is_ref
            write(ref_file(it), Th); errL2 = errLinf = 0.0
        else
            read!(ref_file(it), Tref)
            errL2, errLinf = norm(Th .- Tref) / norm(Tref), maximum(abs, Th .- Tref)
        end
        println(io_steps, join((PRECISION, εtol, it, t, dt_wall, vrms(Vx, Vy, Vz), nusselt(Th), errL2, errLinf), ","))
        t_cb += Base.time() - tic
        t_last = Base.time()
        return nothing
    end
    r = free_convection_3d(; nx=N, ny=N, nz=N, nt=NT, do_visu=false, niter_debug=50, εtol=εtol,
                           T_init=(xc, yc, zc) -> copy(T0), callback=diagnostics)
    flush(io_steps)
    return (r.niter_tot, r.t_total - t_cb)
end

if abspath(PROGRAM_FILE) == @__FILE__
    mkpath(RES_DIR)
    PRECISION == Float64 || isdir(REF_DIR) || error("no reference in $REF_DIR: run the Float64 job with REF_TOL first")
    tols = PRECISION == Float64 ? [REF_TOL; filter(!=(REF_TOL), TOLS)] : TOLS   # reference always first
    free_convection_3d(; nx=16, ny=16, nz=16, nt=2, do_visu=false, niter_debug=10^8)   # compile once, not in the timings
    steps_csv, summary_csv = joinpath(RES_DIR, "steps_N$N.csv"), joinpath(RES_DIR, "summary_N$N.csv")
    isfile(steps_csv)   || write(steps_csv, "precision,tol,it,t,wall_step_s,Vrms,Nu,errL2_rel,errLinf\n")
    isfile(summary_csv) || write(summary_csv, "precision,tol,N,nt,niter_tot,iter_per_step,wall_s,backend\n")
    open(steps_csv, "a") do io_steps
        for εtol in tols
            @printf("=== %s, εtol = %.0e ===\n", PRECISION, εtol)
            niter, wall = run(εtol, io_steps)
            open(io -> println(io, join((PRECISION, εtol, N, NT, niter, niter / NT, wall, USE_GPU ? "gpu" : "cpu"), ",")),
                 summary_csv, "a")
        end
    end
end

# Performance scaling of free_convection_3d_xpu.jl over the grid size.
#
# For every grid size n (cubic grid n x n x n) this records
#   - t_it, T_eff      : one inner iteration timed with BenchmarkTools (do_benchmark = true)
#   - t_total, ...     : a real run of NT physical time steps (wall clock of the time loop,
#                        number of inner iterations, wall-clock T_eff)
# and appends one line per size to out/benchmark_scaling/scaling_<machine>.csv.
#
# Usage (from the repository root):
#   USE_GPU=true julia --project=. scripts/benchmark_scaling.jl
# Optional environment variables:
#   SIZES="32,64,96,128,192,256"   grid sizes to run (default below)
#   NT=5                           physical time steps of the real run per size (0 = skip the real run)
#   MACHINE=gh200                  label used in the CSV and the file name (default: host name)
#
# PowerShell example:
#   $env:USE_GPU="true"; $env:MACHINE="rtx5070ti"; julia --project=. scripts/benchmark_scaling.jl

include(joinpath(@__DIR__, "..", "free_convection_3d_xpu.jl"))

using Random

const SIZES   = parse.(Int, split(get(ENV, "SIZES", "32,64,96,128,192,256"), ","))
const NT      = parse(Int, get(ENV, "NT", "5"))
const MACHINE = get(ENV, "MACHINE", gethostname())
const DEVICE  = @static USE_GPU ? CUDA.name(CUDA.device()) : "CPU $(Threads.nthreads()) threads"

outdir  = joinpath(@__DIR__, "..", "out", "benchmark_scaling")
mkpath(outdir)
outfile = joinpath(outdir, "scaling_$(MACHINE).csv")
header  = "machine,device,nx,ny,nz,ncells,A_eff_GB,t_it_s,T_eff_GBs,nt,t_total_s,niter_tot,iter_per_step,t_it_wall_s,T_eff_wall_GBs"
isfile(outfile) || open(io -> println(io, header), outfile, "w")

# warm-up: compile every kernel once, so that JIT time is not part of any measurement
println("warm-up (compilation) ...")
free_convection_3d(nx=16, ny=16, nz=16, nt=1, do_visu=false, do_benchmark=true)
free_convection_3d(nx=16, ny=16, nz=16, nt=1, do_visu=false, niter_debug=typemax(Int))

for n in SIZES
    @printf("\n===== n = %d (%s, %s) =====\n", n, MACHINE, DEVICE)
    try
        Random.seed!(1234)
        b = free_convection_3d(nx=n, ny=n, nz=n, nt=1, do_visu=false, do_benchmark=true)
        if NT > 0
            Random.seed!(1234)
            r = free_convection_3d(nx=n, ny=n, nz=n, nt=NT, do_visu=false, niter_debug=typemax(Int))
            wall = (r.t_total, r.niter_tot, r.niter_tot / NT, r.t_it_wall, r.T_eff_wall)
        else
            wall = (NaN, 0, NaN, NaN, NaN)
        end
        open(outfile, "a") do io
            @printf(io, "%s,%s,%d,%d,%d,%d,%.6e,%.6e,%.3f,%d,%.6e,%d,%.2f,%.6e,%.3f\n",
                    MACHINE, DEVICE, n, n, n, n^3, b.A_eff, b.t_it, b.T_eff, NT, wall...)
        end
    catch err
        @printf("n = %d failed (%s), skipping\n", n, sprint(showerror, err)[1:min(end, 200)])
    end
    # free device memory before the next (larger) size
    GC.gc()
    @static if USE_GPU CUDA.reclaim() end
end
println("\nscaling data appended to ", outfile)

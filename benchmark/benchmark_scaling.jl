# A compute! microbenchmark and an optional physical run for each cubic grid.
# USE_GPU=true MACHINE=gh200 NT=2 SIZES=32,64,128 julia --project=. benchmark/benchmark_scaling.jl
# Set NT=0 to skip the physical run. Each invocation replaces its local sweep.
ENV["USE_VISU"] = "false"
ENV["PRECISION"] = "Float64"
include(joinpath(@__DIR__, "..", "src", "solver_xpu.jl"))

using Random

const SIZES   = parse.(Int, split(get(ENV, "SIZES", "32,64,96,128,192,256"), ","))
const NT      = parse(Int, get(ENV, "NT", "2"))
const MACHINE = get(ENV, "MACHINE", gethostname())
const DEVICE  = @static USE_GPU ? CUDA.name(CUDA.device()) : "CPU $(Threads.nthreads()) threads"

outdir  = joinpath(@__DIR__, "..", "out", "benchmarks", "scaling")
mkpath(outdir)
outfile = joinpath(outdir, "scaling_$(MACHINE).csv")
header  = "machine,device,nx,ny,nz,ncells,A_eff_GB,t_it_s,T_eff_GBs,nt,t_total_s,niter_tot,iter_per_step,t_it_wall_s,T_eff_wall_GBs,failed_steps"
write(outfile, header * "\n")

# warm-up: compile every kernel once, so that JIT time is not part of any measurement
println("warm-up (compilation) ...")
free_convection_3d(nx=16, ny=16, nz=16, nt=1, do_visu=false, do_benchmark=true)
free_convection_3d(nx=16, ny=16, nz=16, nt=1, do_visu=false, niter_debug=typemax(Int))

for n in SIZES
    @printf("\n===== n = %d (%s, %s) =====\n", n, MACHINE, DEVICE)
    Random.seed!(1234)
    b = free_convection_3d(nx=n, ny=n, nz=n, nt=1, do_visu=false, do_benchmark=true)
    if NT > 0
        Random.seed!(1234)
        r = free_convection_3d(nx=n, ny=n, nz=n, nt=NT, do_visu=false, niter_debug=typemax(Int))
        wall = (r.t_total, r.niter_tot, r.niter_tot / NT, r.t_it_wall, r.T_eff_wall, r.failed_steps)
    else
        wall = (NaN, 0, NaN, NaN, NaN, 0)
    end
    open(outfile, "a") do io
        @printf(io, "%s,%s,%d,%d,%d,%d,%.6e,%.6e,%.3f,%d,%.6e,%d,%.2f,%.6e,%.3f,%d\n",
                MACHINE, DEVICE, n, n, n, n^3, b.A_eff, b.t_it, b.T_eff, NT, wall...)
    end
    # free device memory before the next (larger) size
    GC.gc()
    @static if USE_GPU CUDA.reclaim() end
end
println("\nscaling data saved to ", outfile)

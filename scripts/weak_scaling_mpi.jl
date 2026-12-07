# Weak scaling of free_convection_3d_xpu_mpi.jl (or of free_convection_3d_xpu_mpi_smooth.jl with SOLVER=smooth):
# fixed local grid per GPU, the number of GPUs is set by srun.
# Process 0 appends one line to out/benchmark_weak_scaling/weak_scaling_<machine>.csv (SOLVER=mpi), or to
# weak_scaling_<machine>_smooth_hide.csv / _smooth_nohide.csv (SOLVER=smooth, HIDE_COMM=true / false),
# so the series never mix and the earlier CSV is not touched.
#
# Usage on daint (see scripts/submit_weak_scaling.sh for the whole series 1, 2, 4, 8, ... GPUs):
#   LOCAL_N=256 sbatch --nodes=1 --ntasks-per-node=4 scripts/sbatch_mpi_gpu.sh scripts/weak_scaling_mpi.jl
# Environment variables:
#   LOCAL_N=256      local grid size per process (n × n × n, including the overlap)
#   NT=0             physical time steps of an additional real run (0 = benchmark only)
#   MACHINE=gh200    label used in the CSV
#   SOLVER=mpi       mpi: free_convection_3d_xpu_mpi.jl, smooth: free_convection_3d_xpu_mpi_smooth.jl
#   HIDE_COMM=true   only with SOLVER=smooth: @hide_communication on (true) or off (false)
const SOLVER = get(ENV, "SOLVER", "mpi")
SOLVER in ("mpi", "smooth") || error("SOLVER must be mpi or smooth, got $SOLVER")
include(joinpath(@__DIR__, "..", SOLVER == "smooth" ? "free_convection_3d_xpu_mpi_smooth.jl" : "free_convection_3d_xpu_mpi.jl"))

const LOCAL_N = parse(Int, get(ENV, "LOCAL_N", "256"))
const NT      = parse(Int, get(ENV, "NT", "0"))
const MACHINE = get(ENV, "MACHINE", "gh200")

# benchmark of one inner iteration (incl. halo exchange); MPI stays initialised for the optional real run
b = free_convection_3d(nx=LOCAL_N, ny=LOCAL_N, nz=LOCAL_N, nt=1, do_visu=false, do_benchmark=true, finalize_MPI=false)
if NT > 0
    r = free_convection_3d(nx=LOCAL_N, ny=LOCAL_N, nz=LOCAL_N, nt=NT, do_visu=false, niter_debug=typemax(Int), finalize_MPI=false)
    wall = (r.t_total, r.niter_tot, r.t_it_wall, r.T_eff_wall)
else
    wall = (NaN, 0, NaN, NaN)
end

if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    outdir  = joinpath(@__DIR__, "..", "out", "benchmark_weak_scaling")
    mkpath(outdir)
    tag     = SOLVER == "smooth" ? (HIDE_COMM ? "_smooth_hide" : "_smooth_nohide") : ""
    outfile = joinpath(outdir, "weak_scaling_$(MACHINE)$(tag).csv")
    isfile(outfile) || open(io -> println(io, "machine,nprocs,dims,local_n,global_nx,global_ny,global_nz,t_it_s,T_eff_per_proc_GBs,nt,t_total_s,niter_tot,t_it_wall_s,T_eff_wall_per_proc_GBs"), outfile, "w")
    d = b.dims
    open(outfile, "a") do io
        @printf(io, "%s,%d,%dx%dx%d,%d,%d,%d,%d,%.6e,%.3f,%d,%.6e,%d,%.6e,%.3f\n",
                MACHINE, b.nprocs, d[1], d[2], d[3], LOCAL_N,
                d[1]*(LOCAL_N-2)+2, d[2]*(LOCAL_N-2)+2, d[3]*(LOCAL_N-2)+2,
                b.t_it, b.T_eff, NT, wall...)
    end
    println("weak scaling data appended to ", outfile)
end
MPI.Finalize()

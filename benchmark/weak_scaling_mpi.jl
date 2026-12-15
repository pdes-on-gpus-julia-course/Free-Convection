# Fixed local grid per process. The Slurm driver sets one MPI rank per GPU.
# SOLVER=mpi runs the original MPI baseline. SOLVER=smooth selects the final
# solver with HIDE_COMM=true or false. NT=0 times compute! and halos only.
ENV["USE_VISU"] = "false"
const SOLVER = get(ENV, "SOLVER", "mpi")
SOLVER in ("mpi", "smooth") || error("SOLVER must be mpi or smooth, got $SOLVER")
include(joinpath(@__DIR__, "..", "src", SOLVER == "smooth" ? "solver_mpi.jl" : "solver_mpi_baseline.jl"))

const LOCAL_N = parse(Int, get(ENV, "LOCAL_N", "256"))
const NT      = parse(Int, get(ENV, "NT", "0"))
const MACHINE = get(ENV, "MACHINE", gethostname())

# MPI stays initialized so all ranks can run the optional physical simulation.
b = free_convection_3d(nx=LOCAL_N, ny=LOCAL_N, nz=LOCAL_N, nt=1,
                       do_visu=false, do_benchmark=true, finalize_MPI=false)
if NT > 0
    r = free_convection_3d(nx=LOCAL_N, ny=LOCAL_N, nz=LOCAL_N, nt=NT,
                           do_visu=false, niter_debug=typemax(Int), finalize_MPI=false)
    wall = (r.t_total, r.niter_tot, r.t_it_wall, r.T_eff_wall, r.failed_steps)
else
    wall = (NaN, 0, NaN, NaN, 0)
end

if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    outdir = joinpath(@__DIR__, "..", "out", "benchmarks", "weak_scaling")
    mkpath(outdir)
    tag = SOLVER == "smooth" ? (HIDE_COMM ? "_smooth_hide" : "_smooth_nohide") : ""
    # Different process counts are separate jobs and may finish simultaneously.
    outfile = joinpath(outdir, "weak_scaling_$(MACHINE)$(tag)_N$(LOCAL_N)_p$(b.nprocs).csv")
    d = b.dims
    open(outfile, "w") do io
        println(io, "machine,nprocs,dims,local_n,global_nx,global_ny,global_nz,t_it_s,T_eff_per_proc_GBs,nt,t_total_s,niter_tot,t_it_wall_s,T_eff_wall_per_proc_GBs,failed_steps")
        @printf(io, "%s,%d,%dx%dx%d,%d,%d,%d,%d,%.6e,%.3f,%d,%.6e,%d,%.6e,%.3f,%d\n",
                MACHINE, b.nprocs, d[1], d[2], d[3], LOCAL_N,
                d[1]*(LOCAL_N-2)+2, d[2]*(LOCAL_N-2)+2, d[3]*(LOCAL_N-2)+2,
                b.t_it, b.T_eff, NT, wall...)
    end
    println("Weak scaling data saved to ", outfile)
end
MPI.Finalize()

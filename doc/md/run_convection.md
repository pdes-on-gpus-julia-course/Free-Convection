# Run the 3D model

[Project](../../README.md) · [Julia source](../../examples/run_convection.jl) · [Run guide](../setup.md)

````julia
# Run a short 3D simulation by default. Set USE_GPU=true for CUDA.
# Grid dimensions count local cells, including the one-cell halo on each side.
ENV["USE_VISU"] = "false"
include(joinpath(@__DIR__, "..", "src", "solver_mpi.jl"))

function main()
    nx = parse(Int, get(ENV, "NX", "40"))
    ny = parse(Int, get(ENV, "NY", "40"))
    nz = parse(Int, get(ENV, "NZ", "40"))
    nt = parse(Int, get(ENV, "NT", "3"))
    nout = parse(Int, get(ENV, "NOUT", "20"))
    heating = Symbol(get(ENV, "HEATING", "bottom"))
    Hstar = parse(Float64, get(ENV, "HSTAR", heating == :bottom ? "0" : "2"))
    backend = USE_GPU ? "gpu" : "cpu"
    MPI.Init()
    try
        ranks = MPI.Comm_size(MPI.COMM_WORLD)
        name = "$(backend)_$(ranks)r_$(heating)_$(nx)x$(ny)x$(nz)_$(nt)"
        output_dir = get(ENV, "OUTPUT_DIR", joinpath("out", name))
        r = free_convection_3d(; nx, ny, nz, nt, nout, heating, Hstar, output_dir,
                               do_visu=false, save_to="pvd", finalize_MPI=false,
                               do_benchmark=PROFILE)
        PROFILE && return
        r.converged || error("Stokes tolerance was missed at $(r.failed_steps) steps")
        if MPI.Comm_rank(MPI.COMM_WORLD) == 0
            @printf("Final t = %.6g   residual = %.3e   divergence = %.3e\n", r.time, r.residual, r.divergence)
            println("Open ", joinpath(output_dir, "convection.pvd"), " in ParaView or scripts/view_pvd.py")
        end
    finally
        MPI.Finalize()
    end
end

main()
````

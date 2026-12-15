# Sample a convection run

[Project](../../README.md) · [Julia source](../../examples/validation.jl) · [Run guide](../setup.md)

````julia
# Single-rank diagnostic run. Execute from the repository root with
# USE_GPU=true julia --project=. examples/validation.jl
ENV["USE_VISU"] = "false"
include(joinpath(@__DIR__, "..", "src", "solver_mpi.jl"))

# Measure both boundary gradients against conduction between the fixed T planes.
@views function nusselt(T)
    nx, ny, nz = size(T)
    bottom = T[2:end-1, 1, 2:end-1] .- T[2:end-1, 2, 2:end-1]
    top = T[2:end-1, end-1, 2:end-1] .- T[2:end-1, end, 2:end-1]
    return (ny - 1) * (sum(bottom) + sum(top)) / (2 * (nx - 2) * (nz - 2))
end

# Average each staggered velocity component to interior cell centres before squaring.
@views function rms_speed(vx, vy, vz)
    u = (vx[2:end-2, 2:end-1, 2:end-1] .+ vx[3:end-1, 2:end-1, 2:end-1]) ./ 2
    v = (vy[2:end-1, 2:end-2, 2:end-1] .+ vy[2:end-1, 3:end-1, 2:end-1]) ./ 2
    w = (vz[2:end-1, 2:end-1, 2:end-2] .+ vz[2:end-1, 2:end-1, 3:end-1]) ./ 2
    return sqrt((sum(abs2, u) + sum(abs2, v) + sum(abs2, w)) / length(u))
end

function validate(; nt=300)
    nt > 0 || throw(ArgumentError("NT must be positive"))
    nx, ny, nz = 96, 48, 48
    out = joinpath(@__DIR__, "..", "out", "validation")
    mkpath(out)
    # These diagnostics require the complete domain on one rank.
    MPI.Init()
    try
        MPI.Comm_size(MPI.COMM_WORLD) == 1 || error("Run validation on one rank")
        open(joinpath(out, "diagnostics.csv"), "w") do io
            println(io, "step,time,Nu,Vrms,residual,divergence,Tmin,Tmax")
            function observe(step, t, T, Vx, Vy, Vz, residual, divergence)
                field = Array(T)
                speed = rms_speed(Array(Vx), Array(Vy), Array(Vz))
                lo, hi = extrema(field)
                all(isfinite, (lo, hi, speed)) || error("Invalid state at step $step")
                println(io, join((step, t, nusselt(field), speed, residual, divergence, lo, hi), ","))
                if step % 25 == 0
                    flush(io)
                    @printf("step %d   t %.4f   Nu %.3f   Vrms %.5f\n", step, t, nusselt(field), speed)
                end
            end
            r = free_convection_3d(; nx, ny, nz, nt, do_visu=false, niter_debug=typemax(Int),
                                   hide_comm=false, check_flux=true, on_stokes=observe, finalize_MPI=false)
            r.converged || error("Stokes solve failed at $(r.failed_steps) steps")
            iszero(r.wall_flux) || error("Insulated wall flux $(r.wall_flux)")
            all(isfinite, r.T) || error("Non-finite final field")
            # Preserve the original Float64 samples at cell centres, including the fixed planes.
            centres(L, n) = range(-L/2 + L/(2n), step=L/n, length=n)
            vtk_grid(joinpath(out, "temperature"), centres(20, nx), centres(10, ny), centres(10, nz)) do vtk
                vtk["T"] = r.T
            end
            open(joinpath(out, "run.csv"), "w") do summary
                println(summary, "backend,nx,ny,nz,nt,time,Nu,wall_flux,failed_steps,iterations")
                println(summary, join((USE_GPU ? "CUDA" : "Threads", nx, ny, nz, nt, r.time,
                                       nusselt(r.T), r.wall_flux, r.failed_steps, r.niter_tot), ","))
            end
        end
    finally
        MPI.Finalize()
    end
end

validate(nt=parse(Int, get(ENV, "NT", "300")))
````

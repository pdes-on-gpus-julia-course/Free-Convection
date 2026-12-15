# Single-device solver

[Project](../../README.md) · [Julia source](../../src/solver_xpu.jl) · [Run guide](../setup.md)

````julia
# plotting: USE_VISU=false in the environment skips loading CairoMakie (used on CI); do_visu must then be false
const USE_VISU = parse(Bool, get(ENV, "USE_VISU", "true"))
@static if USE_VISU
    using CairoMakie
end
using Printf
using LinearAlgebra
using BenchmarkTools

using WriteVTK
# backend: USE_GPU=true in the environment selects CUDA, otherwise Threads (CPU)
const USE_GPU = parse(Bool, get(ENV, "USE_GPU", "false"))
@static if USE_GPU
    using CUDA
end

# number type: PRECISION=Float32 in the environment stores all fields in single precision
# (only for benchmark/tolerance_study.jl; the project itself uses Float64)
const PRECISION = get(ENV, "PRECISION", "Float64") == "Float32" ? Float32 : Float64

using ParallelStencil
using ParallelStencil.FiniteDifferences3D
@static if USE_GPU
    @init_parallel_stencil(CUDA, PRECISION, 3, inbounds=true)
else
    @init_parallel_stencil(Threads, PRECISION, 3, inbounds=false)
end

using Random
Random.seed!(1234)

# kernels shared by the three xPU drivers (boundary_V!, compute_τ!, compute_R!, update_D!, compute_F!, advection/diffusion)
include(joinpath(@__DIR__, "numerics.jl"))
include(joinpath(@__DIR__, "kernels_3d.jl"))

# One full pseudo-transient iteration (all kernels of the inner loop):
# stresses -> residual -> search vector + velocity update -> boundary conditions.
# R, θ̇ and P are those of the velocity before this iteration's update.
function compute!(β, Vx, Vy, Vz,
                   Dx, Dy, Dz,
                   Rx, Ry, Rz,
                   τxx, τyy, τzz, τxy, τxz, τyz, θ̇,
                   P0, P, T, Qx, Qy, Qz, ρgα, η, δ, _dx, _dy, _dz
                   )
    # strain rates + stresses
    @parallel compute_τ!(P, τxx, τyy, τzz, τxy, τxz, τyz, P0, θ̇, Vx, Vy, Vz, η, δ, _dx, _dy, _dz)
    # compute residual
    @parallel compute_R!(Rx, Ry, Rz, τxx, τyy, τzz, τxy, τxz, τyz, P, T, ρgα, _dx, _dy, _dz)
    # update search vector and solution
    α = 0.99 * (1 + β)
    @parallel update_D!(Dx, Dy, Dz, Vx, Vy, Vz, Rx, Ry, Rz, Qx, Qy, Qz, β, α)
    # boundary conditions
    @parallel boundary_V!(Vx, Vy, Vz)
    return
end

@views function boundary_condition_T!(T, ΔT)
    @. T[:, 1, :] = ΔT / 2
    @. T[:, end, :] = -ΔT / 2
    @. T[1, :, :] = T[2, :, :]
    @. T[end, :, :] = T[end-1, :, :]
    @. T[:, :, 1] = T[:, :, 2]
    @. T[:, :, end] = T[:, :, end-1]
    return
end

# Optional keywords (defaults = the standard run): Ra and box size lx, ly, lz [m]; εtol = Stokes tolerance;
# T_init(xc, yc, zc) -> initial temperature array (default: random noise); callback(it, t, T, Vx, Vy, Vz) is called
# every time step after the Stokes solve (returning :stop ends the time loop). Used by benchmark/tolerance_study.jl.
@views function free_convection_3d(; nx=50, ny=30, nz=20, nt=1000,
    do_visu=true, output_convergence=false, niter_debug=10,save_to="", do_benchmark=false,
    Ra=1e6, lx=20.0, ly=10.0, lz=10.0, εtol=1e-8, T_init=nothing, callback=nothing)
    # physics (Ra = ρgα * ΔT * ly^3  / λ_ρCp / η)
    ρgα = 1.0                      # hydrostatic gradient
    ΔT = 1.0                      # temperature anomaly
    η = 1.0                      # fluid viscosity
    λ_ρCp = ρgα * ΔT * ly^3 / Ra / η # thermal diffusivity
    # numerics
    nvis = 5
    nph = 80  # coarse grids may need more than 20 pressure corrections
    niter = 20nx
    nchck = 1nx
    ndrel = 10
    β = 0.8
    # preprocessing
    dx = lx / nx
    dy = ly / ny
    dz = lz / nz
    _dx, _dy, _dz = 1.0 / dx, 1.0 / dy ,  1.0 / dz
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    zc = LinRange(-lz/2+dz/2, lz/2-dz/2, nz)
    # Powell-Hestenes parameter
    δ = 8η # currently best convergence time after several tests
    # preconditioner: 2 / Gershgorin row sum of the Stokes operator
    Qx = inv(4η*_dx^2 + 2η*_dy^2 + 2η*_dz^2 + 2δ*_dx^2 + 2(η + δ)*_dx*_dy + 2(η + δ)*_dx*_dz)
    Qy = inv(2η*_dx^2 + 4η*_dy^2 + 2η*_dz^2 + 2δ*_dy^2 + 2(η + δ)*_dx*_dy + 2(η + δ)*_dy*_dz)
    Qz = inv(2η*_dx^2 + 2η*_dy^2 + 4η*_dz^2 + 2δ*_dz^2 + 2(η + δ)*_dx*_dz + 2(η + δ)*_dy*_dz)
    # initialisation
    P = @zeros(nx, ny, nz)     # pressure
    P0 = @zeros(nx, ny, nz)     # pressure history
    Vx = @zeros(nx+1, ny, nz)   # x-velocity
    Vy = @zeros(nx, ny+1, nz)   # y-velocity
    Vz = @zeros(nx, ny, nz+1)   # z-velocity
    Dx = @zeros(nx-1, ny-2, nz-2) # x-direction search vector
    Dy = @zeros(nx-2, ny-1, nz-2) # y-direction search vector
    Dz = @zeros(nx-2, ny-2, nz-1) # z-direction search vector
    Rx = @zeros(nx-1, ny-2, nz-2) # x-momentum residual
    Ry = @zeros(nx-2, ny-1, nz-2) # y-momentum residual
    Rz = @zeros(nx-2, ny-2, nz-1) # z-momentum residual
    Zx = @zeros(nx-1, ny-2, nz-2) # preconditioned residual x
    Zy = @zeros(nx-2, ny-1, nz-2) # preconditioned residual y
    Zz = @zeros(nx-2, ny-2, nz-1) # preconditioned residual z
    Zx0 = @zeros(nx-1, ny-2, nz-2) # preconditioned residual history x
    Zy0 = @zeros(nx-2, ny-1, nz-2) # preconditioned residual history y
    Zz0 = @zeros(nx-2, ny-2, nz-1) # preconditioned residual history z
    # strain rates (only the divergence is stored, the rest is fused into compute_τ!)
    θ̇ = @zeros(nx, ny, nz)     # velocity divergence
    # deviatoric stresses
    τxx = @zeros(nx, ny-2, nz-2)
    τyy = @zeros(nx-2, ny, nz-2)
    τzz = @zeros(nx-2, ny-2, nz)
    τxy = @zeros(nx-1, ny-1, nz-2)
    τxz = @zeros(nx-1, ny-2, nz-1)
    τyz = @zeros(nx-2, ny-1, nz-1)
    # temperature
    T = Data.Array(T_init === nothing ? ΔT .* (rand(nx, ny, nz) .- 0.5) : T_init(xc, yc, zc))
    boundary_condition_T!(T,ΔT)
    # heat diffusion flux
    qTx = @zeros(nx-1, ny-2, nz-2)
    qTy = @zeros(nx-2, ny-1, nz-2)
    qTz = @zeros(nx-2, ny-2, nz-1)
    # upwind advection fluxes
    Fxr = @zeros(nx-2, ny-2, nz-2)
    Fxl = @zeros(nx-2, ny-2, nz-2)
    Fyr = @zeros(nx-2, ny-2, nz-2)
    Fyl = @zeros(nx-2, ny-2, nz-2)
    Fzr = @zeros(nx-2, ny-2, nz-2)
    Fzl = @zeros(nx-2, ny-2, nz-2)
    # effective main memory traffic per iteration [GB], course convention:
    # unknown fields (read + write) count 2x: Vx, Vy, Vz, Dx, Dy, Dz; known fields (read only) count 1x: P0, T
    A_eff = sizeof(PRECISION) / 1e9 * (2 * (length(Vx)+length(Vy)+length(Vz)+length(Dx)+length(Dy)+length(Dz))
        + 1 * (length(P0)+length(T)))
    # benchmark one compute! iteration with BenchmarkTools
    if do_benchmark
        β = 0.8
        t_it = @belapsed compute!($β, $Vx, $Vy, $Vz, $Dx, $Dy, $Dz, $Rx, $Ry, $Rz,
                                  $τxx, $τyy, $τzz, $τxy, $τxz, $τyz, $θ̇,
                                  $P0, $P, $T, $Qx, $Qy, $Qz, $ρgα, $η, $δ, $_dx, $_dy, $_dz)
        T_eff = A_eff / t_it
        @printf("BenchmarkTools: t_it = %1.3e s, T_eff = %1.2f GB/s\n", t_it, T_eff)
        return (t_it = t_it, T_eff = T_eff, A_eff = A_eff)
    end
    # make figure
    if do_visu
        fig = Figure()
        ax = Axis(fig[1, 1]; aspect=DataAspect())
        plt = heatmap!(ax, yc, zc, Array(T)[nx÷2, :, :]; colorrange=(-ΔT/2, ΔT/2), colormap=Reverse(:roma))
        # make animation
        anim = VideoStream(fig)
    end
    # Save
    if save_to=="pvd"
        mkpath("out/free_convection_3d_xpu")
        pvd = paraview_collection("out/free_convection_3d_xpu/free_convection_3d_xpu")
    end

    t = 0.0
    residual = divergence = Inf
    failed_steps = 0
    niter_tot = 0   # total number of pseudo-transient iterations over the whole run
    # total wall time of the physical time loop
    t_tic = Base.time()
    # time loop
    for it in 1:nt
        if it%niter_debug==0 @printf("it = %d\n", it) end
        for iph in 1:nph
            @. P0 = P
            # iteration loop
            for iter in 1:niter
                compute!(β, Vx, Vy, Vz, Dx, Dy, Dz, Rx, Ry, Rz,
                         τxx, τyy, τzz, τxy, τxz, τyz, θ̇,
                         P0, P, T, Qx, Qy, Qz, ρgα, η, δ, _dx, _dy, _dz)
                niter_tot += 1
                # check convergence
                if iter % nchck == 0
                    residual = max(maximum(abs, Rx), maximum(abs, Ry), maximum(abs, Rz))
                    isfinite(residual) || error("Non-finite momentum residual at step $it")
                    if residual < εtol
                        if output_convergence @printf("  converged in %.1f × N iterations\n", iter / nx) end
                        break
                    end
                end

                if iter % ndrel == 0
                    @. Zx0 = Zx
                    @. Zy0 = Zy
                    @. Zz0 = Zz
                end
                # preconditioned residual (only needed for the β update, i.e. now and one iteration before)
                if iter % ndrel == 0 || (iter + 1) % ndrel == 0
                    @parallel precondition!(Zx, Zy, Zz, Rx, Ry, Rz, Qx, Qy, Qz)
                end
                # update β
                if iter % ndrel == 0
                    @. Zx0 = Zx - Zx0
                    @. Zy0 = Zy - Zy0
                    @. Zz0 = Zz - Zz0
                    numerator = dot(Dx, Zx0) + dot(Dy, Zy0) + dot(Dz, Zz0)
                    denominator = dot(Dx, Dx) + dot(Dy, Dy) + dot(Dz, Dz)
                    β = damping(β, numerator, denominator)
                end
            end
            # check PH convergence
            divergence = maximum(abs, θ̇)
            isfinite(divergence) || error("Non-finite divergence at step $it")
            if max(residual, divergence) < εtol
                if it%niter_debug==0 @printf(" converged in %d PH iterations\n", iph) end
                break
            end
        end
        if max(residual, divergence) >= εtol
            failed_steps += 1
            if failed_steps == 1
                @warn "Stokes iteration limit reached" it residual divergence εtol
            end
        end
        if callback !== nothing && callback(it, t, T, Vx, Vy, Vz) === :stop break end
        Δta = advection_dt(maximum(abs, Vx) / dx, maximum(abs, Vy) / dy, maximum(abs, Vz) / dz)
        Δtd = min(dx, dy, dz)^2 / λ_ρCp / 6.1
        Δt = min(Δta, Δtd)
        t+=Δt
        # advection step
        @parallel (1:nx-2, 1:ny-2, 1:nz-2) compute_F!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Vx, Vy, Vz)
        @parallel advection_step!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Δt, _dx, _dy, _dz)
        # Refresh insulating faces from the advected interior before taking gradients.
        boundary_condition_T!(T, ΔT)
        # heat diffusion flux
        @parallel compute_qT!(qTx, qTy, qTz, T, λ_ρCp, _dx, _dy, _dz)
        # diffusion step
        @parallel diffusion_step!(T, qTx, qTy, qTz, Δt, _dx, _dy, _dz)
        # boundary conditions
        boundary_condition_T!(T, ΔT)
        # update figures
        if do_visu && (it % nvis == 0 || it == nt)
            plt[3] = Array(T)[nx÷2, :, :]
            recordframe!(anim)
        end

        # Save result
        if save_to == "pvd"
            vtk_grid("out/free_convection_3d_xpu/T_$(lpad(it,4,'0'))", xc, yc, zc) do vtk
                vtk["T"] = Array(T)
                pvd[t] = vtk
            end
        end

    end
    @static if USE_GPU CUDA.synchronize() end
    t_toc = Base.time() - t_tic
    @printf("Total time = %1.3f s (nt = %d, nx = %d, ny = %d, nz = %d)\n", t_toc, nt, nx, ny, nz)
    # wall-clock T_eff: includes everything in the time loop (reductions, β updates, T update, I/O)
    T_eff_wall = A_eff * niter_tot / t_toc
    @printf("Iterations = %d (%.1f per time step), wall time per iteration = %1.3e s, T_eff (wall) = %1.2f GB/s\n",
            niter_tot, niter_tot / nt, t_toc / niter_tot, T_eff_wall)
    # Save result
    if do_visu
        mkpath("out")
        save(joinpath("out", "free_convection_3d_xpu.mp4"), anim)
    end
    if save_to == "pvd" vtk_save(pvd) end
    return (t_total = t_toc, niter_tot = niter_tot, t_it_wall = t_toc / niter_tot, T_eff_wall = T_eff_wall,
            time = t, residual = residual, divergence = divergence, failed_steps = failed_steps,
            converged = failed_steps == 0,
            A_eff = A_eff, T = Array(T))
end
````

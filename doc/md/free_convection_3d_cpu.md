# 3D convection in Julia

[Project](../../README.md) · [Julia source](../../examples/free_convection_3d_cpu.jl) · [Run guide](../setup.md)

````julia
# Plain Julia extension of the 2D course example to three dimensions.
using Printf
using LinearAlgebra
using Random

const USE_VISU = parse(Bool, get(ENV, "USE_VISU", "true"))
if USE_VISU
    using CairoMakie
end
include(joinpath(@__DIR__, "..", "src", "numerics.jl"))

@views function temperature_bc_3d!(T, ΔT)
    @. T[:, 1, :] = ΔT / 2
    @. T[:, end, :] = -ΔT / 2
    @. T[1, :, :] = T[2, :, :]
    @. T[end, :, :] = T[end-1, :, :]
    @. T[:, :, 1] = T[:, :, 2]
    @. T[:, :, end] = T[:, :, end-1]
    return nothing
end
````

    free_convection_3d(; nx=50, ny=30, nz=20, nt=1000, do_visu=USE_VISU, seed=1234)

Run the 3D CPU example and return the final temperature field. With plotting
enabled, the run saves the central x–y slice to `out/free_convection_3d_cpu.mp4`.
Set `USE_VISU=false` before loading this file to skip CairoMakie.

````julia
@views function free_convection_3d(; nx=50, ny=30, nz=20, nt=1000, do_visu=USE_VISU, seed=1234)
    do_visu && !USE_VISU && throw(ArgumentError("Set USE_VISU=true to enable plotting"))
    min(nx, ny, nz) ≥ 3 && nt > 0 || throw(ArgumentError("Use at least 3 cells per axis and nt > 0"))
    # physics
    lx = 20.0                     # m
    ly = 10.0                     # m
    lz = 10.0                     # m
    Ra = 1e6                      # Ra = ρgα * ΔT * ly^3  / λ_ρCp / η
    ρgα = 1.0                      # hydrostatic gradient
    ΔT = 1.0                      # temperature anomaly
    η = 1.0                      # fluid viscosity
    λ_ρCp = ρgα * ΔT * ly^3 / Ra / η # thermal diffusivity
    # numerics
    nvis = 5
    εtol = 1e-8
    nph = 80
    niter = 20nx
    nchck = nx
    ndrel = 10
    β = 0.8
    # preprocessing
    dx = lx / nx
    dy = ly / ny
    dz = lz / nz
    _dx, _dy, _dz = inv(dx), inv(dy), inv(dz)
    # Powell-Hestenes parameter
    δ = 10η
    # preconditioner: 2 / Gershgorin row sum of the Stokes operator
    Qx = inv(4η*_dx^2 + 2η*_dy^2 + 2η*_dz^2 + 2δ*_dx^2 + 2(η + δ)*_dx*_dy + 2(η + δ)*_dx*_dz)
    Qy = inv(2η*_dx^2 + 4η*_dy^2 + 2η*_dz^2 + 2δ*_dy^2 + 2(η + δ)*_dx*_dy + 2(η + δ)*_dy*_dz)
    Qz = inv(2η*_dx^2 + 2η*_dy^2 + 4η*_dz^2 + 2δ*_dz^2 + 2(η + δ)*_dx*_dz + 2(η + δ)*_dy*_dz)
    # initialisation
    P = zeros(nx, ny, nz)     # pressure
    P0 = zeros(nx, ny, nz)     # pressure history
    Vx = zeros(nx+1, ny, nz)   # x-velocity
    Vy = zeros(nx, ny+1, nz)   # y-velocity
    Vz = zeros(nx, ny, nz+1)   # z-velocity
    Dx = zeros(nx-1, ny-2, nz-2) # x-direction search vector
    Dy = zeros(nx-2, ny-1, nz-2) # y-direction search vector
    Dz = zeros(nx-2, ny-2, nz-1) # z-direction search vector
    Rx = zeros(nx-1, ny-2, nz-2) # x-momentum residual
    Ry = zeros(nx-2, ny-1, nz-2) # y-momentum residual
    Rz = zeros(nx-2, ny-2, nz-1) # z-momentum residual
    Zx = zeros(nx-1, ny-2, nz-2) # preconditioned residual x
    Zy = zeros(nx-2, ny-1, nz-2) # preconditioned residual y
    Zz = zeros(nx-2, ny-2, nz-1) # preconditioned residual z
    Zx0 = zeros(nx-1, ny-2, nz-2) # preconditioned residual history x
    Zy0 = zeros(nx-2, ny-1, nz-2) # preconditioned residual history y
    Zz0 = zeros(nx-2, ny-2, nz-1) # preconditioned residual history z
    # strain rates
    θ̇ = zeros(nx, ny, nz)     # velocity divergence
    ε̇xx = zeros(nx, ny, nz)
    ε̇yy = zeros(nx, ny, nz)
    ε̇zz = zeros(nx, ny, nz)
    ε̇xy = zeros(nx-1, ny-1, nz)
    ε̇xz = zeros(nx-1, ny, nz-1)
    ε̇yz = zeros(nx, ny-1, nz-1)
    # deviatoric stresses
    τxx = zeros(nx, ny-2, nz-2)
    τyy = zeros(nx-2, ny, nz-2)
    τzz = zeros(nx-2, ny-2, nz)
    τxy = zeros(nx-1, ny-1, nz-2)
    τxz = zeros(nx-1, ny-2, nz-1)
    τyz = zeros(nx-2, ny-1, nz-1)
    # temperature
    T = ΔT .* (rand(Xoshiro(seed), nx, ny, nz) .- 0.5)
    temperature_bc_3d!(T, ΔT)
    # heat diffusion flux
    qTx = zeros(nx-1, ny-2, nz-2)
    qTy = zeros(nx-2, ny-1, nz-2)
    qTz = zeros(nx-2, ny-2, nz-1)
    # upwind advection fluxes
    Fxr = zeros(nx-2, ny-2, nz-2)
    Fxl = zeros(nx-2, ny-2, nz-2)
    Fyr = zeros(nx-2, ny-2, nz-2)
    Fyl = zeros(nx-2, ny-2, nz-2)
    Fzr = zeros(nx-2, ny-2, nz-2)
    Fzl = zeros(nx-2, ny-2, nz-2)
    if do_visu
        xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
        yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
        k = cld(nz, 2)
        fig = Figure()
        ax = Axis(fig[1, 1]; aspect=DataAspect(), xlabel="x [m]", ylabel="y [m]")
        plt = heatmap!(ax, xc, yc, T[:, :, k]; colorrange=(-ΔT/2, ΔT/2), colormap=Reverse(:roma))
        Colorbar(fig[1, 2], plt; label="Temperature anomaly")
        anim = VideoStream(fig)
    end
    # time loop
    for it in 1:nt
        for iph in 1:nph
            @. P0 = P
            momentum = Inf
            # iteration loop
            for iter in 1:niter
                # update solution
                α = 0.99 * (1 + β)
                @. Vx[2:(end-1), 2:(end-1), 2:(end-1)] += α * Dx
                @. Vy[2:(end-1), 2:(end-1), 2:(end-1)] += α * Dy
                @. Vz[2:(end-1), 2:(end-1), 2:(end-1)] += α * Dz
                # boundary conditions
                @. Vx[:, 1, :] = Vx[:, 2, :]
                @. Vx[:, end, :] = Vx[:, end-1, :]
                @. Vx[:, :, 1] = Vx[:, :, 2]
                @. Vx[:, :, end] = Vx[:, :, end-1]
                @. Vy[1, :, :] = Vy[2, :, :]
                @. Vy[end, :, :] = Vy[end-1, :, :]
                @. Vy[:, :, 1] = Vy[:, :, 2]
                @. Vy[:, :, end] = Vy[:, :, end-1]
                @. Vz[1, :, :] = Vz[2, :, :]
                @. Vz[end, :, :] = Vz[end-1, :, :]
                @. Vz[:, 1, :] = Vz[:, 2, :]
                @. Vz[:, end, :] = Vz[:, end-1, :]
                # strain rates
                @. ε̇xx = (Vx[2:end, :, :] - Vx[1:(end-1), :, :]) / dx
                @. ε̇yy = (Vy[:, 2:end, :] - Vy[:, 1:(end-1), :]) / dy
                @. ε̇zz = (Vz[:, :, 2:end] - Vz[:, :, 1:(end-1)]) / dz
                @. ε̇xy = 0.5 * ((Vx[2:(end-1), 2:end, :] - Vx[2:(end-1), 1:(end-1), :]) / dy + (Vy[2:end, 2:(end-1), :] - Vy[1:(end-1), 2:(end-1), :]) / dx)  # (nx-1, ny-1, nz)
                @. ε̇xz = 0.5 * ((Vx[2:(end-1), :, 2:end] - Vx[2:(end-1), :, 1:(end-1)]) / dz + (Vz[2:end, :, 2:(end-1)] - Vz[1:(end-1), :, 2:(end-1)]) / dx)  # (nx-1, ny, nz-1)
                @. ε̇yz = 0.5 * ((Vy[:, 2:(end-1), 2:end] - Vy[:, 2:(end-1), 1:(end-1)]) / dz + (Vz[:, 2:end, 2:(end-1)] - Vz[:, 1:(end-1), 2:(end-1)]) / dy)  # (nx, ny-1, nz-1)
                @. θ̇ = ε̇xx + ε̇yy + ε̇zz
                # stresses
                @. P = P0 - δ * θ̇
                @. τxx = 2η * ε̇xx[:, 2:(end-1), 2:(end-1)]
                @. τyy = 2η * ε̇yy[2:(end-1), :, 2:(end-1)]
                @. τzz = 2η * ε̇zz[2:(end-1), 2:(end-1), :]
                @. τxy = 2η * ε̇xy[:, :, 2:(end-1)]
                @. τxz = 2η * ε̇xz[:, 2:(end-1), :]
                @. τyz = 2η * ε̇yz[2:(end-1), :, :]
                # compute residual
                @. Rx = (τxx[2:end, :, :] - τxx[1:(end-1), :, :]) / dx +
                    (τxy[:, 2:end, :] - τxy[:, 1:(end-1), :]) / dy +
                    (τxz[:, :, 2:end] - τxz[:, :, 1:(end-1)]) / dz -
                    (P[2:end, 2:(end-1), 2:(end-1)] - P[1:(end-1), 2:(end-1), 2:(end-1)]) / dx

                @. Ry = (τyy[:, 2:end, :] - τyy[:, 1:(end-1), :]) / dy +
                    (τxy[2:end, :, :] - τxy[1:(end-1), :, :]) / dx +
                    (τyz[:, :, 2:end] - τyz[:, :, 1:(end-1)]) / dz -
                    (P[2:(end-1), 2:end, 2:(end-1)] - P[2:(end-1), 1:(end-1), 2:(end-1)]) / dy + ρgα * (T[2:(end-1), 1:(end-1), 2:(end-1)] + T[2:(end-1), 2:end, 2:(end-1)]) / 2

                @. Rz = (τzz[:, :, 2:end] - τzz[:, :, 1:(end-1)]) / dz +
                    (τxz[2:end, :, :] - τxz[1:(end-1), :, :]) / dx +
                    (τyz[:, 2:end, :] - τyz[:, 1:(end-1), :]) / dy -
                    (P[2:(end-1), 2:(end-1), 2:end] - P[2:(end-1), 2:(end-1), 1:(end-1)]) / dz
                # check convergence
                if iter % nchck == 0
                    momentum = max(maximum(abs, Rx), maximum(abs, Ry), maximum(abs, Rz))
                    isfinite(momentum) || error("Non-finite momentum residual at step $it")
                    momentum < εtol && break
                end
                # save old residual
                if iter % ndrel == 0
                    @. Zx0 = Zx
                    @. Zy0 = Zy
                    @. Zz0 = Zz
                end
                # preconditioned residual
                @. Zx = Qx * Rx
                @. Zy = Qy * Ry
                @. Zz = Qz * Rz
                # update β
                if iter % ndrel == 0
                    @. Zx0 = Zx - Zx0
                    @. Zy0 = Zy - Zy0
                    @. Zz0 = Zz - Zz0
                    β = damping(β, dot(Dx, Zx0) + dot(Dy, Zy0) + dot(Dz, Zz0),
                                dot(Dx, Dx) + dot(Dy, Dy) + dot(Dz, Dz))
                end
                # update search vector
                @. Dx = Dx * β + Zx
                @. Dy = Dy * β + Zy
                @. Dz = Dz * β + Zz
            end
            # check PH convergence
            divergence = maximum(abs, θ̇)
            if max(momentum, divergence) < εtol
                @printf("Step %d converged in %d PH iterations\n", it, iph)
                break
            elseif iph == nph
                error("Stokes solve failed at step $it (momentum=$momentum, divergence=$divergence)")
            end
        end
        Δta = advection_dt(maximum(abs, Vx) / dx, maximum(abs, Vy) / dy, maximum(abs, Vz) / dz)
        Δtd = min(dx, dy, dz)^2 / λ_ρCp / 6.1
        Δt = min(Δta, Δtd)
        # advection step
        @. Fxr = max(Vx[3:(end-1), 2:(end-1), 2:(end-1)], 0) * T[2:(end-1), 2:(end-1), 2:(end-1)] + min(Vx[3:(end-1), 2:(end-1), 2:(end-1)], 0) * T[3:end, 2:(end-1), 2:(end-1)]
        @. Fxl = max(Vx[2:(end-2), 2:(end-1), 2:(end-1)], 0) * T[1:(end-2), 2:(end-1), 2:(end-1)] + min(Vx[2:(end-2), 2:(end-1), 2:(end-1)], 0) * T[2:(end-1), 2:(end-1), 2:(end-1)]
        @. Fyr = max(Vy[2:(end-1), 3:(end-1), 2:(end-1)], 0) * T[2:(end-1), 2:(end-1), 2:(end-1)] + min(Vy[2:(end-1), 3:(end-1), 2:(end-1)], 0) * T[2:(end-1), 3:end, 2:(end-1)]
        @. Fyl = max(Vy[2:(end-1), 2:(end-2), 2:(end-1)], 0) * T[2:(end-1), 1:(end-2), 2:(end-1)] + min(Vy[2:(end-1), 2:(end-2), 2:(end-1)], 0) * T[2:(end-1), 2:(end-1), 2:(end-1)]
        @. Fzr = max(Vz[2:(end-1), 2:(end-1), 3:(end-1)], 0) * T[2:(end-1), 2:(end-1), 2:(end-1)] + min(Vz[2:(end-1), 2:(end-1), 3:(end-1)], 0) * T[2:(end-1), 2:(end-1), 3:end]
        @. Fzl = max(Vz[2:(end-1), 2:(end-1), 2:(end-2)], 0) * T[2:(end-1), 2:(end-1), 1:(end-2)] + min(Vz[2:(end-1), 2:(end-1), 2:(end-2)], 0) * T[2:(end-1), 2:(end-1), 2:(end-1)]
        @. T[2:(end-1), 2:(end-1), 2:(end-1)] -= Δt * ((Fxr - Fxl) / dx + (Fyr - Fyl) / dy + (Fzr - Fzl) / dz)
        # Refresh the insulating walls before taking temperature gradients.
        temperature_bc_3d!(T, ΔT)
        # heat diffusion flux
        @. qTx = -λ_ρCp * (T[2:end, 2:(end-1), 2:(end-1)] - T[1:(end-1), 2:(end-1), 2:(end-1)]) / dx
        @. qTy = -λ_ρCp * (T[2:(end-1), 2:end, 2:(end-1)] - T[2:(end-1), 1:(end-1), 2:(end-1)]) / dy
        @. qTz = -λ_ρCp * (T[2:(end-1), 2:(end-1), 2:end] - T[2:(end-1), 2:(end-1), 1:(end-1)]) / dz
        # diffusion step
        @. T[2:(end-1), 2:(end-1), 2:(end-1)] -= Δt * ((qTx[2:end, :, :] - qTx[1:(end-1), :, :]) / dx + (qTy[:, 2:end, :] - qTy[:, 1:(end-1), :]) / dy + (qTz[:, :, 2:end] - qTz[:, :, 1:(end-1)]) / dz)
        temperature_bc_3d!(T, ΔT)
        # update figures
        if do_visu && (it % nvis == 0 || it == nt)
            plt[3] = T[:, :, k]
            recordframe!(anim)
        end
    end
    if do_visu
        mkpath("out")
        save(joinpath("out", "free_convection_3d_cpu.mp4"), anim)
    end
    return T
end

if abspath(PROGRAM_FILE) == @__FILE__
    free_convection_3d(nt=parse(Int, get(ENV, "NT", "1000")))
end
````

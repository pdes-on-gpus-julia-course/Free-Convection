# 2D convection in Julia

[Project](../../README.md) · [Julia source](../../examples/free_convection_2d.jl) · [Run guide](../setup.md)

````julia
# Plain Julia version of the course's 2D free-convection template.
using Printf
using LinearAlgebra
using Random

const USE_VISU = parse(Bool, get(ENV, "USE_VISU", "true"))
if USE_VISU
    using CairoMakie
end
include(joinpath(@__DIR__, "..", "src", "numerics.jl"))

@views function temperature_bc_2d!(T, ΔT)
    @. T[:, 1] = ΔT / 2
    @. T[:, end] = -ΔT / 2
    @. T[1, :] = T[2, :]
    @. T[end, :] = T[end-1, :]
    return nothing
end
````

    free_convection_2d(; nx=100, ny=50, nt=1000, do_visu=USE_VISU, seed=1234)

Run the 2D CPU example and return the final temperature field. With plotting
enabled, the run also saves the temperature evolution to `out/free_convection_2d.mp4`.
Set `USE_VISU=false` before loading this file to skip CairoMakie.

````julia
@views function free_convection_2d(; nx=100, ny=50, nt=1000, do_visu=USE_VISU, seed=1234)
    do_visu && !USE_VISU && throw(ArgumentError("Set USE_VISU=true to enable plotting"))
    min(nx, ny) ≥ 3 && nt > 0 || throw(ArgumentError("Use at least 3 cells per axis and nt > 0"))
    # physics
    lx = 20.0                     # m
    ly = 10.0                     # m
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
    # Powell-Hestenes parameter
    δ = 10η
    # preconditioner: 2 / Gershgorin row sum of the Stokes operator
    Qx = inv(4η / dx^2 + 2η / dy^2 + 2δ / dx^2 + 2(η + δ) / (dx * dy))
    Qy = inv(2η / dx^2 + 4η / dy^2 + 2δ / dy^2 + 2(η + δ) / (dx * dy))
    # initialisation
    P = zeros(nx, ny)     # pressure
    P0 = zeros(nx, ny)     # pressure history
    Vx = zeros(nx+1, ny)   # x-velocity
    Vy = zeros(nx, ny+1)   # y-velocity
    Dx = zeros(nx-1, ny-2) # x-direction search vector
    Dy = zeros(nx-2, ny-1) # y-direction search vector
    Rx = zeros(nx-1, ny-2) # x-momentum residual
    Ry = zeros(nx-2, ny-1) # y-momentum residual
    Zx = zeros(nx-1, ny-2) # preconditioned residual x
    Zy = zeros(nx-2, ny-1) # preconditioned residual y
    Zx0 = zeros(nx-1, ny-2) # preconditioned residual history x
    Zy0 = zeros(nx-2, ny-1) # preconditioned residual history y
    # strain rates
    θ̇ = zeros(nx, ny)     # velocity divergence
    ε̇xx = zeros(nx, ny)
    ε̇yy = zeros(nx, ny)
    ε̇xy = zeros(nx-1, ny-1)
    # deviatoric stresses
    τxx = zeros(nx, ny-2)
    τyy = zeros(nx-2, ny)
    τxy = zeros(nx-1, ny-1)
    # temperature
    T = ΔT .* (rand(Xoshiro(seed), nx, ny) .- 0.5)
    temperature_bc_2d!(T, ΔT)
    # heat diffusion flux
    qTx = zeros(nx-1, ny-2)
    qTy = zeros(nx-2, ny-1)
    # upwind advection fluxes
    Fxr = zeros(nx-2, ny-2)
    Fxl = zeros(nx-2, ny-2)
    Fyr = zeros(nx-2, ny-2)
    Fyl = zeros(nx-2, ny-2)
    if do_visu
        xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
        yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
        fig = Figure()
        ax = Axis(fig[1, 1]; aspect=DataAspect(), xlabel="x [m]", ylabel="y [m]")
        plt = heatmap!(ax, xc, yc, T; colorrange=(-ΔT/2, ΔT/2), colormap=Reverse(:roma))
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
                @. Vx[2:(end-1), 2:(end-1)] += α * Dx
                @. Vy[2:(end-1), 2:(end-1)] += α * Dy
                # boundary conditions
                @. Vx[:, 1] = Vx[:, 2]
                @. Vx[:, end] = Vx[:, end-1]
                @. Vy[1, :] = Vy[2, :]
                @. Vy[end, :] = Vy[end-1, :]
                # strain rates
                @. ε̇xx = (Vx[2:end, :] - Vx[1:(end-1), :]) / dx
                @. ε̇yy = (Vy[:, 2:end] - Vy[:, 1:(end-1)]) / dy
                @. ε̇xy = 0.5 * ((Vx[2:(end-1), 2:end] - Vx[2:(end-1), 1:(end-1)]) / dy + (Vy[2:end, 2:(end-1)] - Vy[1:(end-1), 2:(end-1)]) / dx)
                @. θ̇ = ε̇xx + ε̇yy
                # stresses
                @. P = P0 - δ * θ̇
                @. τxx = 2η * ε̇xx[:, 2:(end-1)]
                @. τyy = 2η * ε̇yy[2:(end-1), :]
                @. τxy = 2η * ε̇xy
                # compute residual
                @. Rx = (τxx[2:end, :] - τxx[1:(end-1), :]) / dx +
                    (τxy[:, 2:end] - τxy[:, 1:(end-1)]) / dy - (P[2:end, 2:(end-1)] - P[1:(end-1), 2:(end-1)]) / dx

                @. Ry = (τyy[:, 2:end] - τyy[:, 1:(end-1)]) / dy +
                    (τxy[2:end, :] - τxy[1:(end-1), :]) / dx -
                    (P[2:(end-1), 2:end] - P[2:(end-1), 1:(end-1)]) / dy + ρgα * (T[2:(end-1), 1:(end-1)] + T[2:(end-1), 2:end]) / 2
                # check convergence
                if iter % nchck == 0
                    momentum = max(maximum(abs, Rx), maximum(abs, Ry))
                    isfinite(momentum) || error("Non-finite momentum residual at step $it")
                    momentum < εtol && break
                end
                # save old residual
                if iter % ndrel == 0
                    @. Zx0 = Zx
                    @. Zy0 = Zy
                end
                # preconditioned residual
                @. Zx = Qx * Rx
                @. Zy = Qy * Ry
                # update β
                if iter % ndrel == 0
                    @. Zx0 = Zx - Zx0
                    @. Zy0 = Zy - Zy0
                    β = damping(β, dot(Dx, Zx0) + dot(Dy, Zy0), dot(Dx, Dx) + dot(Dy, Dy))
                end
                # update search vector
                @. Dx = Dx * β + Zx
                @. Dy = Dy * β + Zy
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
        Δta = advection_dt(maximum(abs, Vx) / dx, maximum(abs, Vy) / dy, 0.0)
        Δtd = min(dx, dy)^2 / λ_ρCp / 4.1
        Δt = min(Δta, Δtd)
        # advection step
        @. Fxr = max(Vx[3:(end-1), 2:(end-1)], 0) * T[2:(end-1), 2:(end-1)] + min(Vx[3:(end-1), 2:(end-1)], 0) * T[3:end, 2:(end-1)]
        @. Fxl = max(Vx[2:(end-2), 2:(end-1)], 0) * T[1:(end-2), 2:(end-1)] + min(Vx[2:(end-2), 2:(end-1)], 0) * T[2:(end-1), 2:(end-1)]
        @. Fyr = max(Vy[2:(end-1), 3:(end-1)], 0) * T[2:(end-1), 2:(end-1)] + min(Vy[2:(end-1), 3:(end-1)], 0) * T[2:(end-1), 3:end]
        @. Fyl = max(Vy[2:(end-1), 2:(end-2)], 0) * T[2:(end-1), 1:(end-2)] + min(Vy[2:(end-1), 2:(end-2)], 0) * T[2:(end-1), 2:(end-1)]
        @. T[2:(end-1), 2:(end-1)] -= Δt * ((Fxr - Fxl) / dx + (Fyr - Fyl) / dy)
        # Refresh the insulating walls before taking temperature gradients.
        temperature_bc_2d!(T, ΔT)
        # heat diffusion flux
        @. qTx = -λ_ρCp * (T[2:end, 2:(end-1)] - T[1:(end-1), 2:(end-1)]) / dx
        @. qTy = -λ_ρCp * (T[2:(end-1), 2:end] - T[2:(end-1), 1:(end-1)]) / dy
        # diffusion step
        @. T[2:(end-1), 2:(end-1)] -= Δt * ((qTx[2:end, :] - qTx[1:(end-1), :]) / dx + (qTy[:, 2:end] - qTy[:, 1:(end-1)]) / dy)
        temperature_bc_2d!(T, ΔT)
        # update figures
        if do_visu && (it % nvis == 0 || it == nt)
            plt[3] = T
            recordframe!(anim)
        end
    end
    if do_visu
        mkpath("out")
        save(joinpath("out", "free_convection_2d.mp4"), anim)
    end
    return T
end

if abspath(PROGRAM_FILE) == @__FILE__
    free_convection_2d(nt=parse(Int, get(ENV, "NT", "1000")))
end
````

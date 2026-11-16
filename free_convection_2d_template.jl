using CairoMakie
using Printf
using LinearAlgebra

@views function free_convection_2d()
    # physics
    lx = 20.0                     # m
    ly = 10.0                     # m
    Ra = 1e6                      # Ra = ρgα * ΔT * ly^3  / λ_ρCp / η
    ρgα = 1.0                      # hydrostatic gradient
    ΔT = 1.0                      # temperature anomaly
    η = 1.0                      # fluid viscosity
    λ_ρCp = ρgα * ΔT * ly^3 / Ra / η # thermal diffusivity
    # numerics
    nx = 100
    ny = 50
    nt = 1000
    nvis = 5
    εtol = 1e-8
    nph = 20
    niter = 20nx
    nchck = 1nx
    ndrel = 10
    β = 0.8
    # preprocessing
    dx = lx / nx
    dy = ly / ny
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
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
    T = ΔT .* (rand(nx, ny) .- 0.5)
    @. T[:, 1] = ΔT / 2
    @. T[:, end] = -ΔT / 2
    @. T[1, :] = T[2, :]
    @. T[end, :] = T[end-1, :]
    # heat diffusion flux
    qTx = zeros(nx-1, ny-2)
    qTy = zeros(nx-2, ny-1)
    # upwind advection fluxes
    Fxr = zeros(nx-2, ny-2)
    Fxl = zeros(nx-2, ny-2)
    Fyr = zeros(nx-2, ny-2)
    Fyl = zeros(nx-2, ny-2)
    # make figure
    fig = Figure()
    ax = Axis(fig[1, 1]; aspect=DataAspect())
    plt = heatmap!(ax, xc, yc, T; colorrange=(-ΔT/2, ΔT/2), colormap=Reverse(:roma))
    # make animation
    anim = VideoStream(fig)
    # time loop
    for it in 1:nt
        @printf("it = %d\n", it)
        for iph in 1:nph
            @. P0 = P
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
                @. P = P0 - δ * θ̇ # hint: augmented-Lagrangian pressure, computed from P0 and θ̇
                @. τxx = 2η * ε̇xx[:, 2:(end-1)]
                @. τyy = 2η * ε̇yy[2:(end-1), :]
                @. τxy = 2η * ε̇xy
                # compute residual
                @. Rx = (τxx[2:end, :] - τxx[1:(end-1), :]) / dx +
                    (τxy[:, 2:end] - τxy[:, 1:(end-1)]) / dy - (P[2:end, 2:(end-1)] - P[1:(end-1), 2:(end-1)]) / dx

                @. Ry = (τyy[:, 2:end] - τyy[:, 1:(end-1)]) / dy +
                    (τxy[2:end, :] - τxy[1:(end-1), :]) / dx -
                    (P[2:(end-1), 2:end] - P[2:(end-1), 1:(end-1)]) / dy + ρgα * (T[2:(end-1), 1:(end-1)] + T[2:(end-1), 2:end]) / 2
                # @. Ry = ... # hint: the buoyancy term needs T averaged to the Vy locations
                # check convergence
                if iter % nchck == 0
                    err = max(maximum(abs, Rx), maximum(abs, Ry))
                    if err < εtol
                        @printf("  converged in %.1f × N iterations\n", iter / nx)
                        break
                    end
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
                    γ = abs(dot(Dx, Zx0) + dot(Dy, Zy0)) / (dot(Dx, Dx) + dot(Dy, Dy))
                    β = (1 - sqrt(γ))^2
                end
                # update search vector
                @. Dx = Dx * β + Zx
                @. Dy = Dy * β + Zy
            end
            # check PH convergence
            err = maximum(abs, θ̇)
            if err < εtol
                @printf(" converged in %d PH iterations\n", iph)
                break
            end
        end
        Δta = min(dx / maximum(abs, Vx), dy / maximum(abs, Vy)) / 2.1
        Δtd = min(dx, dy)^2 / λ_ρCp / 4.1
        Δt = min(Δta, Δtd)
        # advection step
        # ▷ F_x^r = max(Vx[3:end-1, I], 0)·T[I, I] + min(Vx[3:end-1, I], 0)·T[3:end, I]
        @. Fxr = max(Vx[3:end-1, 2:end-1], 0) * T[2:end-1, 2:end-1] + min(Vx[3:end-1, 2:end-1], 0) * T[3:end, 2:end-1]
        # ▷ F_x^l = max(Vx[2:end-2, I], 0)·T[1:end-2, I] + min(Vx[2:end-2, I], 0)·T[I, I]
        @. Fxl = max(Vx[2:end-2, 2:end-1], 0) * T[1:end-2, 2:end-1] + min(Vx[2:end-2, 2:end-1], 0) * T[2:end-1, 2:end-1]
        # ▷ F_y^r = max(Vy[I, 3:end-1], 0)·T[I, I] + min(Vy[I, 3:end-1], 0)·T[I, 3:end]
        @. Fyr = max(Vy[2:end-1, 3:end-1], 0) * T[2:end-1, 2:end-1] + min(Vy[2:end-1, 3:end-1], 0) * T[2:end-1, 3:end]
        # ▷ F_y^l = max(Vy[I, 2:end-2], 0)·T[I, 1:end-2] + min(Vy[I, 2:end-2], 0)·T[I, I]
        @. Fyl = max(Vy[2:end-1, 2:end-2], 0) * T[2:end-1, 1:end-2] + min(Vy[2:end-1, 2:end-2], 0) * T[2:end-1, 2:end-1]
        # ▷ T[I, I] -= Δt·((F_x^r - F_x^l)/dx + (F_y^r - F_y^l)/dy)  (all fluxes from the old T)
        @. T[2:end-1, 2:end-1] -= Δt * ((Fxr - Fxl) / dx + (Fyr - Fyl) / dy)
        # heat diffusion flux
        # ▷ q_x = -k·(T[2:end, 2:end-1] - T[1:end-1, 2:end-1])/dx  # ▷? k = λ_ρCp (thermal diffusivity)
        @. qTx = -λ_ρCp * (T[2:end, 2:end-1] - T[1:end-1, 2:end-1]) / dx
        # ▷ q_y = -k·(T[2:end-1, 2:end] - T[2:end-1, 1:end-1])/dy
        @. qTy = -λ_ρCp * (T[2:end-1, 2:end] - T[2:end-1, 1:end-1]) / dy
        # diffusion step
        # ▷ T[2:end-1, 2:end-1] -= Δt·((q_x[2:end, :] - q_x[1:end-1, :])/dx + (q_y[:, 2:end] - q_y[:, 1:end-1])/dy)
        @. T[2:end-1, 2:end-1] -= Δt * ((qTx[2:end, :] - qTx[1:end-1, :]) / dx + (qTy[:, 2:end] - qTy[:, 1:end-1]) / dy)
        # boundary conditions
        @. T[:, 1] = ΔT / 2
        @. T[:, end] = -ΔT / 2
        @. T[1, :] = T[2, :]
        @. T[end, :] = T[end-1, :]
        # update figures
        if it % nvis == 0 || it == nt
            plt[3] = T
            recordframe!(anim)
        end
    end
    save("free_convection_2d.mp4", anim)
    return
end

free_convection_2d()

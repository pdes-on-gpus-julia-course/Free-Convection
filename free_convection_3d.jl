using CairoMakie
using Printf
using LinearAlgebra

using Random
Random.seed!(1234)

@views function free_convection_3d()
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
    nx = 50
    ny = 30
    nz = 20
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
    dz = lz / nz
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    zc = LinRange(-lz/2+dz/2, lz/2-dz/2, nz)
    # Powell-Hestenes parameter
    δ = 10η
    # preconditioner: 2 / Gershgorin row sum of the Stokes operator
    Qx = inv(4η / dx^2 + 2η / dy^2 + 2η / dz^2 + 2δ / dx^2 + 2(η + δ) / (dx * dy) + 2(η + δ) / (dx * dz))
    Qy = inv(2η / dx^2 + 4η / dy^2 + 2η / dz^2 + 2δ / dy^2 + 2(η + δ) / (dx * dy) + 2(η + δ) / (dy * dz))
    Qz = inv(2η / dx^2 + 2η / dy^2 + 4η / dz^2 + 2δ / dz^2 + 2(η + δ) / (dx * dz) + 2(η + δ) / (dy * dz))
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
    T = ΔT .* (rand(nx, ny, nz) .- 0.5)
    @views @. T[:, 1, :] = ΔT / 2
    @views @. T[:, end, :] = -ΔT / 2
    @views @. T[1, :, :] = T[2, :, :]
    @views @. T[end, :, :] = T[end-1, :, :]
    @views @. T[:,:,1] = T[:,:,2]
    @views @. T[:,:,end] = T[:,:,end-1]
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
    # make figure
    fig = Figure()
    ax = Axis(fig[1, 1]; aspect=DataAspect())
    plt = heatmap!(ax, yc, zc, T[Int(nx/2), :, :]; colorrange=(-ΔT/2, ΔT/2), colormap=Reverse(:roma))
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
                @. P = P0 - δ * θ̇ # hint: augmented-Lagrangian pressure, computed from P0 and θ̇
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
                    err = max(maximum(abs, Rx), maximum(abs, Ry), maximum(abs, Rz))
                    if err < εtol
                        # @printf("  converged in %.1f × N iterations\n", iter / nx)
                        break
                    end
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
                    γ = abs(dot(Dx, Zx0) + dot(Dy, Zy0) + dot(Dz, Zz0)) / (dot(Dx, Dx) + dot(Dy, Dy) + dot(Dz, Dz))
                    β = (1 - sqrt(γ))^2
                end
                # update search vector
                @. Dx = Dx * β + Zx
                @. Dy = Dy * β + Zy
                @. Dz = Dz * β + Zz
            end
            # check PH convergence
            err = maximum(abs, θ̇)
            if err < εtol
                @printf(" converged in %d PH iterations\n", iph)
                break
            end
        end
        Δta = min(dx / maximum(abs, Vx), dy / maximum(abs, Vy), dz / maximum(abs, Vz)) / 2.1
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
        # heat diffusion flux
        @. qTx = -λ_ρCp * (T[2:end, 2:(end-1), 2:(end-1)] - T[1:(end-1), 2:(end-1), 2:(end-1)]) / dx
        @. qTy = -λ_ρCp * (T[2:(end-1), 2:end, 2:(end-1)] - T[2:(end-1), 1:(end-1), 2:(end-1)]) / dy
        @. qTz = -λ_ρCp * (T[2:(end-1), 2:(end-1), 2:end] - T[2:(end-1), 2:(end-1), 1:(end-1)]) / dz
        # diffusion step
        @. T[2:(end-1), 2:(end-1), 2:(end-1)] -= Δt * ((qTx[2:end, :, :] - qTx[1:(end-1), :, :]) / dx + (qTy[:, 2:end, :] - qTy[:, 1:(end-1), :]) / dy + (qTz[:, :, 2:end] - qTz[:, :, 1:(end-1)]) / dz)
        # boundary conditions
        @. T[:, 1, :] = ΔT / 2
        @. T[:, end, :] = -ΔT / 2
        @. T[1, :, :] = T[2, :, :]
        @. T[end, :, :] = T[end-1, :, :]
        @. T[:, :, 1] = T[:, :, 2]
        @. T[:, :, end] = T[:, :, end-1]
        # update figures
        if it % nvis == 0 || it == nt
            plt[3] = T[Int(nx/2), :, :]
            recordframe!(anim)
        end
    end
    save("free_convection_3d.mp4", anim)
    return
end

free_convection_3d()

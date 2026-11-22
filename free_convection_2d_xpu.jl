using CairoMakie
using Printf
using LinearAlgebra

const USE_GPU = parse(Bool, get(ENV, "USE_GPU", "false"))
@static if USE_GPU
    using CUDA
end

using ParallelStencil
using ParallelStencil.FiniteDifferences2D
@static if USE_GPU
    @init_parallel_stencil(CUDA, Float64, 2, inbounds=true)
else
    @init_parallel_stencil(Threads, Float64, 2, inbounds=false)
end

# boundary conditions
@parallel_indices (iy) function bc_x!(A)
    A[1, iy] = A[2, iy]
    A[end, iy] = A[end-1, iy]
    return
end
@parallel_indices (ix) function bc_y!(A)
    A[ix, 1] = A[ix, 2]
    A[ix, end] = A[ix, end-1]
    return
end
@parallel_indices (ix) function bc_T!(T, ΔT)
    T[ix, 1] = ΔT / 2
    T[ix, end] = -ΔT / 2
    return
end

@parallel function assign!(A, B)
    @all(A) = @all(B)
    return
end
@parallel function update_V!(Vx, Vy, Dx, Dy, α)
    @inn(Vx) = @inn(Vx) + α * @all(Dx)
    @inn(Vy) = @inn(Vy) + α * @all(Dy)
    return
end
@parallel function compute_ε̇!(ε̇xx, ε̇yy, ε̇xy, θ̇, Vx, Vy, _dx, _dy)
    @all(ε̇xx) = @d_xa(Vx) * _dx
    @all(ε̇yy) = @d_ya(Vy) * _dy
    @all(ε̇xy) = 0.5 * (@d_yi(Vx) * _dy + @d_xi(Vy) * _dx)
    @all(θ̇) = @all(ε̇xx) + @all(ε̇yy)
    return
end
@parallel function compute_τ!(P, τxx, τyy, τxy, P0, θ̇, ε̇xx, ε̇yy, ε̇xy, η, δ)
    @all(P) = @all(P0) - δ * @all(θ̇)
    @all(τxx) = 2η * @inn_y(ε̇xx)
    @all(τyy) = 2η * @inn_x(ε̇yy)
    @all(τxy) = 2η * @all(ε̇xy)
    return
end
@parallel function compute_R!(Rx, Ry, τxx, τyy, τxy, P, T, ρgα, _dx, _dy)
    @all(Rx) = @d_xa(τxx) * _dx + @d_ya(τxy) * _dy - @d_xi(P) * _dx
    @all(Ry) = @d_ya(τyy) * _dy + @d_xa(τxy) * _dx - @d_yi(P) * _dy + ρgα * @av_yi(T)
    return
end
@parallel function precondition!(Zx, Zy, Rx, Ry, Qx, Qy)
    @all(Zx) = Qx * @all(Rx)
    @all(Zy) = Qy * @all(Ry)
    return
end
@parallel function diff_Z!(Zx0, Zy0, Zx, Zy)
    @all(Zx0) = @all(Zx) - @all(Zx0)
    @all(Zy0) = @all(Zy) - @all(Zy0)
    return
end
@parallel function update_D!(Dx, Dy, Zx, Zy, β)
    @all(Dx) = @all(Dx) * β + @all(Zx)
    @all(Dy) = @all(Dy) * β + @all(Zy)
    return
end
@parallel_indices (ix, iy) function compute_F!(Fxr, Fxl, Fyr, Fyl, T, Vx, Vy)
    Fxr[ix, iy] = max(Vx[ix+2, iy+1], 0.0) * T[ix+1, iy+1] + min(Vx[ix+2, iy+1], 0.0) * T[ix+2, iy+1]
    Fxl[ix, iy] = max(Vx[ix+1, iy+1], 0.0) * T[ix, iy+1] + min(Vx[ix+1, iy+1], 0.0) * T[ix+1, iy+1]
    Fyr[ix, iy] = max(Vy[ix+1, iy+2], 0.0) * T[ix+1, iy+1] + min(Vy[ix+1, iy+2], 0.0) * T[ix+1, iy+2]
    Fyl[ix, iy] = max(Vy[ix+1, iy+1], 0.0) * T[ix+1, iy] + min(Vy[ix+1, iy+1], 0.0) * T[ix+1, iy+1]
    return
end
@parallel function advection_step!(T, Fxr, Fxl, Fyr, Fyl, Δt, _dx, _dy)
    @inn(T) = @inn(T) - Δt * ((@all(Fxr) - @all(Fxl)) * _dx + (@all(Fyr) - @all(Fyl)) * _dy)
    return
end
@parallel function compute_qT!(qTx, qTy, T, λ_ρCp, _dx, _dy)
    @all(qTx) = -λ_ρCp * @d_xi(T) * _dx
    @all(qTy) = -λ_ρCp * @d_yi(T) * _dy
    return
end
@parallel function diffusion_step!(T, qTx, qTy, Δt, _dx, _dy)
    @inn(T) = @inn(T) - Δt * (@d_xa(qTx) * _dx + @d_ya(qTy) * _dy)
    return
end

@views function free_convection_2d(; nx=100, ny=50, nt=1000, do_visu=true)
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
    nph = 20
    niter = 20nx
    nchck = 1nx
    ndrel = 10
    β = 0.8
    # preprocessing
    dx = lx / nx
    dy = ly / ny
    _dx, _dy = 1.0 / dx, 1.0 / dy
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    # Powell-Hestenes parameter
    δ = 10η
    # preconditioner: 2 / Gershgorin row sum of the Stokes operator
    Qx = inv(4η / dx^2 + 2η / dy^2 + 2δ / dx^2 + 2(η + δ) / (dx * dy))
    Qy = inv(2η / dx^2 + 4η / dy^2 + 2δ / dy^2 + 2(η + δ) / (dx * dy))
    # initialisation
    P = @zeros(nx, ny)     # pressure
    P0 = @zeros(nx, ny)     # pressure history
    Vx = @zeros(nx+1, ny)   # x-velocity
    Vy = @zeros(nx, ny+1)   # y-velocity
    Dx = @zeros(nx-1, ny-2) # x-direction search vector
    Dy = @zeros(nx-2, ny-1) # y-direction search vector
    Rx = @zeros(nx-1, ny-2) # x-momentum residual
    Ry = @zeros(nx-2, ny-1) # y-momentum residual
    Zx = @zeros(nx-1, ny-2) # preconditioned residual x
    Zy = @zeros(nx-2, ny-1) # preconditioned residual y
    Zx0 = @zeros(nx-1, ny-2) # preconditioned residual history x
    Zy0 = @zeros(nx-2, ny-1) # preconditioned residual history y
    # strain rates
    θ̇ = @zeros(nx, ny)     # velocity divergence
    ε̇xx = @zeros(nx, ny)
    ε̇yy = @zeros(nx, ny)
    ε̇xy = @zeros(nx-1, ny-1)
    # deviatoric stresses
    τxx = @zeros(nx, ny-2)
    τyy = @zeros(nx-2, ny)
    τxy = @zeros(nx-1, ny-1)
    # temperature
    T = Data.Array(ΔT .* (rand(nx, ny) .- 0.5))
    @parallel (1:nx) bc_T!(T, ΔT)
    @parallel (1:ny) bc_x!(T)
    # heat diffusion flux
    qTx = @zeros(nx-1, ny-2)
    qTy = @zeros(nx-2, ny-1)
    # upwind advection fluxes
    Fxr = @zeros(nx-2, ny-2)
    Fxl = @zeros(nx-2, ny-2)
    Fyr = @zeros(nx-2, ny-2)
    Fyl = @zeros(nx-2, ny-2)
    if do_visu
        # make figure
        fig = Figure()
        ax = Axis(fig[1, 1]; aspect=DataAspect())
        plt = heatmap!(ax, xc, yc, Array(T); colorrange=(-ΔT/2, ΔT/2), colormap=Reverse(:roma))
        # make animation
        anim = VideoStream(fig)
    end
    # time loop
    for it in 1:nt
        @printf("it = %d\n", it)
        for iph in 1:nph
            @parallel assign!(P0, P)
            # iteration loop
            for iter in 1:niter
                # update solution
                α = 0.99 * (1 + β)
                @parallel update_V!(Vx, Vy, Dx, Dy, α)
                # boundary conditions
                @parallel (1:size(Vx, 1)) bc_y!(Vx)
                @parallel (1:size(Vy, 2)) bc_x!(Vy)
                # strain rates
                @parallel compute_ε̇!(ε̇xx, ε̇yy, ε̇xy, θ̇, Vx, Vy, _dx, _dy)
                # stresses
                @parallel compute_τ!(P, τxx, τyy, τxy, P0, θ̇, ε̇xx, ε̇yy, ε̇xy, η, δ)
                # compute residual
                @parallel compute_R!(Rx, Ry, τxx, τyy, τxy, P, T, ρgα, _dx, _dy)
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
                    @parallel assign!(Zx0, Zx)
                    @parallel assign!(Zy0, Zy)
                end
                # preconditioned residual
                @parallel precondition!(Zx, Zy, Rx, Ry, Qx, Qy)
                # update β
                if iter % ndrel == 0
                    @parallel diff_Z!(Zx0, Zy0, Zx, Zy)
                    γ = abs(dot(Dx, Zx0) + dot(Dy, Zy0)) / (dot(Dx, Dx) + dot(Dy, Dy))
                    β = (1 - sqrt(γ))^2
                end
                # update search vector
                @parallel update_D!(Dx, Dy, Zx, Zy, β)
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
        @parallel (1:nx-2, 1:ny-2) compute_F!(Fxr, Fxl, Fyr, Fyl, T, Vx, Vy)
        @parallel advection_step!(T, Fxr, Fxl, Fyr, Fyl, Δt, _dx, _dy)
        # heat diffusion flux
        @parallel compute_qT!(qTx, qTy, T, λ_ρCp, _dx, _dy)
        # diffusion step
        @parallel diffusion_step!(T, qTx, qTy, Δt, _dx, _dy)
        # boundary conditions
        @parallel (1:nx) bc_T!(T, ΔT)
        @parallel (1:ny) bc_x!(T)
        # update figures
        if do_visu && (it % nvis == 0 || it == nt)
            plt[3] = Array(T)
            recordframe!(anim)
        end
    end
    do_visu && save("free_convection_2d_xpu.mp4", anim)
    return Array(T)
end

if abspath(PROGRAM_FILE) == @__FILE__
    free_convection_2d()
end

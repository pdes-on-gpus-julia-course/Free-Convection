using CairoMakie
using Printf
using LinearAlgebra

const USE_GPU = parse(Bool, get(ENV, "USE_GPU", "false"))
@static if USE_GPU
    using CUDA
end

using ParallelStencil
using ParallelStencil.FiniteDifferences3D
@static if USE_GPU
    @init_parallel_stencil(CUDA, Float64, 3, inbounds=true)
else
    @init_parallel_stencil(Threads, Float64, 3, inbounds=false)
end

# boundary conditions
@parallel_indices (iy, iz) function bc_x!(A)
    A[1, iy, iz] = A[2, iy, iz]
    A[end, iy, iz] = A[end-1, iy, iz]
    return
end
@parallel_indices (ix, iz) function bc_y!(A)
    A[ix, 1, iz] = A[ix, 2, iz]
    A[ix, end, iz] = A[ix, end-1, iz]
    return
end
@parallel_indices (ix, iy) function bc_z!(A)
    A[ix, iy, 1] = A[ix, iy, 2]
    A[ix, iy, end] = A[ix, iy, end-1]
    return
end
@parallel_indices (ix, iz) function bc_T!(T, ΔT)
    T[ix, 1, iz] = ΔT / 2
    T[ix, end, iz] = -ΔT / 2
    return
end

@parallel function assign!(A, B)
    @all(A) = @all(B)
    return
end
@parallel function update_V!(Vx, Vy, Vz, Dx, Dy, Dz, α)
    @inn(Vx) = @inn(Vx) + α * @all(Dx)
    @inn(Vy) = @inn(Vy) + α * @all(Dy)
    @inn(Vz) = @inn(Vz) + α * @all(Dz)
    return
end
@parallel function compute_ε̇!(ε̇xx, ε̇yy, ε̇zz, θ̇, Vx, Vy, Vz, _dx, _dy, _dz)
    @all(ε̇xx) = @d_xa(Vx) * _dx
    @all(ε̇yy) = @d_ya(Vy) * _dy
    @all(ε̇zz) = @d_za(Vz) * _dz
    @all(θ̇) = @all(ε̇xx) + @all(ε̇yy) + @all(ε̇zz)
    return
end
@parallel_indices (ix, iy, iz) function compute_ε̇_shear!(ε̇xy, ε̇xz, ε̇yz, Vx, Vy, Vz, _dx, _dy, _dz)
    if ix <= size(ε̇xy, 1) && iy <= size(ε̇xy, 2) && iz <= size(ε̇xy, 3)
        ε̇xy[ix, iy, iz] = 0.5 * ((Vx[ix+1, iy+1, iz] - Vx[ix+1, iy, iz]) * _dy + (Vy[ix+1, iy+1, iz] - Vy[ix, iy+1, iz]) * _dx)
    end
    if ix <= size(ε̇xz, 1) && iy <= size(ε̇xz, 2) && iz <= size(ε̇xz, 3)
        ε̇xz[ix, iy, iz] = 0.5 * ((Vx[ix+1, iy, iz+1] - Vx[ix+1, iy, iz]) * _dz + (Vz[ix+1, iy, iz+1] - Vz[ix, iy, iz+1]) * _dx)
    end
    if ix <= size(ε̇yz, 1) && iy <= size(ε̇yz, 2) && iz <= size(ε̇yz, 3)
        ε̇yz[ix, iy, iz] = 0.5 * ((Vy[ix, iy+1, iz+1] - Vy[ix, iy+1, iz]) * _dz + (Vz[ix, iy+1, iz+1] - Vz[ix, iy, iz+1]) * _dy)
    end
    return
end
@parallel function compute_τ!(P, τxx, τyy, τzz, τxy, τxz, τyz, P0, θ̇, ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, η, δ)
    @all(P) = @all(P0) - δ * @all(θ̇)
    @all(τxx) = 2η * @inn_yz(ε̇xx)
    @all(τyy) = 2η * @inn_xz(ε̇yy)
    @all(τzz) = 2η * @inn_xy(ε̇zz)
    @all(τxy) = 2η * @inn_z(ε̇xy)
    @all(τxz) = 2η * @inn_y(ε̇xz)
    @all(τyz) = 2η * @inn_x(ε̇yz)
    return
end
@parallel function compute_R!(Rx, Ry, Rz, τxx, τyy, τzz, τxy, τxz, τyz, P, T, ρgα, _dx, _dy, _dz)
    @all(Rx) = @d_xa(τxx) * _dx + @d_ya(τxy) * _dy + @d_za(τxz) * _dz - @d_xi(P) * _dx
    @all(Ry) = @d_ya(τyy) * _dy + @d_xa(τxy) * _dx + @d_za(τyz) * _dz - @d_yi(P) * _dy + ρgα * @av_yi(T)
    @all(Rz) = @d_za(τzz) * _dz + @d_xa(τxz) * _dx + @d_ya(τyz) * _dy - @d_zi(P) * _dz
    return
end
@parallel function precondition!(Zx, Zy, Zz, Rx, Ry, Rz, Qx, Qy, Qz)
    @all(Zx) = Qx * @all(Rx)
    @all(Zy) = Qy * @all(Ry)
    @all(Zz) = Qz * @all(Rz)
    return
end
@parallel function diff_Z!(Zx0, Zy0, Zz0, Zx, Zy, Zz)
    @all(Zx0) = @all(Zx) - @all(Zx0)
    @all(Zy0) = @all(Zy) - @all(Zy0)
    @all(Zz0) = @all(Zz) - @all(Zz0)
    return
end
@parallel function update_D!(Dx, Dy, Dz, Zx, Zy, Zz, β)
    @all(Dx) = @all(Dx) * β + @all(Zx)
    @all(Dy) = @all(Dy) * β + @all(Zy)
    @all(Dz) = @all(Dz) * β + @all(Zz)
    return
end
@parallel_indices (ix, iy, iz) function compute_F!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Vx, Vy, Vz)
    i, j, k = ix + 1, iy + 1, iz + 1
    Fxr[ix, iy, iz] = max(Vx[i+1, j, k], 0.0) * T[i, j, k] + min(Vx[i+1, j, k], 0.0) * T[i+1, j, k]
    Fxl[ix, iy, iz] = max(Vx[i, j, k], 0.0) * T[i-1, j, k] + min(Vx[i, j, k], 0.0) * T[i, j, k]
    Fyr[ix, iy, iz] = max(Vy[i, j+1, k], 0.0) * T[i, j, k] + min(Vy[i, j+1, k], 0.0) * T[i, j+1, k]
    Fyl[ix, iy, iz] = max(Vy[i, j, k], 0.0) * T[i, j-1, k] + min(Vy[i, j, k], 0.0) * T[i, j, k]
    Fzr[ix, iy, iz] = max(Vz[i, j, k+1], 0.0) * T[i, j, k] + min(Vz[i, j, k+1], 0.0) * T[i, j, k+1]
    Fzl[ix, iy, iz] = max(Vz[i, j, k], 0.0) * T[i, j, k-1] + min(Vz[i, j, k], 0.0) * T[i, j, k]
    return
end
@parallel function advection_step!(T, Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, Δt, _dx, _dy, _dz)
    @inn(T) = @inn(T) - Δt * ((@all(Fxr) - @all(Fxl)) * _dx + (@all(Fyr) - @all(Fyl)) * _dy + (@all(Fzr) - @all(Fzl)) * _dz)
    return
end
@parallel function compute_qT!(qTx, qTy, qTz, T, λ_ρCp, _dx, _dy, _dz)
    @all(qTx) = -λ_ρCp * @d_xi(T) * _dx
    @all(qTy) = -λ_ρCp * @d_yi(T) * _dy
    @all(qTz) = -λ_ρCp * @d_zi(T) * _dz
    return
end
@parallel function diffusion_step!(T, qTx, qTy, qTz, Δt, _dx, _dy, _dz)
    @inn(T) = @inn(T) - Δt * (@d_xa(qTx) * _dx + @d_ya(qTy) * _dy + @d_za(qTz) * _dz)
    return
end

@views function free_convection_3d(; nx=50, ny=30, nz=20, nt=1000, do_visu=true)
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
    nph = 20
    niter = 20nx
    nchck = 1nx
    ndrel = 10
    β = 0.8
    # preprocessing
    dx = lx / nx
    dy = ly / ny
    dz = lz / nz
    _dx, _dy, _dz = 1.0 / dx, 1.0 / dy, 1.0 / dz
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
    # strain rates
    θ̇ = @zeros(nx, ny, nz)     # velocity divergence
    ε̇xx = @zeros(nx, ny, nz)
    ε̇yy = @zeros(nx, ny, nz)
    ε̇zz = @zeros(nx, ny, nz)
    ε̇xy = @zeros(nx-1, ny-1, nz)
    ε̇xz = @zeros(nx-1, ny, nz-1)
    ε̇yz = @zeros(nx, ny-1, nz-1)
    # deviatoric stresses
    τxx = @zeros(nx, ny-2, nz-2)
    τyy = @zeros(nx-2, ny, nz-2)
    τzz = @zeros(nx-2, ny-2, nz)
    τxy = @zeros(nx-1, ny-1, nz-2)
    τxz = @zeros(nx-1, ny-2, nz-1)
    τyz = @zeros(nx-2, ny-1, nz-1)
    # temperature
    T = Data.Array(ΔT .* (rand(nx, ny, nz) .- 0.5))
    @parallel (1:nx, 1:nz) bc_T!(T, ΔT)
    @parallel (1:ny, 1:nz) bc_x!(T)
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
    if do_visu
        # make figure
        fig = Figure()
        ax = Axis(fig[1, 1]; aspect=DataAspect())
        plt = heatmap!(ax, yc, zc, Array(T)[Int(nx/2), :, :]; colorrange=(-ΔT/2, ΔT/2), colormap=Reverse(:roma))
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
                @parallel update_V!(Vx, Vy, Vz, Dx, Dy, Dz, α)
                # boundary conditions
                @parallel (1:size(Vx, 1), 1:size(Vx, 3)) bc_y!(Vx)
                @parallel (1:size(Vx, 1), 1:size(Vx, 2)) bc_z!(Vx)
                @parallel (1:size(Vy, 2), 1:size(Vy, 3)) bc_x!(Vy)
                @parallel (1:size(Vy, 1), 1:size(Vy, 2)) bc_z!(Vy)
                @parallel (1:size(Vz, 2), 1:size(Vz, 3)) bc_x!(Vz)
                @parallel (1:size(Vz, 1), 1:size(Vz, 3)) bc_y!(Vz)
                # strain rates
                @parallel compute_ε̇!(ε̇xx, ε̇yy, ε̇zz, θ̇, Vx, Vy, Vz, _dx, _dy, _dz)
                @parallel (1:nx, 1:ny, 1:nz) compute_ε̇_shear!(ε̇xy, ε̇xz, ε̇yz, Vx, Vy, Vz, _dx, _dy, _dz)
                # stresses
                @parallel compute_τ!(P, τxx, τyy, τzz, τxy, τxz, τyz, P0, θ̇, ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, η, δ)
                # compute residual
                @parallel compute_R!(Rx, Ry, Rz, τxx, τyy, τzz, τxy, τxz, τyz, P, T, ρgα, _dx, _dy, _dz)
                # check convergence
                if iter % nchck == 0
                    err = max(maximum(abs, Rx), maximum(abs, Ry), maximum(abs, Rz))
                    if err < εtol
                        @printf("  converged in %.1f × N iterations\n", iter / nx)
                        break
                    end
                end
                # save old residual
                if iter % ndrel == 0
                    @parallel assign!(Zx0, Zx)
                    @parallel assign!(Zy0, Zy)
                    @parallel assign!(Zz0, Zz)
                end
                # preconditioned residual
                @parallel precondition!(Zx, Zy, Zz, Rx, Ry, Rz, Qx, Qy, Qz)
                # update β
                if iter % ndrel == 0
                    @parallel diff_Z!(Zx0, Zy0, Zz0, Zx, Zy, Zz)
                    γ = abs(dot(Dx, Zx0) + dot(Dy, Zy0) + dot(Dz, Zz0)) / (dot(Dx, Dx) + dot(Dy, Dy) + dot(Dz, Dz))
                    β = (1 - sqrt(γ))^2
                end
                # update search vector
                @parallel update_D!(Dx, Dy, Dz, Zx, Zy, Zz, β)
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
        @parallel (1:nx-2, 1:ny-2, 1:nz-2) compute_F!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Vx, Vy, Vz)
        @parallel advection_step!(T, Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, Δt, _dx, _dy, _dz)
        # heat diffusion flux
        @parallel compute_qT!(qTx, qTy, qTz, T, λ_ρCp, _dx, _dy, _dz)
        # diffusion step
        @parallel diffusion_step!(T, qTx, qTy, qTz, Δt, _dx, _dy, _dz)
        # boundary conditions
        @parallel (1:nx, 1:nz) bc_T!(T, ΔT)
        @parallel (1:ny, 1:nz) bc_x!(T)
        @parallel (1:nx, 1:ny) bc_z!(T)
        # update figures
        if do_visu && (it % nvis == 0 || it == nt)
            plt[3] = Array(T)[Int(nx/2), :, :]
            recordframe!(anim)
        end
    end
    do_visu && save("free_convection_3d_xpu.mp4", anim)
    return Array(T)
end

if abspath(PROGRAM_FILE) == @__FILE__
    free_convection_3d()
end

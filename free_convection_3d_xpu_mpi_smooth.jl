# Multi-xPU (MPI) version of free_convection_3d_xpu.jl, using ImplicitGlobalGrid,
# with a smooth random initial temperature perturbation (instead of independent noise per cell).
# nx, ny, nz are the LOCAL grid sizes per process (including the 2-cell overlap with each neighbour);
# the global grid is nx_g() × ny_g() × nz_g() with nx_g = dims[1]*(nx-2) + 2, etc.
#
# Run (from the repository root), e.g. with 4 processes:
#   locally (1 process):  USE_GPU=true julia --project=. free_convection_3d_xpu_mpi_smooth.jl
#   on daint (4 GPUs):    sbatch scripts/sbatch_mpi_gpu.sh free_convection_3d_xpu_mpi_smooth.jl
# plotting: USE_VISU=false in the environment skips loading CairoMakie (used on CI); do_visu must then be false
const USE_VISU = parse(Bool, get(ENV, "USE_VISU", "true"))
@static if USE_VISU
    using CairoMakie
end
using Printf
using LinearAlgebra

using WriteVTK
# backend: USE_GPU=true in the environment selects CUDA, otherwise Threads (CPU)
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
using ImplicitGlobalGrid
import MPI

using Random

# kernels shared by all 3D scripts (boundary_V!, compute_τ!, compute_R!, update_D!, compute_F!, advection/diffusion)
# boundary_V! is applied on every local face; on faces shared with a neighbour process the values are
# overwritten right after by update_halo!, so only the physical boundaries keep them.
include(joinpath(@__DIR__, "src", "kernels_3d.jl"))

# One full pseudo-transient iteration (all kernels of the inner loop):
# stresses -> residual -> search vector + velocity update -> boundary conditions -> halo exchange.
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
    # exchange the velocity on the faces shared with neighbour processes
    update_halo!(Vx, Vy, Vz)
    return
end

# temperature BC, applied only on the faces that are physical boundaries of the global domain
@views function boundary_condition_T!(T, ΔT, coords, dims)
    if coords[2] == 0           @. T[:, 1, :]   =  ΔT / 2         end
    if coords[2] == dims[2] - 1 @. T[:, end, :] = -ΔT / 2         end
    if coords[1] == 0           @. T[1, :, :]   = T[2, :, :]      end
    if coords[1] == dims[1] - 1 @. T[end, :, :] = T[end-1, :, :]  end
    if coords[3] == 0           @. T[:, :, 1]   = T[:, :, 2]      end
    if coords[3] == dims[3] - 1 @. T[:, :, end] = T[:, :, end-1]  end
    return
end

@views function free_convection_3d(; nx=50, ny=30, nz=20, nt=1000,
    do_visu=true, output_convergence=false, niter_debug=10, save_to="", do_benchmark=false,
    nout=20, nbench=100, finalize_MPI=true, noise_amp=0.5, noise_length=2.0)
    # noise_amp: amplitude of the perturbation (in units of ΔT); noise_length: shortest wavelength of the smooth noise [m]
    # nout: write the .pvd/.vti output every nout physical time steps (and at the last step)
    # MPI / global grid (MPI is initialised only once, so the function can be called repeatedly)
    # select_device=false: on daint every rank sees exactly one GPU (srun --gpus-per-task=1)
    me, dims, nprocs, coords, comm = init_global_grid(nx, ny, nz; init_MPI=!MPI.Initialized(), select_device=false, quiet=true)
    max_g(A) = MPI.Allreduce(maximum(abs, A), MPI.MAX, comm)
    sum_g(x) = MPI.Allreduce(x, MPI.SUM, comm)
    # physics
    lx = 20.0                     # m
    ly = 10.0                     # m
    lz = 10.0                     # m
    Ra = 1e6                      # Ra = ρgα * ΔT * ly^3  / λ_ρCp / η
    ρgα = 1.0                      # hydrostatic gradient
    ΔT = 1.0                      # temperature anomaly
    η = 1.0                      # fluid viscosity
    λ_ρCp = ρgα * ΔT * ly^3 / Ra / η # thermal diffusivity
    # numerics (iteration counts scale with the GLOBAL resolution)
    nvis = 5
    εtol = 1e-8
    nph = 20
    niter = 20nx_g()
    nchck = 1nx_g()
    ndrel = 10
    β = 0.8
    # preprocessing
    dx = lx / nx_g()
    dy = ly / ny_g()
    dz = lz / nz_g()
    _dx, _dy, _dz = 1.0 / dx, 1.0 / dy ,  1.0 / dz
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
    # temperature: initial perturbation
    # smooth noise: a sum of n_modes random plane waves cos(k·x + φ) with wavelengths between
    # noise_length and ly. It is a function of the global coordinates only, so it does not depend on
    # the number of processes or on the grid resolution.
    Random.seed!(1234)
    n_modes = 64
    kmin, kmax = 2π / ly, 2π / noise_length
    xc_l = Data.Array(reshape([x_g(ix, dx, P) + dx/2 - lx/2 for ix in 1:nx], nx, 1, 1))
    yc_l = Data.Array(reshape([y_g(iy, dy, P) + dy/2 - ly/2 for iy in 1:ny], 1, ny, 1))
    zc_l = Data.Array(reshape([z_g(iz, dz, P) + dz/2 - lz/2 for iz in 1:nz], 1, 1, nz))
    T = @zeros(nx, ny, nz)
    for _ in 1:n_modes
        dir = normalize(randn(3))
        k   = kmin + (kmax - kmin) * rand()
        φ   = 2π * rand()
        kx, ky, kz = k .* dir
        T .+= cos.(kx .* xc_l .+ ky .* yc_l .+ kz .* zc_l .+ φ)
    end
    # standard deviation noise_amp/3, clipped to ±noise_amp (so T stays within the BC range ±ΔT/2
    # for noise_amp ≤ 0.5); the clipping is pointwise, so it does not depend on the decomposition
    T .*= noise_amp * ΔT / 3 / sqrt(n_modes / 2)
    T .= clamp.(T, -noise_amp * ΔT, noise_amp * ΔT)
    boundary_condition_T!(T, ΔT, coords, dims)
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
    # effective main memory traffic per iteration and process [GB], course convention:
    # unknown fields (read + write) count 2x: Vx, Vy, Vz, Dx, Dy, Dz; known fields (read only) count 1x: P0, T
    A_eff = sizeof(Float64) / 1e9 * (2 * (length(Vx)+length(Vy)+length(Vz)+length(Dx)+length(Dy)+length(Dz))
        + 1 * (length(P0)+length(T)))
    # benchmark one compute! iteration (incl. halo exchange). BenchmarkTools cannot be used with MPI, since
    # every process would choose its own number of samples and the halo exchanges would not match up.
    if do_benchmark
        β = 0.8
        # run n iterations and return the elapsed wall time (all processes start and stop together)
        function time_iterations(n)
            @static if USE_GPU CUDA.synchronize() end
            MPI.Barrier(comm)
            t_b = Base.time()
            for _ in 1:n
                compute!(β, Vx, Vy, Vz, Dx, Dy, Dz, Rx, Ry, Rz, τxx, τyy, τzz, τxy, τxz, τyz, θ̇,
                         P0, P, T, Qx, Qy, Qz, ρgα, η, δ, _dx, _dy, _dz)
            end
            @static if USE_GPU CUDA.synchronize() end
            MPI.Barrier(comm)
            return Base.time() - t_b
        end
        # short runs are too slow (GPU clocks ramp up), so warm up for ~0.5 s and time for ~1 s
        # (at least nbench iterations); the counts are agreed on by all processes
        t_10 = time_iterations(10)
        n_w  = MPI.Allreduce(ceil(Int, 0.5 / (t_10 / 10)), MPI.MAX, comm)
        time_iterations(n_w)
        n_b  = MPI.Allreduce(max(nbench, ceil(Int, 1.0 / (t_10 / 10))), MPI.MAX, comm)
        t_it = time_iterations(n_b) / n_b
        T_eff = A_eff / t_it
        if me == 0
            @printf("Benchmark (%d procs, dims = %s, local %d×%d×%d, global %d×%d×%d): t_it = %1.3e s, T_eff = %1.2f GB/s per process\n",
                    nprocs, string(dims), nx, ny, nz, nx_g(), ny_g(), nz_g(), t_it, T_eff)
        end
        finalize_global_grid(; finalize_MPI=finalize_MPI)
        return (t_it = t_it, T_eff = T_eff, A_eff = A_eff, nprocs = nprocs, dims = dims)
    end
    # global field for output (inner points of every process), gathered on process 0
    need_global = do_visu || save_to == "pvd"
    if need_global
        nx_v, ny_v, nz_v = (nx-2)*dims[1], (ny-2)*dims[2], (nz-2)*dims[3]
        T_inn = zeros(nx-2, ny-2, nz-2)                       # inner points of this process
        T_v   = me == 0 ? zeros(nx_v, ny_v, nz_v) : nothing  # global field (inner points), on process 0 only
        # cell-centre coordinates of the gathered global field
        xi_g = LinRange(-lx/2 + 3dx/2, lx/2 - 3dx/2, nx_v)
        yi_g = LinRange(-ly/2 + 3dy/2, ly/2 - 3dy/2, ny_v)
        zi_g = LinRange(-lz/2 + 3dz/2, lz/2 - 3dz/2, nz_v)
    end
    gather_T!() = (T_inn .= Array(T)[2:end-1, 2:end-1, 2:end-1]; gather!(T_inn, T_v))
    # make figure
    if do_visu
        gather_T!()
        if me == 0
            fig = Figure()
            ax = Axis(fig[1, 1]; aspect=DataAspect())
            plt = heatmap!(ax, yi_g, zi_g, T_v[nx_v÷2, :, :]; colorrange=(-ΔT/2, ΔT/2), colormap=Reverse(:roma))
            # make animation
            anim = VideoStream(fig)
        end
    end
    # Save
    if save_to == "pvd" && me == 0
        mkpath("out/free_convection_3d_xpu_mpi_smooth")
        pvd = paraview_collection("out/free_convection_3d_xpu_mpi_smooth/free_convection_3d_xpu_mpi_smooth")
    end

    t = 0.0
    niter_tot = 0   # total number of pseudo-transient iterations over the whole run
    # total wall time of the physical time loop
    MPI.Barrier(comm)
    t_tic = Base.time()
    # time loop
    for it in 1:nt
        if it%niter_debug==0 && (me == 0) @printf("it = %d\n", it) end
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
                    err = max(max(max_g(Rx), max_g(Ry)), max_g(Rz))
                    if err < εtol
                        if output_convergence && (me == 0) @printf("  converged in %.1f × N iterations\n", iter / nx_g()) end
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
                # update β (global dot products; the overlap points are counted on both processes)
                if iter % ndrel == 0
                    @. Zx0 = Zx - Zx0
                    @. Zy0 = Zy - Zy0
                    @. Zz0 = Zz - Zz0
                    γ = abs(sum_g(dot(Dx, Zx0) + dot(Dy, Zy0) + dot(Dz, Zz0))) / sum_g(dot(Dx, Dx) + dot(Dy, Dy) + dot(Dz, Dz))
                    β = (1 - sqrt(γ))^2
                end
            end
            # check PH convergence
            err = max_g(θ̇)
            if err < εtol
                if it%niter_debug==0 && (me == 0) @printf(" converged in %d PH iterations\n", iph) end
                break
            end
        end
        Δta = min(dx / max_g(Vx), dy / max_g(Vy), dz / max_g(Vz)) / 2.1
        Δtd = min(dx, dy, dz)^2 / λ_ρCp / 6.1
        Δt = min(Δta, Δtd)
        t+=Δt
        # advection step
        @parallel (1:nx-2, 1:ny-2, 1:nz-2) compute_F!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Vx, Vy, Vz)
        @parallel advection_step!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Δt, _dx, _dy, _dz)
        # heat diffusion flux
        @parallel compute_qT!(qTx, qTy, qTz, T, λ_ρCp, _dx, _dy, _dz)
        # diffusion step
        @parallel diffusion_step!(T, qTx, qTy, qTz, Δt, _dx, _dy, _dz)
        # boundary conditions and halo exchange
        boundary_condition_T!(T, ΔT, coords, dims)
        update_halo!(T)
        # update figures
        if do_visu && (it % nvis == 0 || it == nt)
            gather_T!()
            if me == 0
                plt[3] = T_v[nx_v÷2, :, :]
                recordframe!(anim)
            end
        end

        # Save result (every nout time steps and at the last one)
        if save_to == "pvd" && (it % nout == 0 || it == nt)
            gather_T!()
            if me == 0
                vtk_grid("out/free_convection_3d_xpu_mpi_smooth/T_$(lpad(it,4,'0'))", xi_g, yi_g, zi_g) do vtk
                    vtk["T"] = T_v
                    pvd[t] = vtk
                end
            end
        end

    end
    @static if USE_GPU CUDA.synchronize() end
    MPI.Barrier(comm)
    t_toc = Base.time() - t_tic
    # wall-clock T_eff: includes everything in the time loop (reductions, halo exchange, β updates, T update, I/O)
    T_eff_wall = A_eff * niter_tot / t_toc
    if (me == 0)
        @printf("Total time = %1.3f s (nt = %d, %d procs, dims = %s, local %d×%d×%d, global %d×%d×%d)\n",
                t_toc, nt, nprocs, string(dims), nx, ny, nz, nx_g(), ny_g(), nz_g())
        @printf("Iterations = %d (%.1f per time step), wall time per iteration = %1.3e s, T_eff (wall) = %1.2f GB/s per process\n",
                niter_tot, niter_tot / nt, t_toc / niter_tot, T_eff_wall)
    end
    # Save result
    if do_visu && me == 0 save("free_convection_3d_xpu_mpi_smooth.mp4", anim) end
    if save_to == "pvd" && me == 0 vtk_save(pvd) end
    T_local = Array(T)
    finalize_global_grid(; finalize_MPI=finalize_MPI)
    return (t_total = t_toc, niter_tot = niter_tot, t_it_wall = t_toc / niter_tot, T_eff_wall = T_eff_wall,
            A_eff = A_eff, nprocs = nprocs, dims = dims, coords = coords, T = T_local)
end

if abspath(PROGRAM_FILE) == @__FILE__
    free_convection_3d(nx=64, ny=64, nz=64, nt=2000, nout=20, output_convergence=false, do_visu=false, save_to="pvd")
end

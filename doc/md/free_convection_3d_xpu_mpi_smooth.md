````julia
# Multi-xPU (MPI) version of free_convection_3d_xpu.jl, using ImplicitGlobalGrid,
# with a smooth random initial temperature perturbation (instead of independent noise per cell).
# nx, ny, nz are the LOCAL grid sizes per process (including the 2-cell overlap with each neighbour);
# the global grid is nx_g() × ny_g() × nz_g() with nx_g = dims[1]*(nx-2) + 2, etc.
#
# Run (from the repository root), e.g. with 4 processes:
#   locally (1 process):  USE_GPU=true julia --project=. free_convection_3d_xpu_mpi_smooth.jl
#   on daint (4 GPUs):    sbatch scripts/sbatch_mpi_gpu.sh free_convection_3d_xpu_mpi_smooth.jl
using CairoMakie
using Printf
using LinearAlgebra

using WriteVTK
# backend: USE_GPU=true in the environment selects CUDA, otherwise Threads (CPU)
const USE_GPU = parse(Bool, get(ENV, "USE_GPU", "false"))
# HIDE_COMM=false switches off @hide_communication (for comparison); PROFILE=true only runs a short
# benchmark with the timed iterations between CUDA.Profile.start/stop (for nsys --capture-range=cudaProfilerApi)
const HIDE_COMM = parse(Bool, get(ENV, "HIDE_COMM", "true"))
const PROFILE   = parse(Bool, get(ENV, "PROFILE", "false"))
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

# zero-flux BC on the tangential faces: each boundary point copies its inward neighbour. The launch range is the
# largest array (nx+1, ny+1, nz+1), so every array is bounds-checked against its own size. Edges/corners read the
# diagonal interior point directly (= the sequential face-by-face result) instead of a neighbour another thread writes.
# With MPI the bx*/by*/bz* flags mark the physical faces of the global domain; the BC is applied on those only,
# after update_halo! has filled the MPI faces, so it runs outside @hide_communication.
@inline inward(i, n) = i == 1 ? 2 : (i == n ? n-1 : i)
````

    boundary_V!(Vx, Vy, Vz, bx1, bx2, by1, by2, bz1, bz2)

Zero normal flux (insulating) boundary condition on the physical faces: each boundary point
copies its inward neighbour, e.g. $V_x[1, j, k] = V_x[2, j, k]$ and
$V_y[i, n_y, k] = V_y[i, n_y - 1, k]$. The `bx*`/`by*`/`bz*` flags mark which faces of the
global domain are physical boundaries.

````julia
@parallel_indices (ix, iy, iz) function boundary_V!(Vx, Vy, Vz, bx1, bx2, by1, by2, bz1, bz2)
    nx, ny, nz = size(Vx, 1) - 1, size(Vx, 2), size(Vx, 3)   # Vx: (nx+1, ny, nz), Vy: (nx, ny+1, nz), Vz: (nx, ny, nz+1)
    onx = (bx1 && ix == 1) || (bx2 && ix == nx)
    ony = (by1 && iy == 1) || (by2 && iy == ny)
    onz = (bz1 && iz == 1) || (bz2 && iz == nz)
    if ix <= nx+1 && iy <= ny && iz <= nz && (ony || onz)
        Vx[ix, iy, iz] = Vx[ix, ony ? inward(iy, ny) : iy, onz ? inward(iz, nz) : iz]
    end
    if ix <= nx && iy <= ny+1 && iz <= nz && (onx || onz)
        Vy[ix, iy, iz] = Vy[onx ? inward(ix, nx) : ix, iy, onz ? inward(iz, nz) : iz]
    end
    if ix <= nx && iy <= ny && iz <= nz+1 && (onx || ony)
        Vz[ix, iy, iz] = Vz[onx ? inward(ix, nx) : ix, ony ? inward(iy, ny) : iy, iz]
    end
    return
end

# strain rates fused into the stress kernel: τ and P are computed directly from V (no ε̇ arrays)
````

    compute_τ!(P, τxx, τyy, τzz, τxy, τxz, τyz, P0, θ̇, Vx, Vy, Vz, η, δ, _dx, _dy, _dz)

Velocity divergence, pressure update and stresses of the isoviscous fluid, fused
into one kernel:

$$
\dot{\theta} = \nabla \cdot V, \qquad P = P^0 - \delta \, \dot{\theta}, \qquad
\tau_{ij} = 2 \eta \, \dot{\varepsilon}_{ij}, \qquad
\dot{\varepsilon}_{ij} = \frac{1}{2} \left( \partial_i V_j + \partial_j V_i \right)
$$

$\delta$ is the Powell-Hestenes parameter; the indices $i, j$ run over $x, y, z$.

````julia
@parallel function compute_τ!(P, τxx, τyy, τzz, τxy, τxz, τyz, P0, θ̇, Vx, Vy, Vz, η, δ, _dx, _dy, _dz)
    @all(θ̇) = @d_xa(Vx) * _dx + @d_ya(Vy) * _dy + @d_za(Vz) * _dz
    @all(P) = @all(P0) - δ * @all(θ̇)
    @all(τxx) = 2η * (@d_xi(Vx) * _dx)
    @all(τyy) = 2η * (@d_yi(Vy) * _dy)
    @all(τzz) = 2η * (@d_zi(Vz) * _dz)
    @all(τxy) = 2η * (0.5 * (@d_yi(Vx) * _dy + @d_xi(Vy) * _dx))
    @all(τxz) = 2η * (0.5 * (@d_zi(Vx) * _dz + @d_xi(Vz) * _dx))
    @all(τyz) = 2η * (0.5 * (@d_zi(Vy) * _dz + @d_yi(Vz) * _dy))
    return
end
````

    compute_R!(Rx, Ry, Rz, τxx, τyy, τzz, τxy, τxz, τyz, P, T, ρgα, _dx, _dy, _dz)

Residual of the Stokes momentum equation (the pseudo-transient iteration drives $R \to 0$):

$$
R_i = \partial_j \tau_{ij} - \partial_i P + \rho g \alpha \, \langle T \rangle \, e_{iy}
$$

with $e_y$ the unit vector in $y$: buoyancy acts only in the vertical direction, and the
temperature is averaged to the cell faces.

````julia
@parallel function compute_R!(Rx, Ry, Rz, τxx, τyy, τzz, τxy, τxz, τyz, P, T, ρgα, _dx, _dy, _dz)
    @all(Rx) = @d_xa(τxx) * _dx + @d_ya(τxy) * _dy + @d_za(τxz) * _dz - @d_xi(P) * _dx
    @all(Ry) = @d_ya(τyy) * _dy + @d_xa(τxy) * _dx + @d_za(τyz) * _dz - @d_yi(P) * _dy + ρgα * @av_yi(T)
    @all(Rz) = @d_za(τzz) * _dz + @d_xa(τxz) * _dx + @d_ya(τyz) * _dy - @d_zi(P) * _dz
    return
end
````

    precondition!(Zx, Zy, Zz, Rx, Ry, Rz, Qx, Qy, Qz)

Applies the diagonal (Gershgorin) preconditioner $Z_i = Q_i \, R_i$, where $Q_i$ is the inverse
of the Gershgorin row sum of the Stokes operator (set up in `free_convection_3d`).

````julia
@parallel function precondition!(Zx, Zy, Zz, Rx, Ry, Rz, Qx, Qy, Qz)
    @all(Zx) = Qx * @all(Rx)
    @all(Zy) = Qy * @all(Ry)
    @all(Zz) = Qz * @all(Rz)
    return
end
# preconditioner and velocity update fused into the search vector update:
# D = β D + Q R (Z is not stored here), then V += α D with the new D
````

    update_D!(Dx, Dy, Dz, Vx, Vy, Vz, Rx, Ry, Rz, Qx, Qy, Qz, β, α)

Conjugate-gradient-like update of the search directions and the velocity (the preconditioned
residual $Z_i = Q_i R_i$ is fused in, $Z$ is not stored):

$$
D \leftarrow \beta \, D + Z, \qquad V \leftarrow V + \alpha \, D, \qquad \alpha = 0.99 \, (1 + \beta)
$$

````julia
@parallel function update_D!(Dx, Dy, Dz, Vx, Vy, Vz, Rx, Ry, Rz, Qx, Qy, Qz, β, α)
    @all(Dx) = @all(Dx) * β + Qx * @all(Rx)
    @all(Dy) = @all(Dy) * β + Qy * @all(Ry)
    @all(Dz) = @all(Dz) * β + Qz * @all(Rz)
    @inn(Vx) = @inn(Vx) + α * @all(Dx)
    @inn(Vy) = @inn(Vy) + α * @all(Dy)
    @inn(Vz) = @inn(Vz) + α * @all(Dz)
    return
end
````

    compute_F!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Vx, Vy, Vz)

Upwind (first-order) advective fluxes of the temperature through the cell faces, e.g. for the
face between the cell centre $T_c$ and its $x$-neighbour:

$$
F_{xr} = \max(V_x, 0) \, T_c + \min(V_x, 0) \, T_{x+1}
$$

The velocity is evaluated upwind of the face, so each flux always carries the temperature of
the upstream cell.

````julia
@parallel_indices (ix, iy, iz) function compute_F!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Vx, Vy, Vz)
    if ix <= size(Fxr, 1) && iy <= size(Fxr, 2) && iz <= size(Fxr, 3)
        Tc = T[ix+1, iy+1, iz+1]
        Fxr[ix, iy, iz] = max(Vx[ix+2, iy+1, iz+1], 0.0) * Tc + min(Vx[ix+2, iy+1, iz+1], 0.0) * T[ix+2, iy+1, iz+1]
        Fxl[ix, iy, iz] = max(Vx[ix+1, iy+1, iz+1], 0.0) * T[ix, iy+1, iz+1] + min(Vx[ix+1, iy+1, iz+1], 0.0) * Tc
        Fyr[ix, iy, iz] = max(Vy[ix+1, iy+2, iz+1], 0.0) * Tc + min(Vy[ix+1, iy+2, iz+1], 0.0) * T[ix+1, iy+2, iz+1]
        Fyl[ix, iy, iz] = max(Vy[ix+1, iy+1, iz+1], 0.0) * T[ix+1, iy, iz+1] + min(Vy[ix+1, iy+1, iz+1], 0.0) * Tc
        Fzr[ix, iy, iz] = max(Vz[ix+1, iy+1, iz+2], 0.0) * Tc + min(Vz[ix+1, iy+1, iz+2], 0.0) * T[ix+1, iy+1, iz+2]
        Fzl[ix, iy, iz] = max(Vz[ix+1, iy+1, iz+1], 0.0) * T[ix+1, iy+1, iz] + min(Vz[ix+1, iy+1, iz+1], 0.0) * Tc
    end
    return
end
# One full pseudo-transient iteration (all kernels of the inner loop):
# stresses -> residual -> search vector + velocity update (with hidden halo exchange) -> physical boundary condition.
# R, θ̇ and P are those of the velocity before this iteration's update.
function compute!(β, Vx, Vy, Vz,
                   Dx, Dy, Dz,
                   Rx, Ry, Rz,
                   τxx, τyy, τzz, τxy, τxz, τyz, θ̇,
                   P0, P, T, Qx, Qy, Qz, ρgα, η, δ, _dx, _dy, _dz,
                   b_width, phys, hide_comm
                   )
    # strain rates + stresses
    @parallel compute_τ!(P, τxx, τyy, τzz, τxy, τxz, τyz, P0, θ̇, Vx, Vy, Vz, η, δ, _dx, _dy, _dz)
    # compute residual
    @parallel compute_R!(Rx, Ry, Rz, τxx, τyy, τzz, τxy, τxz, τyz, P, T, ρgα, _dx, _dy, _dz)
    # update search vector and solution; the halo exchange runs behind the interior update
    α = 0.99 * (1 + β)
    if hide_comm
        @hide_communication b_width begin
            @parallel update_D!(Dx, Dy, Dz, Vx, Vy, Vz, Rx, Ry, Rz, Qx, Qy, Qz, β, α)
            update_halo!(Vx, Vy, Vz)
        end
    else
        @parallel update_D!(Dx, Dy, Dz, Vx, Vy, Vz, Rx, Ry, Rz, Qx, Qy, Qz, β, α)
        update_halo!(Vx, Vy, Vz)
    end
    # boundary conditions, only on the physical faces (the MPI faces were just filled by the halo exchange)
    @parallel boundary_V!(Vx, Vy, Vz, phys...)
    return
end
````

    advection_step!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Δt, _dx, _dy, _dz)

Explicit update of the temperature with the upwind fluxes (finite volumes):

$$
T \leftarrow T - \Delta t \left( \frac{F_{xr} - F_{xl}}{\Delta x} + \frac{F_{yr} - F_{yl}}{\Delta y} + \frac{F_{zr} - F_{zl}}{\Delta z} \right)
$$

````julia
@parallel function advection_step!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Δt, _dx, _dy, _dz)
    @inn(T) = @inn(T) - Δt * ((@all(Fxr) - @all(Fxl)) * _dx + (@all(Fyr) - @all(Fyl)) * _dy + (@all(Fzr) - @all(Fzl)) * _dz)
    return
end
````

    compute_qT!(qTx, qTy, qTz, T, λ_ρCp, _dx, _dy, _dz)

Fourier's law for the conductive heat flux:

$$
\mathbf{q}_T = -\lambda_{\rho C_p} \nabla T
$$

````julia
@parallel function compute_qT!(qTx, qTy, qTz, T, λ_ρCp, _dx, _dy, _dz)
    @all(qTx) = -λ_ρCp * @d_xi(T) * _dx
    @all(qTy) = -λ_ρCp * @d_yi(T) * _dy
    @all(qTz) = -λ_ρCp * @d_zi(T) * _dz
    return
end
````

    diffusion_step!(T, qTx, qTy, qTz, Δt, H_ρCp, _dx, _dy, _dz)

Explicit update of the temperature with heat diffusion and the internal heating source
$H_{\rho C_p}$ (the discrete divergence of the fluxes, cf. `compute_qT!`):

$$
T \leftarrow T + \Delta t \left( -\nabla \cdot \mathbf{q}_T + H_{\rho C_p} \right)
$$

````julia
@parallel function diffusion_step!(T, qTx, qTy, qTz, Δt, H_ρCp, _dx, _dy, _dz)
    @inn(T) = @inn(T) + Δt * (-(@d_xa(qTx) * _dx + @d_ya(qTy) * _dy + @d_za(qTz) * _dz) + H_ρCp)
    return
end

# temperature BC, applied only on the faces that are physical boundaries of the global domain.
# insulated_bottom: zero heat flux from below (copy the inward neighbour) instead of the fixed +ΔT/2.
````

    boundary_condition_T!(T, ΔT, coords, dims, insulated_bottom)

Temperature boundary conditions on the physical faces of the global domain: fixed temperatures
$T = +\Delta T / 2$ (bottom, unless `insulated_bottom`) and $T = -\Delta T / 2$ (top), zero
flux (copy the inward neighbour) on the four side walls and, for `insulated_bottom`, on the
bottom as well.

````julia
@views function boundary_condition_T!(T, ΔT, coords, dims, insulated_bottom)
    if coords[2] == 0
        if insulated_bottom @. T[:, 1, :] = T[:, 2, :]   # zero heat flux from below
        else                @. T[:, 1, :] = ΔT / 2       end
    end
    if coords[2] == dims[2] - 1 @. T[:, end, :] = -ΔT / 2         end
    if coords[1] == 0           @. T[1, :, :]   = T[2, :, :]      end
    if coords[1] == dims[1] - 1 @. T[end, :, :] = T[end-1, :, :]  end
    if coords[3] == 0           @. T[:, :, 1]   = T[:, :, 2]      end
    if coords[3] == dims[3] - 1 @. T[:, :, end] = T[:, :, end-1]  end
    return
end
````

        free_convection_3d(; nx=50, ny=30, nz=20, nt=1000,
    do_visu=true, output_convergence=false, niter_debug=10, save_to="", do_benchmark=false,
    nout=20, nbench=100, finalize_MPI=true, noise_amp=0.5, noise_length=2.0,
    hide_comm=HIDE_COMM, profile=PROFILE, heating=:bottom, Hstar = 0.0)

Solve 3D free convection (Boussinesq equations) on a optionally multi-GPU grid using ImplicitGlobalGrid:
a pseudo-transient Stokes solver for an isoviscous fluid with infinite Prandtl number in a rectangular three dimensional box $[-l_x/2,\, l_x/2] \times [-l_y/2,\, l_y/2] \times [-l_z/2,\, l_z/2]$.
The boundary conditions are a hot bottom plate with temperature $+\Delta T / 2$ and a cold top plate $-\Delta T /2$. The sides are insulating. The `:internal` branch
begins from the conductive steady state. We obtain it by starting with the heat equation

$$
\frac{\partial T}{\partial t} = \lambda_{\rho C_p} \nabla^2 T + H_{\rho C_p}
$$

assuming the temperature has reached a steady state, $\partial T / \partial t = 0$, and dropping
the $x$- and $z$-derivatives, since the bottom is insulating and the internal heating is uniform,
so $T$ depends only on the height $y'$ above the bottom plate:

$$
\lambda_{\rho C_p} \frac{d^2 T}{d y'^2} = -H_{\rho C_p}
$$

Integrating twice and applying the boundary conditions $\partial T / \partial y' = 0$ at $y' = 0$
(insulating bottom) and $T = -\Delta T / 2$ at $y' = l_y$ (cold top) gives the conductive state

$$
T_{\mathrm{cond}}(y') = -\frac{\Delta T}{2} + \frac{H_{\rho C_p}}{2 \lambda_{\rho C_p}} \left( l_y^2 - y'^2 \right),
\qquad y' = y + l_y / 2 \in [0, l_y]
$$

# Keywords
- `nx::Int = 50` local grid size in $x$ direction per process including the two cells that overlap with the neighbor process
- `nt:Int = 1000` number of physical time steps in each of which one Stokes solve and one temperature update happens
- `do_visu::Bool = true` record an animation of the temperature distribution along the mid-$x$ plane and store it as an mp4 video (only process 0 does this)
- `output_convergence::Bool = false` print the number of iterations Powell-Hestenes iterations per time step
- `niter_debug::Int = 10` print the solver progress every `niter_debug` time steps  (only process 0 prints)
- `save_to::String = ""` write the VTK snapshots of the temperature to `out/free_convection_3d_xpu_mpi_smooth/` every `nout` steps
- `do_benchmark::Bool = false` benchmark the `compute!` function. Note that this does not use BenchmarkTools but rather a manual benchmark on purpose.
- `nbench::Int = 100` minimium number of iterations in the benchmark
- `finalize_MPI::Bool = true` can be passed to `finalize_global_grid` as false, so that MPI can be reused. For instance in the case of several calls to free_convection_3d in sequence (e.g. a sweep)
- `noise_amp::Float64 = 0.5` amplitude of the initial temperature perturbation normalized by $\Delta T$
- `noise_length::Float64 = 2` shortest wavelength in m of the smooth noise
- `hide_comm::Bool = HIDE_COMM` enables the communication hiding branch using ImplicitGlobalGrid
- `profile::Bool = PROFILE` enable CUDA profiling
- `heating::Symbol = :bottom` heating mode: `:bottom` means heat source is the bottom plate only, `Hstar` is 0 in that case. `:internal` takes the internal heating branch (e.g. modelling Thorium decay in the earth's mantle) and `:mixed` uses both heat sources
- `Hstar = 0.0` dimensionless internal heating rate. It appears in the heat equation for internal heating:  $H_{\rho C_p} = H^* \, \lambda_{\rho C_p} \, \Delta T / l_y^2$

# Returns
If `do_benchmark = true`: `(t_it, T_eff, A_eff, nprocs, dims)`. Otherwise `(t_total, niter_tot, t_it_wall, T_eff_wall, A_eff, nprocs, dims, coords, T)` where the main quantity of interest is the temperature field T. It is the local field of this process including the overlap with the neighbor process.

(Documentation proudly written by humans)

````julia
@views function free_convection_3d(; nx=50, ny=30, nz=20, nt=1000,
    do_visu=true, output_convergence=false, niter_debug=10, save_to="", do_benchmark=false,
    nout=20, nbench=100, finalize_MPI=true, noise_amp=0.5, noise_length=2.0,
    hide_comm=HIDE_COMM, profile=PROFILE, heating=:bottom, Hstar = 0.0)
    # noise_amp: amplitude of the perturbation (in units of ΔT); noise_length: shortest wavelength of the smooth noise [m]
    # nout: write the .pvd/.vti output every nout physical time steps (and at the last step)
    # MPI / global grid (MPI is initialised only once, so the function can be called repeatedly)
    # select_device=false: on daint every rank sees exactly one GPU (srun --gpus-per-task=1)
    me, dims, nprocs, coords, comm = init_global_grid(nx, ny, nz; init_MPI=!MPI.Initialized(), select_device=false, quiet=true)
    # hidden communication: width of the boundary slab that is computed before the halo exchange starts
    # (wider in x, the fastest-varying memory dimension); phys flags mark the physical faces of the global domain
    b_width = (16, 4, 4)
    phys = (coords[1] == 0, coords[1] == dims[1] - 1,
            coords[2] == 0, coords[2] == dims[2] - 1,
            coords[3] == 0, coords[3] == dims[3] - 1)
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
    # heating mode: :bottom (fixed hot bottom, no source), :internal (insulating bottom, volumetric source),
    # :mixed (fixed hot bottom + volumetric source). :bottom forces Hstar = 0.
    insulated_bottom = heating == :internal #boolean
    heating == :bottom && (Hstar = 0.0)
    H_ρCp = Hstar * λ_ρCp * ΔT / ly^2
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
    # internal heating: start from the conductive steady state (parabolic profile, hottest at the
    # insulated bottom, T = -ΔT/2 at the cold top) so the run does not first have to heat up over a
    # diffusion time. Added after the clamp, which then bounds only the noise perturbation.
    if heating == :internal
        yc_b = yc_l .+ ly/2                                   # distance from the bottom
        T .+= -ΔT/2 .+ H_ρCp / (2λ_ρCp) .* (ly^2 .- yc_b.^2)
    end
    boundary_condition_T!(T, ΔT, coords, dims, insulated_bottom)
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
                         P0, P, T, Qx, Qy, Qz, ρgα, η, δ, _dx, _dy, _dz, b_width, phys, hide_comm)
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
        # with profile=true, nsys records only these timed iterations (no compilation, no warm-up)
        @static if USE_GPU if profile CUDA.Profile.start() end end
        t_it = time_iterations(n_b) / n_b
        @static if USE_GPU if profile CUDA.Profile.stop() end end
        T_eff = A_eff / t_it
        if me == 0
            @printf("Benchmark (%d procs, dims = %s, local %d×%d×%d, global %d×%d×%d, hide_comm = %s): t_it = %1.3e s, T_eff = %1.2f GB/s per process\n",
                    nprocs, string(dims), nx, ny, nz, nx_g(), ny_g(), nz_g(), hide_comm, t_it, T_eff)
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
                         P0, P, T, Qx, Qy, Qz, ρgα, η, δ, _dx, _dy, _dz, b_width, phys, hide_comm)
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
        @parallel diffusion_step!(T, qTx, qTy, qTz, Δt, H_ρCp, _dx, _dy, _dz)
        # boundary conditions and halo exchange
        boundary_condition_T!(T, ΔT, coords, dims, insulated_bottom)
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
    if PROFILE
        # local grid per process from NLOC (default 128), e.g. NLOC=256 sbatch scripts/sbatch_profile.sh ...
        nloc = parse(Int, get(ENV, "NLOC", "128"))
        free_convection_3d(nx=nloc, ny=nloc, nz=nloc, do_visu=false, do_benchmark=true, nbench=50)
    else
        free_convection_3d(nx=64, ny=64, nz=64, nt=2000, nout=20, output_convergence=false, do_visu=false, save_to="pvd")
    end
end
````


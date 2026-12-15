# Staggered-grid kernels

[Project](../../README.md) · [Julia source](../../src/kernels_3d.jl) · [Run guide](../setup.md)

````julia
# Kernels shared by src/solver_xpu.jl, src/solver_mpi_baseline.jl and
# src/solver_mpi.jl (and used directly by the tests in test/).
# Include this file AFTER `@init_parallel_stencil(...)` and `using ParallelStencil.FiniteDifferences3D`.

# zero-flux BC on the tangential faces: each boundary point copies its inward neighbour. The launch range is the
# largest array (nx+1, ny+1, nz+1), so every array is bounds-checked against its own size. Edges/corners read the
# diagonal interior point directly (= the sequential face-by-face result) instead of a neighbour another thread writes.
@inline inward(i, n) = i == 1 ? 2 : (i == n ? n-1 : i)
@parallel_indices (ix, iy, iz) function boundary_V!(Vx, Vy, Vz)
    nx, ny, nz = size(Vx, 1) - 1, size(Vx, 2), size(Vx, 3)   # Vx: (nx+1, ny, nz), Vy: (nx, ny+1, nz), Vz: (nx, ny, nz+1)
    if ix <= nx+1 && iy <= ny && iz <= nz && (iy == 1 || iy == ny || iz == 1 || iz == nz)
        Vx[ix, iy, iz] = Vx[ix, inward(iy, ny), inward(iz, nz)]
    end
    if ix <= nx && iy <= ny+1 && iz <= nz && (ix == 1 || ix == nx || iz == 1 || iz == nz)
        Vy[ix, iy, iz] = Vy[inward(ix, nx), iy, inward(iz, nz)]
    end
    if ix <= nx && iy <= ny && iz <= nz+1 && (ix == 1 || ix == nx || iy == 1 || iy == ny)
        Vz[ix, iy, iz] = Vz[inward(ix, nx), inward(iy, ny), iz]
    end
    return
end


# With MPI the bx*/by*/bz* flags mark the physical faces of the global domain; the BC is applied on those only,
# after update_halo! has filled the MPI faces, so it runs outside @hide_communication.
````

    boundary_V!(Vx, Vy, Vz, bx1, bx2, by1, by2, bz1, bz2)

Free slip on physical faces. Tangential velocity has zero normal derivative,
e.g. $V_y[1, j, k] = V_y[2, j, k]$ and $V_x[i, n_y, k] = V_x[i, n_y - 1, k]$.
Normal velocities on the outer faces stay zero. The `bx*`/`by*`/`bz*` flags mark which faces of the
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

The sign of the face velocity selects the temperature of the upstream cell.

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
# diffusion step without a heat source (used by the scripts without internal heating)
@parallel function diffusion_step!(T, qTx, qTy, qTz, Δt, _dx, _dy, _dz)
    @inn(T) = @inn(T) - Δt * (@d_xa(qTx) * _dx + @d_ya(qTy) * _dy + @d_za(qTz) * _dz)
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
````

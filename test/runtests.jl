# Fast CPU unit tests of the 3D kernels (no CUDA, no MPI, no plotting).
# Run from the repository root:
#   julia --project=test -e 'using Pkg; Pkg.instantiate()'
#   julia --project=test -t 2 test/runtests.jl
using Test, Random
using ParallelStencil
using ParallelStencil.FiniteDifferences3D
@init_parallel_stencil(Threads, Float64, 3)

include(joinpath(@__DIR__, "..", "src", "kernels_3d.jl"))
include(joinpath(@__DIR__, "..", "src", "numerics.jl"))
include(joinpath(@__DIR__, "reference_kernels.jl"))

Random.seed!(42)
const nx, ny, nz = 11, 9, 8                       # small and all different, so index mix-ups show up
const lx, ly, lz = 2.0, 1.0, 1.5
const dx, dy, dz = lx / nx, ly / ny, lz / nz
const _dx, _dy, _dz = 1 / dx, 1 / dy, 1 / dz
const η, δ = 1.0, 8.0

# coordinates: cell centres and faces (Vx lives on x-faces, Vy on y-faces, Vz on z-faces)
xc = [(i - 0.5) * dx for i in 1:nx];   xv = [(i - 1) * dx for i in 1:nx+1]
yc = [(j - 0.5) * dy for j in 1:ny];   yv = [(j - 1) * dy for j in 1:ny+1]
zc = [(k - 0.5) * dz for k in 1:nz];   zv = [(k - 1) * dz for k in 1:nz+1]

rnd(s...) = Data.Array(rand(s...) .- 0.5)
A(x) = Array(x)

# all arrays of the Stokes part, with the sizes used in free_convection_3d
function stokes_arrays()
    (P = @zeros(nx, ny, nz), P0 = @zeros(nx, ny, nz), θ̇ = @zeros(nx, ny, nz),
     Vx = @zeros(nx+1, ny, nz), Vy = @zeros(nx, ny+1, nz), Vz = @zeros(nx, ny, nz+1),
     τxx = @zeros(nx, ny-2, nz-2), τyy = @zeros(nx-2, ny, nz-2), τzz = @zeros(nx-2, ny-2, nz),
     τxy = @zeros(nx-1, ny-1, nz-2), τxz = @zeros(nx-1, ny-2, nz-1), τyz = @zeros(nx-2, ny-1, nz-1),
     Rx = @zeros(nx-1, ny-2, nz-2), Ry = @zeros(nx-2, ny-1, nz-2), Rz = @zeros(nx-2, ny-2, nz-1),
     Dx = @zeros(nx-1, ny-2, nz-2), Dy = @zeros(nx-2, ny-1, nz-2), Dz = @zeros(nx-2, ny-2, nz-1),
     T = @zeros(nx, ny, nz))
end

@testset "3D kernels" begin

@testset "damping at rest and on invalid reductions" begin
    β = 0.8
    @test damping(β, 0.0, 0.0) == β
    @test damping(β, -1.0, 4.0) ≈ 0.25
    for bad in (NaN, Inf)
        @test_throws DomainError damping(β, bad, 1.0)
        @test_throws DomainError damping(β, 1.0, bad)
    end
end

@testset "unsplit upwind advection: 3D CFL and positivity" begin
    @test advection_dt(0.0, 0.0, 0.0) == Inf
    @test advection_dt(2.0, 0.0, 1.0) ≈ 0.9/3
    @test_throws DomainError advection_dt(1.0, Inf, 0.0)
    @test_throws DomainError advection_dt(1.0, 0.0, -0.1)
    # With three simultaneous outflows of unit rate, the old step 1/2.1
    # makes the central value negative: 1 - 3/2.1 < 0.
    T = @zeros(nx, ny, nz)
    i, j, k = nx ÷ 2, ny ÷ 2, nz ÷ 2
    T[i, j, k] = 1.0
    Vx, Vy, Vz = @zeros(nx+1, ny, nz), @zeros(nx, ny+1, nz), @zeros(nx, ny, nz+1)
    Vx .= dx
    Vy .= -dy
    Vz .= dz
    rates = (maximum(abs, Vx)/dx, maximum(abs, Vy)/dy, maximum(abs, Vz)/dz)
    Δt = advection_dt(rates...)
    @test 0 < Δt * sum(rates) <= 1
    Fs = ntuple(_ -> @zeros(nx-2, ny-2, nz-2), 6)
    @parallel (1:nx-2, 1:ny-2, 1:nz-2) compute_F!(Fs..., T, Vx, Vy, Vz)
    @parallel advection_step!(Fs..., T, Δt, _dx, _dy, _dz)
    @test minimum(T) >= 0.0
    @test sum(T) ≈ 1.0
    @test T[i, j, k] ≈ 1 - Δt * sum(rates) atol=1e-14
    @test T[i+1, j, k] ≈ Δt
    @test T[i, j-1, k] ≈ Δt
    @test T[i, j, k+1] ≈ Δt
end

@testset "compute_τ! + compute_R!: linear velocity, linear pressure" begin
    a, b, c, s, p, T0, ρgα = 0.3, -0.7, 0.2, 1.3, 2.5, 0.4, 1.7
    S = stokes_arrays()
    S.Vx .= Data.Array([a * x + s * y for x in xv, y in yc, z in zc])
    S.Vy .= Data.Array([b * y for x in xc, y in yv, z in zc])
    S.Vz .= Data.Array([c * z for x in xc, y in yc, z in zv])
    S.P0 .= Data.Array([p * x for x in xc, y in yc, z in zc])
    S.T  .= T0
    @parallel compute_τ!(S.P, S.τxx, S.τyy, S.τzz, S.τxy, S.τxz, S.τyz, S.P0, S.θ̇, S.Vx, S.Vy, S.Vz, η, δ, _dx, _dy, _dz)
    @test all(A(S.θ̇)  .≈ a + b + c)
    @test A(S.P) ≈ A(S.P0) .- δ * (a + b + c)
    @test all(A(S.τxx) .≈ 2η * a)
    @test all(A(S.τyy) .≈ 2η * b)
    @test all(A(S.τzz) .≈ 2η * c)
    @test all(A(S.τxy) .≈ η * s)
    @test maximum(abs, A(S.τxz)) < 1e-12
    @test maximum(abs, A(S.τyz)) < 1e-12
    @parallel compute_R!(S.Rx, S.Ry, S.Rz, S.τxx, S.τyy, S.τzz, S.τxy, S.τxz, S.τyz, S.P, S.T, ρgα, _dx, _dy, _dz)
    @test all(isapprox.(A(S.Rx), -p; atol=1e-10))          # constant stress: only -∂P/∂x is left
    @test all(isapprox.(A(S.Ry), ρgα * T0; atol=1e-10))    # only buoyancy is left
    @test maximum(abs, A(S.Rz)) < 1e-10
end

@testset "fused compute_τ! == compute_ε̇! + old compute_τ!" begin
    S = stokes_arrays()
    S.Vx .= rnd(nx+1, ny, nz); S.Vy .= rnd(nx, ny+1, nz); S.Vz .= rnd(nx, ny, nz+1); S.P0 .= rnd(nx, ny, nz)
    ε̇xx, ε̇yy, ε̇zz = @zeros(nx, ny, nz), @zeros(nx, ny, nz), @zeros(nx, ny, nz)
    ε̇xy, ε̇xz, ε̇yz = @zeros(nx-1, ny-1, nz-2), @zeros(nx-1, ny-2, nz-1), @zeros(nx-2, ny-1, nz-1)
    R = stokes_arrays()
    @parallel ref_compute_ε̇!(ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, R.θ̇, S.Vx, S.Vy, S.Vz, _dx, _dy, _dz)
    @parallel ref_compute_τ!(R.P, R.τxx, R.τyy, R.τzz, R.τxy, R.τxz, R.τyz, S.P0, R.θ̇, ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, η, δ)
    @parallel compute_τ!(S.P, S.τxx, S.τyy, S.τzz, S.τxy, S.τxz, S.τyz, S.P0, S.θ̇, S.Vx, S.Vy, S.Vz, η, δ, _dx, _dy, _dz)
    for f in (:θ̇, :P, :τxx, :τyy, :τzz, :τxy, :τxz, :τyz)
        @test A(getfield(S, f)) ≈ A(getfield(R, f)) rtol=1e-13
    end
end

@testset "fused update_D! == precondition! + old update_D! + update_V!" begin
    Qx, Qy, Qz, β, α = 0.11, 0.13, 0.17, 0.6, 1.5
    S = stokes_arrays()
    S.Vx .= rnd(nx+1, ny, nz); S.Vy .= rnd(nx, ny+1, nz); S.Vz .= rnd(nx, ny, nz+1)
    S.Dx .= rnd(size(S.Dx)...); S.Dy .= rnd(size(S.Dy)...); S.Dz .= rnd(size(S.Dz)...)
    S.Rx .= rnd(size(S.Rx)...); S.Ry .= rnd(size(S.Ry)...); S.Rz .= rnd(size(S.Rz)...)
    R = map(copy, S)
    Zx, Zy, Zz = similar(R.Rx), similar(R.Ry), similar(R.Rz)
    @parallel precondition!(Zx, Zy, Zz, R.Rx, R.Ry, R.Rz, Qx, Qy, Qz)
    @parallel ref_update_D!(R.Dx, R.Dy, R.Dz, Zx, Zy, Zz, β)
    @parallel ref_update_V!(R.Vx, R.Vy, R.Vz, R.Dx, R.Dy, R.Dz, α)
    @parallel update_D!(S.Dx, S.Dy, S.Dz, S.Vx, S.Vy, S.Vz, S.Rx, S.Ry, S.Rz, Qx, Qy, Qz, β, α)
    for f in (:Dx, :Dy, :Dz, :Vx, :Vy, :Vz)
        @test A(getfield(S, f)) ≈ A(getfield(R, f)) rtol=1e-13
    end
end

@testset "parallel boundary_V! == sequential face-by-face BC" begin
    Vx, Vy, Vz = rnd(nx+1, ny, nz), rnd(nx, ny+1, nz), rnd(nx, ny, nz+1)
    Wx, Wy, Wz = copy(Vx), copy(Vy), copy(Vz)
    @parallel boundary_V!(Vx, Vy, Vz)
    ref_boundary_V!(Wx, Wy, Wz)
    @test A(Vx) == A(Wx)
    @test A(Vy) == A(Wy)
    @test A(Vz) == A(Wz)
end

@testset "diffusion: linear T gives constant flux and no change" begin
    λ, g, Δt = 0.3, 1.7, 1e-3
    T  = Data.Array([g * x + 0.5 for x in xc, y in yc, z in zc])
    T0 = copy(T)
    qTx, qTy, qTz = @zeros(nx-1, ny-2, nz-2), @zeros(nx-2, ny-1, nz-2), @zeros(nx-2, ny-2, nz-1)
    @parallel compute_qT!(qTx, qTy, qTz, T, λ, _dx, _dy, _dz)
    @test all(isapprox.(A(qTx), -λ * g; atol=1e-12))
    @test maximum(abs, A(qTy)) < 1e-12
    @test maximum(abs, A(qTz)) < 1e-12
    @parallel diffusion_step!(T, qTx, qTy, qTz, Δt, _dx, _dy, _dz)
    @test A(T) ≈ A(T0) rtol=1e-12
end

@testset "diffusion: a single hot cell spreads, total heat in the interior is conserved" begin
    λ = 1.0
    Δt = min(dx, dy, dz)^2 / λ / 6.1                       # same time step limit as the solver
    T = @zeros(nx, ny, nz); T[nx÷2, ny÷2, nz÷2] = 1.0
    qTx, qTy, qTz = @zeros(nx-1, ny-2, nz-2), @zeros(nx-2, ny-1, nz-2), @zeros(nx-2, ny-2, nz-1)
    @parallel compute_qT!(qTx, qTy, qTz, T, λ, _dx, _dy, _dz)
    @parallel diffusion_step!(T, qTx, qTy, qTz, Δt, _dx, _dy, _dz)
    Th = A(T)
    @test sum(Th) ≈ 1.0                                   # the hot cell is far from the walls
    @test minimum(Th) >= 0.0                              # explicit scheme is monotone below the limit
    @test 0 < Th[nx÷2, ny÷2, nz÷2] < 1
end

@testset "advection: no velocity / uniform field do not change T" begin
    Fxr, Fxl, Fyr, Fyl, Fzr, Fzl = ntuple(_ -> @zeros(nx-2, ny-2, nz-2), 6)
    Δt = 0.01
    # V = 0, random T
    T = rnd(nx, ny, nz); T0 = copy(T)
    Vx, Vy, Vz = @zeros(nx+1, ny, nz), @zeros(nx, ny+1, nz), @zeros(nx, ny, nz+1)
    @parallel (1:nx-2, 1:ny-2, 1:nz-2) compute_F!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Vx, Vy, Vz)
    @parallel advection_step!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Δt, _dx, _dy, _dz)
    @test A(T) == A(T0)
    # uniform V, uniform T: fluxes in and out cancel
    T .= 0.3; Vx .= 0.7; Vy .= -0.4; Vz .= 0.2
    @parallel (1:nx-2, 1:ny-2, 1:nz-2) compute_F!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Vx, Vy, Vz)
    @parallel advection_step!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Δt, _dx, _dy, _dz)
    @test all(A(T) .≈ 0.3)
end

@testset "advection: upwinding (a step moves downstream only)" begin
    Fxr, Fxl, Fyr, Fyl, Fzr, Fzl = ntuple(_ -> @zeros(nx-2, ny-2, nz-2), 6)
    u  = 1.0
    Δt = 0.4 * dx / u
    T  = Data.Array([x < lx / 2 ? 1.0 : 0.0 for x in xc, y in yc, z in zc])
    Vx, Vy, Vz = @zeros(nx+1, ny, nz), @zeros(nx, ny+1, nz), @zeros(nx, ny, nz+1)
    Vx .= u
    T0 = A(T)
    @parallel (1:nx-2, 1:ny-2, 1:nz-2) compute_F!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Vx, Vy, Vz)
    @parallel advection_step!(Fxr, Fxl, Fyr, Fyl, Fzr, Fzl, T, Δt, _dx, _dy, _dz)
    Th = A(T)
    i = findfirst(<(0.5), T0[:, 2, 2])                    # first cold cell
    @test Th[i, 2:end-1, 2:end-1] ≈ fill(u * Δt / dx, ny-2, nz-2)   # it receives exactly the upwind flux
    @test Th[1:i-1, :, :] == T0[1:i-1, :, :]              # upstream unchanged
    @test Th[i+1:end, :, :] == T0[i+1:end, :, :]          # nothing reaches further downstream
end

end

# extra kernel tests (MPI face flags, heat source, buoyancy, upwinding in every direction, conservation)
include(joinpath(@__DIR__, "kernels_extra.jl"))

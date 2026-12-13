# Extra kernel tests (append to test/runtests.jl, or include it from there AFTER the setup block,
# i.e. after the definitions of nx, ny, nz, dx, ..., xc, yc, zc, rnd, A and stokes_arrays()).
#   include(joinpath(@__DIR__, "kernels_extra.jl"))

@testset "3D kernels (extra)" begin

@testset "boundary_V! with face flags: all faces == 3-argument version" begin
    Vx, Vy, Vz = rnd(nx+1, ny, nz), rnd(nx, ny+1, nz), rnd(nx, ny, nz+1)
    Wx, Wy, Wz = copy(Vx), copy(Vy), copy(Vz)
    @parallel boundary_V!(Vx, Vy, Vz)
    @parallel boundary_V!(Wx, Wy, Wz, true, true, true, true, true, true)
    @test A(Vx) == A(Wx)
    @test A(Vy) == A(Wy)
    @test A(Vz) == A(Wz)
end

@testset "boundary_V! with face flags: no physical face changes nothing" begin
    Vx, Vy, Vz = rnd(nx+1, ny, nz), rnd(nx, ny+1, nz), rnd(nx, ny, nz+1)
    V0 = A.((Vx, Vy, Vz))
    @parallel boundary_V!(Vx, Vy, Vz, false, false, false, false, false, false)
    @test (A(Vx), A(Vy), A(Vz)) == V0
end

@testset "boundary_V! with face flags: only the flagged face is written" begin
    # only the bottom y-face (by1) is physical, as on a process with coords[2] == 0 and neighbours elsewhere
    Vx, Vy, Vz = rnd(nx+1, ny, nz), rnd(nx, ny+1, nz), rnd(nx, ny, nz+1)
    X0, Y0, Z0 = A(Vx), A(Vy), A(Vz)
    @parallel boundary_V!(Vx, Vy, Vz, false, false, true, false, false, false)
    X, Y, Z = A(Vx), A(Vy), A(Vz)
    @test X[:, 1, :] == X0[:, 2, :]                       # tangential Vx copied from the inward neighbour
    @test Z[:, 1, :] == Z0[:, 2, :]                       # tangential Vz copied from the inward neighbour
    @test X[:, 2:end, :] == X0[:, 2:end, :]               # everything else untouched
    @test Z[:, 2:end, :] == Z0[:, 2:end, :]
    @test Y == Y0                                         # the normal component is not touched by this BC
end

@testset "diffusion_step! with heat source: uniform T heats up by Δt·H" begin
    λ, H, Δt, T0 = 0.3, 2.0, 1e-3, 0.25
    T = @zeros(nx, ny, nz); T .= T0
    qTx, qTy, qTz = @zeros(nx-1, ny-2, nz-2), @zeros(nx-2, ny-1, nz-2), @zeros(nx-2, ny-2, nz-1)
    @parallel compute_qT!(qTx, qTy, qTz, T, λ, _dx, _dy, _dz)
    @parallel diffusion_step!(T, qTx, qTy, qTz, Δt, H, _dx, _dy, _dz)
    Th = A(T)
    @test all(Th[2:end-1, 2:end-1, 2:end-1] .≈ T0 + Δt * H)
    @test all(Th[1, :, :] .== T0)                         # boundary cells are left to the BC
end

@testset "diffusion_step! with heat source: conductive parabola is stationary" begin
    # λ T'' = -H  <=>  T = c - H/(2λ) y² ; the 3-point Laplacian is exact for a quadratic
    λ, H, Δt = 0.3, 2.0, 1e-3
    T  = Data.Array([0.1 - H / (2λ) * y^2 for x in xc, y in yc, z in zc])
    T0 = A(T)
    qTx, qTy, qTz = @zeros(nx-1, ny-2, nz-2), @zeros(nx-2, ny-1, nz-2), @zeros(nx-2, ny-2, nz-1)
    @parallel compute_qT!(qTx, qTy, qTz, T, λ, _dx, _dy, _dz)
    @parallel diffusion_step!(T, qTx, qTy, qTz, Δt, H, _dx, _dy, _dz)
    @test A(T) ≈ T0 rtol=1e-12
end

@testset "5-argument diffusion_step! with H = 0 == 4-argument version" begin
    λ, Δt = 0.7, 1e-3
    T1 = rnd(nx, ny, nz); T2 = copy(T1)
    qTx, qTy, qTz = @zeros(nx-1, ny-2, nz-2), @zeros(nx-2, ny-1, nz-2), @zeros(nx-2, ny-2, nz-1)
    @parallel compute_qT!(qTx, qTy, qTz, T1, λ, _dx, _dy, _dz)
    @parallel diffusion_step!(T1, qTx, qTy, qTz, Δt, _dx, _dy, _dz)
    @parallel diffusion_step!(T2, qTx, qTy, qTz, Δt, 0.0, _dx, _dy, _dz)
    @test A(T1) == A(T2)
end

@testset "compute_R!: buoyancy uses T averaged to the y-faces" begin
    ρgα = 1.7
    S = stokes_arrays()                                   # V = 0, P = 0, τ = 0
    S.T .= rnd(nx, ny, nz)
    @parallel compute_R!(S.Rx, S.Ry, S.Rz, S.τxx, S.τyy, S.τzz, S.τxy, S.τxz, S.τyz, S.P, S.T, ρgα, _dx, _dy, _dz)
    Th = A(S.T)
    Tav = [(Th[i+1, j, k+1] + Th[i+1, j+1, k+1]) / 2 for i in 1:nx-2, j in 1:ny-1, k in 1:nz-2]
    @test A(S.Ry) ≈ ρgα .* Tav rtol=1e-13
    @test all(A(S.Rx) .== 0)
    @test all(A(S.Rz) .== 0)
end

@testset "advection: upwinding with negative velocity, in every direction" begin
    # a step that moves towards -x / -y / -z: the min(V, 0) branch of compute_F!
    for (d, h) in ((1, dx), (2, dy), (3, dz))
        Fs = ntuple(_ -> @zeros(nx-2, ny-2, nz-2), 6)
        i  = (nx, ny, nz)[d] ÷ 2                          # cells 1:i cold, i+1:end hot
        T  = Data.Array([(ix, iy, iz)[d] > i ? 1.0 : 0.0 for ix in 1:nx, iy in 1:ny, iz in 1:nz])
        Vx, Vy, Vz = @zeros(nx+1, ny, nz), @zeros(nx, ny+1, nz), @zeros(nx, ny, nz+1)
        (Vx, Vy, Vz)[d] .= -1.0
        Δt = 0.4 * h
        T0 = A(T)
        @parallel (1:nx-2, 1:ny-2, 1:nz-2) compute_F!(Fs..., T, Vx, Vy, Vz)
        @parallel advection_step!(Fs..., T, Δt, _dx, _dy, _dz)
        Th = A(T)
        inner = ntuple(k -> k == d ? (i:i) : (2:size(Th, k)-1), 3)
        @test all(Th[inner...] .≈ Δt / h)                 # receives exactly the upwind flux from the hot side
        rest = ntuple(k -> k == d ? (1:i-1) : (:), 3)
        @test Th[rest...] == T0[rest...]                  # nothing reaches further downstream
    end
end

@testset "advection: conservative in the interior (zero velocity on the walls)" begin
    # random V that vanishes on all faces of the inner box: the sum of T over the inner cells is conserved
    Fs = ntuple(_ -> @zeros(nx-2, ny-2, nz-2), 6)
    T  = Data.Array(rand(nx, ny, nz))
    Vx, Vy, Vz = rnd(nx+1, ny, nz), rnd(nx, ny+1, nz), rnd(nx, ny, nz+1)
    Vx[1:2, :, :] .= 0; Vx[end-1:end, :, :] .= 0
    Vy[:, 1:2, :] .= 0; Vy[:, end-1:end, :] .= 0
    Vz[:, :, 1:2] .= 0; Vz[:, :, end-1:end] .= 0
    s0 = sum(A(T)[2:end-1, 2:end-1, 2:end-1])
    @parallel (1:nx-2, 1:ny-2, 1:nz-2) compute_F!(Fs..., T, Vx, Vy, Vz)
    @parallel advection_step!(Fs..., T, 1e-3, _dx, _dy, _dz)
    @test sum(A(T)[2:end-1, 2:end-1, 2:end-1]) ≈ s0 rtol=1e-12
end

end

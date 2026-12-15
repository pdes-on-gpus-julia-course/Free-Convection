# End-to-end checks of the final solver src/solver_mpi.jl on ONE process (CPU, small grid).
#   julia --project=test/e2e test/smoke_smooth.jl
# MPI is initialised once and kept alive between the runs (finalize_MPI=false), then finalised at the end.
using Test
include("e2e/setup.jl")
include(joinpath(@__DIR__, "..", "src/solver_mpi.jl"))
include("reference_solution.jl")

const N, NT = 40, 3           # nx must be larger than 2 × b_width[1] = 32 for @hide_communication
run_fc(; kw...) = free_convection_3d(; nx=N, ny=N, nz=N, nt=NT, do_visu=false, niter_debug=typemax(Int),
                                     finalize_MPI=false, kw...)

@testset "smooth MPI solver, 1 process ($(N)³, nt = $NT)" begin

    @testset "boundary_condition_T! (pure function of coords/dims)" begin
        ΔT = 1.0
        T  = rand(6, 5, 4)
        # interior process of a 3×3×3 decomposition: no physical face, nothing changes
        T1 = copy(T); boundary_condition_T!(T1, ΔT, (1, 1, 1), (3, 3, 3), false)
        @test T1 == T
        # single process: all faces are physical
        T2 = copy(T); boundary_condition_T!(T2, ΔT, (0, 0, 0), (1, 1, 1), false)
        @test all(T2[:, end, :] .== -ΔT / 2)
        @test all(T2[2:end-1, 1, 2:end-1] .== ΔT / 2)
        @test T2[1, 2:end-1, :] == T2[2, 2:end-1, :]
        # insulated bottom: the bottom copies its inward neighbour instead of +ΔT/2
        T3 = copy(T); boundary_condition_T!(T3, ΔT, (0, 0, 0), (1, 1, 1), true)
        @test T3[2:end-1, 1, 2:end-1] == T3[2:end-1, 2, 2:end-1]
        # bottom process of a vertical stack: the top is an MPI face and must not be touched
        T4 = copy(T); boundary_condition_T!(T4, ΔT, (0, 0, 0), (1, 2, 1), false)
        @test T4[2:end-1, end, 2:end-1] == T[2:end-1, end, 2:end-1]
    end

    @testset "steady conduction between fixed temperature planes (Nu = 1)" begin
        nx, ny, nz = 11, 9, 8
        dx, dy, dz = 2.0/nx, 1.0/ny, 1.5/nz
        ΔT, λ = 1.0, 0.3
        # The Dirichlet values live on the first and last y planes.
        H = (ny - 1) * dy
        T0 = [ΔT * (0.5 - (j - 1)/(ny - 1)) for i in 1:nx, j in 1:ny, k in 1:nz]
        T = @zeros(nx, ny, nz)
        T[2:end-1, 2:end-1, 2:end-1] .= T0[2:end-1, 2:end-1, 2:end-1]
        qTx, qTy, qTz = @zeros(nx-1, ny-2, nz-2), @zeros(nx-2, ny-1, nz-2), @zeros(nx-2, ny-2, nz-1)
        Δt = min(dx, dy, dz)^2 / (6.1λ)
        boundary_condition_T!(T, ΔT, (0, 0, 0), (1, 1, 1), false)
        for _ in 1:10
            @parallel compute_qT!(qTx, qTy, qTz, T, λ, 1/dx, 1/dy, 1/dz)
            @parallel diffusion_step!(T, qTx, qTy, qTz, Δt, 0.0, 1/dx, 1/dy, 1/dz)
            boundary_condition_T!(T, ΔT, (0, 0, 0), (1, 1, 1), false)
        end
        @test T ≈ T0 rtol=1e-13
        @test all(iszero, qTx) && all(iszero, qTz)
        Nu = qTy ./ (λ * ΔT / H)
        @test maximum(abs, Nu .- 1.0) < 1e-13
    end

    r_hide   = run_fc(hide_comm=true, check_flux=true)
    r_nohide = run_fc(hide_comm=false)
    check_reference(r_hide)

    @testset "bottom heating: Stokes convergence and insulated side walls" begin
        @test r_hide.nprocs == 1
        @test r_hide.niter_tot > 0
        @test r_hide.converged
        @test 0 <= r_hide.residual < 1e-8
        @test 0 <= r_hide.divergence < 1e-8
        @test isfinite(r_hide.time) && r_hide.time > 0
        @test r_hide.wall_flux == 0.0  # measured between advection and diffusion
        @test isnothing(r_nohide.wall_flux)
        @test all(isfinite, r_hide.T)
        @test maximum(abs, r_hide.T) <= 0.5 + 1e-12        # T stays within the boundary values ±ΔT/2
        @test all(r_hide.T[:, end, :] .== -0.5)            # cold top
    end

    @testset "@hide_communication does not change the result" begin
        @test r_hide.niter_tot == r_nohide.niter_tot
        @test r_hide.T ≈ r_nohide.T rtol=1e-12
    end

    @testset "heating = :bottom ignores Hstar" begin
        r = run_fc(heating=:bottom, Hstar=5.0)
        @test r.niter_tot == r_hide.niter_tot
        @test r.T == r_hide.T
    end

    @testset "heating = :internal: insulated bottom, heated interior" begin
        r = run_fc(heating=:internal, Hstar=10.0, check_flux=true)
        @test r.wall_flux == 0.0       # includes the insulated bottom
        @test r.converged
        @test 0 <= r.residual < 1e-8
        @test 0 <= r.divergence < 1e-8
        @test all(isfinite, r.T)
        @test r.T[2:end-1, 1, 2:end-1] == r.T[2:end-1, 2, 2:end-1]   # zero-flux bottom
        @test all(r.T[:, end, :] .== -0.5)                           # cold top
        # the conductive start profile is hottest near the bottom: mean T decreases with height
        Tm = vec(sum(r.T[2:end-1, 2:end-1, 2:end-1]; dims=(1, 3)))
        @test Tm[1] > Tm[end÷2] > Tm[end]
    end

    @testset "unknown heating mode is rejected" begin
        @test_throws ArgumentError run_fc(heating=:Internal)
    end

    @testset "heating = :mixed runs" begin
        r = run_fc(heating=:mixed, Hstar=2.0)
        @test all(isfinite, r.T)
        @test all(r.T[2:end-1, 1, 2:end-1] .== 0.5)                  # fixed hot bottom is kept
    end
end

MPI.Finalize()

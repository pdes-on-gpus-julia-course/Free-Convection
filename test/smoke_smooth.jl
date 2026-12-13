# End-to-end checks of the final solver free_convection_3d_xpu_mpi_smooth.jl on ONE process (CPU, small grid).
#   julia --project=test/e2e test/smoke_smooth.jl
# MPI is initialised once and kept alive between the runs (finalize_MPI=false), then finalised at the end.
using Test
ENV["USE_VISU"] = "false"     # do not load CairoMakie
include(joinpath(@__DIR__, "..", "free_convection_3d_xpu_mpi_smooth.jl"))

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

    r_hide   = run_fc(hide_comm=true)
    r_nohide = run_fc(hide_comm=false)

    @testset "bottom heating: sane result" begin
        @test r_hide.nprocs == 1
        @test r_hide.niter_tot > 0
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
        r = run_fc(heating=:internal, Hstar=10.0)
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

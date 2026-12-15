# The MPI version on ONE process must reproduce the single-xPU version (same seed, same grid).
# Run after smoke_single.jl: julia --project=test/e2e test/smoke_mpi.jl
using Test, Serialization
include("e2e/setup.jl")
include(joinpath(@__DIR__, "..", "src/solver_mpi_baseline.jl"))

const N, NT = 16, 3
r = free_convection_3d(nx=N, ny=N, nz=N, nt=NT, do_visu=false, niter_debug=typemax(Int))
ref = deserialize(joinpath(@__DIR__, "..", "out", "ci", "smoke_single.jls"))

@testset "MPI version, 1 process ($(N)³, nt = $NT)" begin
    @test r.nprocs == 1
    @test r.converged
    @test 0 <= r.residual < 1e-8
    @test 0 <= r.divergence < 1e-8
    @test all(isfinite, r.T)
    @test r.niter_tot == ref.niter_tot
    @test Array(r.T) ≈ ref.T rtol=1e-10
end

# The MPI version on ONE process must reproduce the single-xPU version (same seed, same grid).
# Run after smoke_single.jl: julia --project=test/e2e test/smoke_mpi.jl
using Test, Serialization
ENV["USE_VISU"] = "false"     # do not load CairoMakie
include(joinpath(@__DIR__, "..", "free_convection_3d_xpu_mpi.jl"))

const N, NT = 16, 3
r = free_convection_3d(nx=N, ny=N, nz=N, nt=NT, do_visu=false, niter_debug=typemax(Int))
ref = deserialize(joinpath(@__DIR__, "..", "out", "ci", "smoke_single.jls"))

@testset "MPI version, 1 process ($(N)³, nt = $NT)" begin
    @test r.nprocs == 1
    @test all(isfinite, r.T)
    @test r.niter_tot == ref.niter_tot
    @test Array(r.T) ≈ ref.T rtol=1e-10
end

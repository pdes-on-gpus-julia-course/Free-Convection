# Optional check on one CUDA GPU with the main project, outside CPU CI.
using Test
ENV["USE_GPU"] = "true"
ENV["USE_VISU"] = "false"
include(joinpath(@__DIR__, "..", "src", "solver_mpi.jl"))
include("reference_solution.jl")

@testset "CUDA matches the CPU reference" begin
    r = free_convection_3d(nx=40, ny=40, nz=40, nt=3, do_visu=false,
                           hide_comm=true, check_flux=true)
    check_reference(r)
    @test r.nprocs == 1
    @test r.wall_flux == 0
    @test max(r.residual, r.divergence) < 1e-8
end

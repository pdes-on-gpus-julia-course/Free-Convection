# Short end-to-end run of free_convection_3d_xpu.jl (16³, 3 time steps) on the CPU.
# Uses the environment test/e2e (no CairoMakie, no CUDA) (julia --project=test/e2e test/smoke_single.jl). Saves the result for smoke_mpi.jl.
using Test, Serialization
ENV["USE_VISU"] = "false"     # do not load CairoMakie
include(joinpath(@__DIR__, "..", "free_convection_3d_xpu.jl"))

const N, NT = 16, 3
r = free_convection_3d(nx=N, ny=N, nz=N, nt=NT, do_visu=false, niter_debug=typemax(Int))

@testset "single-xPU run ($(N)³, nt = $NT)" begin
    @test r.niter_tot > 0
    @test all(isfinite, r.T)
    @test maximum(abs, r.T) <= 0.5 + 1e-12      # T stays within the boundary values ±ΔT/2
end

outdir = joinpath(@__DIR__, "..", "out", "ci")
mkpath(outdir)
serialize(joinpath(outdir, "smoke_single.jls"), (niter_tot = r.niter_tot, T = r.T))

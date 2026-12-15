# Short end-to-end run of src/solver_xpu.jl (16³, 3 time steps) on the CPU.
# Uses the environment test/e2e (no CairoMakie, no CUDA) (julia --project=test/e2e test/smoke_single.jl). Saves the result for smoke_mpi.jl.
using Test, Serialization
include("e2e/setup.jl")
include(joinpath(@__DIR__, "..", "src/solver_xpu.jl"))

const N, NT = 16, 3
r = free_convection_3d(nx=N, ny=N, nz=N, nt=NT, do_visu=false, niter_debug=typemax(Int))

@testset "single-xPU run ($(N)³, nt = $NT)" begin
    @test r.niter_tot > 0
    @test r.converged
    @test 0 <= r.residual < 1e-8
    @test 0 <= r.divergence < 1e-8
    @test isfinite(r.time) && r.time > 0
    @test all(isfinite, r.T)
    @test maximum(abs, r.T) <= 0.5 + 1e-12      # T stays within the boundary values ±ΔT/2
end

@testset "zero search direction before the first convergence check" begin
    # Adjacent temperatures cancel on every y-face. With N even this also
    # matches the fixed bottom and top values. At iteration 10, D is zero.
    alternating(xc, yc, zc) = [isodd(j) ? 0.5 : -0.5 for x in xc, j in eachindex(yc), z in zc]
    s = free_convection_3d(nx=N, ny=N, nz=N, nt=1, T_init=alternating,
                           do_visu=false, niter_debug=typemax(Int))
    @test s.converged
    @test s.residual == s.divergence == 0.0
    @test all(isfinite, s.T)
    @test isfinite(s.time) && s.time > 0
    # At rest only diffusion acts. Here Δy is the smallest spacing.
    @test s.T[3, 3, 3] ≈ 0.5 * (1 - 4/6.1)
end

outdir = joinpath(@__DIR__, "..", "out", "ci")
mkpath(outdir)
serialize(joinpath(outdir, "smoke_single.jls"), (niter_tot = r.niter_tot, T = r.T))

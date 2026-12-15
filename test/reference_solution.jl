# Frozen after the flux, CFL and damping corrections in 6514f4b.
# Julia 1.12.7, Threads (2), one rank, 40³, 3 steps, seed 1234, bottom heating.
# Approximate comparisons allow for different reduction orders on CPU and CUDA.
function check_reference(r)
    @testset "fixed 40³ solution at three completed steps" begin
        @test r.converged
        @test r.time ≈ 1.808345687991237 rtol=1e-8
        @test r.T[20, 20, 20] ≈ -0.25765849688877673 atol=1e-9
        @test r.T[20, 3, 20] ≈ 0.1321113982020671 atol=1e-9
        @test r.T[5, 15, 21] ≈ 0.08337730320836927 atol=1e-9
        @test norm(r.T) ≈ 48.686689800575195 rtol=1e-9
    end
end

# Domain decomposition check of src/solver_mpi.jl on the CPU:
# a run on 2 MPI processes must reproduce a 1-process run of the same GLOBAL grid
# (the smooth initial noise is a function of the global coordinates, so both runs start from the same T).
#
#   julia --project=test/e2e test/smoke_decomp.jl                       # 1 process: reference, saved to out/ci/
#   julia --project=test/e2e -e 'using MPI; run(`$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project=test/e2e test/smoke_decomp.jl`)'
#
# The global dot products count overlap cells on both processes and change the
# reduction order, so use a relative tolerance for the temperature comparison.
using Test, Serialization
include("e2e/setup.jl")
include(joinpath(@__DIR__, "..", "src/solver_mpi.jl"))

MPI.Initialized() || MPI.Init()
const NP  = MPI.Comm_size(MPI.COMM_WORLD)
const N, NT = 34, 3                  # local size on 2 processes (> 2 × b_width[1] = 32)
const NXG = 2 * (N - 2) + 2          # global nx of the 2-process run (dims = 2×1×1)
const REF = joinpath(@__DIR__, "..", "out", "ci", "decomp_ref.jls")

run_decomp(nx, hide) = free_convection_3d(nx=nx, ny=N, nz=N, nt=NT, do_visu=false,
                                         niter_debug=typemax(Int), finalize_MPI=false, hide_comm=hide)
try
    if NP == 1
        r = run_decomp(NXG, false)
        @test r.converged
        mkpath(dirname(REF))
        serialize(REF, r.T)
        println("reference ($(NXG)×$(N)×$(N)) saved to ", REF)
    elseif NP == 2
        Tref = deserialize(REF)
        hidden = run_decomp(N, true)
        plain = run_decomp(N, false)
        @testset "rank $(MPI.Comm_rank(MPI.COMM_WORLD)) of $NP, dims = $(hidden.dims)" begin
            for r in (hidden, plain)
                @test r.dims == [2, 1, 1]
                @test r.converged
                i0 = r.coords[1] * (N - 2)
                @test r.T ≈ Tref[i0+1:i0+N, :, :] rtol=1e-8
            end
            @test hidden.coords == plain.coords
            @test hidden.T ≈ plain.T rtol=1e-12
        end
    else
        error("Run this test with one or two MPI processes")
    end
finally
    MPI.Finalize()
end

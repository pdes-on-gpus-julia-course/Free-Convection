# Domain decomposition check of free_convection_3d_xpu_mpi_smooth.jl on the CPU:
# a run on 2 MPI processes must reproduce a 1-process run of the same GLOBAL grid
# (the smooth initial noise is a function of the global coordinates, so both runs start from the same T).
#
#   julia --project=test/e2e test/smoke_decomp.jl                       # 1 process: reference, saved to out/ci/
#   julia --project=test/e2e -e 'using MPI; run(`$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project=test/e2e test/smoke_decomp.jl`)'
#
# Not bitwise: the global dot products of the β update count the overlap cells on both processes, and the
# reductions sum in another order; the measured difference is ~1e-11, so rtol = 1e-8 has a wide margin.
using Test, Serialization
ENV["USE_VISU"] = "false"
include(joinpath(@__DIR__, "..", "free_convection_3d_xpu_mpi_smooth.jl"))

MPI.Initialized() || MPI.Init()
const NP  = MPI.Comm_size(MPI.COMM_WORLD)
const N, NT = 34, 3                  # local size on 2 processes (> 2 × b_width[1] = 32)
const NXG = 2 * (N - 2) + 2          # global nx of the 2-process run (dims = 2×1×1)
const REF = joinpath(@__DIR__, "..", "out", "ci", "decomp_ref.jls")

if NP == 1
    r = free_convection_3d(nx=NXG, ny=N, nz=N, nt=NT, do_visu=false, niter_debug=typemax(Int), finalize_MPI=false)
    mkpath(dirname(REF))
    serialize(REF, r.T)
    println("reference ($(NXG)×$(N)×$(N)) saved to ", REF)
else
    r = free_convection_3d(nx=N, ny=N, nz=N, nt=NT, do_visu=false, niter_debug=typemax(Int), finalize_MPI=false)
    Tref = deserialize(REF)
    @testset "rank $(MPI.Comm_rank(MPI.COMM_WORLD)) of $NP, dims = $(r.dims)" begin
        @test r.dims == [2, 1, 1]
        i0 = r.coords[1] * (N - 2)                    # global offset of this process in x
        @test r.T ≈ Tref[i0+1:i0+N, :, :] rtol=1e-8
    end
end
MPI.Finalize()

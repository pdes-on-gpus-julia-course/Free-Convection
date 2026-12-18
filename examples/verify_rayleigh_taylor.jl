# Verification 1 (project README): Rayleigh-Taylor growth rate from a single Stokes solve.
# Execute from the repository root with
#   USE_GPU=true julia --project=. examples/verify_rayleigh_taylor.jl
# env: NY (cells over the height, default 128), OUT (default out/verification)
#
# Two layers of thickness h = ly/2, light fluid (T = +ΔT/2) below a heavy one (T = -ΔT/2), interface
# y = A cos(2πx/λ) with λ = lx (one wavelength fits the free-slip side walls) and A = 1e-3 ly.
# A is smaller than a cell, so the cells crossed by the interface get T = ΔT (f - 1/2), with f the
# volume fraction below the interface. The flow does not depend on z (thin box, free slip on the z faces).
# The growth rate s = max|vy| / A after the first Stokes solve is compared with linear theory
#   s = ρgα ΔT h / (4η) · (tanh(kh) - kh sech²(kh)) / (kh),   k = 2π/λ.
ENV["USE_VISU"] = "false"
include(joinpath(@__DIR__, "..", "src", "solver_mpi.jl"))

const NY_RT = parse(Int, get(ENV, "NY", "128"))
const OUT   = get(ENV, "OUT", joinpath(@__DIR__, "..", "out", "verification"))
const LY, H = 1.0, 0.5
const A     = 1e-3 * LY
const NZ_RT = 6

s_theory(k) = H / 4 * (tanh(k * H) - k * H * sech(k * H)^2) / (k * H)   # ρgα = ΔT = η = 1

# volume fraction of the cell [y - dy/2, y + dy/2] below the interface
two_layers(λ) = (x, y, z, dx, dy, dz) -> begin
    f = clamp.((A .* cos.(2π .* x ./ λ) .- (y .- dy / 2)) ./ dy, 0.0, 1.0)
    (f .- 0.5) .+ 0 .* z
end

function verify(; ny=NY_RT)
    dy = LY / ny
    mkpath(OUT)
    MPI.Init()
    try
        MPI.Comm_size(MPI.COMM_WORLD) == 1 || error("Run the verification on one rank")
        open(joinpath(OUT, "rayleigh_taylor_ny$ny.csv"), "w") do io
            println(io, "lambda,kh,nx,ny,s_num,s_theory,rel_err")
            for kh in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
                nx = max(round(Int, 2π * H / kh / dy), 8)
                lx = nx * dy                             # whole cells, so dx = dy
                s_num = Ref(NaN)
                stop_after_solve(step, t, T, Vx, Vy, Vz, residual, divergence) =
                    (s_num[] = maximum(abs, Array(Vy)) / A; :stop)
                r = free_convection_3d(; nx, ny, nz=NZ_RT, nt=1, lx, ly=LY, lz=NZ_RT * dy, T_init=two_layers(lx),
                                       on_stokes=stop_after_solve, do_visu=false, hide_comm=false,
                                       niter_debug=typemax(Int), finalize_MPI=false)
                r.converged || error("Stokes solve failed for kh = $kh")
                k = 2π / lx
                @printf("kh = %5.2f  nx = %4d  s = %.5e  theory = %.5e  rel. error = %+.2e\n",
                        k * H, nx, s_num[], s_theory(k), s_num[] / s_theory(k) - 1)
                println(io, join((lx, k * H, nx, ny, s_num[], s_theory(k), s_num[] / s_theory(k) - 1), ","))
                flush(io)
            end
        end
    finally
        MPI.Finalized() || MPI.Finalize()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    verify()
end

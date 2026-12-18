# Verification 2 (project README): steady-state benchmark of Blankenbach et al. (1989), case 1a.
# Execute from the repository root with
#   USE_GPU=true julia --project=. examples/verify_blankenbach.jl
# env: NYS (resolutions, default "32,48,64"), T_END (in ly²/κ, default 0.3), OUT (default out/verification)
#
# Square box lx = ly = 1, free slip everywhere, Ra = 1e4, initial condition
#   T = -ΔT y/ly + 0.01 ΔT cos(π(x + lx/2)/lx) sin(π(y + ly/2)/ly)        (y ∈ [-ly/2, ly/2]),
# run to t = 0.3 ly²/κ and compared with the benchmark values Nu = 4.8844 and vrms ly/κ = 42.865.
# The flow does not depend on z (thin box, free slip on the z faces).
ENV["USE_VISU"] = "false"
include(joinpath(@__DIR__, "..", "src", "solver_mpi.jl"))

const NYS   = parse.(Int, split(get(ENV, "NYS", "32,48,64"), ","))
const T_END = parse(Float64, get(ENV, "T_END", "0.3"))
const OUT   = get(ENV, "OUT", joinpath(@__DIR__, "..", "out", "verification"))
const RA_BB, LX, LY = 1e4, 1.0, 1.0
const KAPPA = LY^3 / RA_BB                                  # ρgα = ΔT = η = 1
const NU_REF, VRMS_REF = 4.8844, 42.865
const NZ_BB = 6

case_1a(x, y, z, dx, dy, dz) = -y ./ LY .+ 0.01 .* cos.(π .* (x .+ LX / 2) ./ LX) .* sin.(π .* (y .+ LY / 2) ./ LY) .+ 0 .* z

# conductive flux through the top (between the last two cell centres), in units of ΔT/ly
@views nusselt(T, dy) = -sum(T[2:end-1, end, 2:end-1] .- T[2:end-1, end-1, 2:end-1]) /
                        length(T[2:end-1, end, 2:end-1]) / dy * LY

# rms speed over the interior cells (face velocities averaged to the centres), in units of κ/ly
@views function vrms(vx, vy)
    u = (vx[2:end-2, 2:end-1, 2:end-1] .+ vx[3:end-1, 2:end-1, 2:end-1]) ./ 2
    v = (vy[2:end-1, 2:end-2, 2:end-1] .+ vy[2:end-1, 3:end-1, 2:end-1]) ./ 2
    return sqrt((sum(abs2, u) + sum(abs2, v)) / length(u)) * LY / KAPPA
end

function verify(; nys=NYS)
    mkpath(OUT)
    MPI.Init()
    try
        MPI.Comm_size(MPI.COMM_WORLD) == 1 || error("Run the verification on one rank")
        open(joinpath(OUT, "blankenbach_1a.csv"), "w") do io_s
            println(io_s, "ny,dy,t_end,steps,Nu,vrms,Nu_ref,vrms_ref,err_Nu,err_vrms")
            for ny in nys
                dy = LY / ny
                rows = NTuple{4,Float64}[]
                function observe(step, t, T, Vx, Vy, Vz, residual, divergence)
                    tk = t * KAPPA / LY^2
                    push!(rows, (step, tk, nusselt(Array(T), dy), vrms(Array(Vx), Array(Vy))))
                    step % 1000 == 0 && @printf("ny = %d  step %d  t %.4f  Nu %.4f  vrms %.3f\n", ny, rows[end]...)
                    return tk >= T_END ? :stop : nothing
                end
                r = free_convection_3d(; nx=ny, ny, nz=NZ_BB, nt=10^7, lx=LX, ly=LY, lz=NZ_BB * dy, Ra=RA_BB,
                                       T_init=case_1a, on_stokes=observe, do_visu=false, hide_comm=false,
                                       niter_debug=typemax(Int), finalize_MPI=false)
                r.converged || error("Stokes solve failed at $(r.failed_steps) steps")
                open(joinpath(OUT, "blankenbach_1a_ny$(lpad(ny, 3, '0')).csv"), "w") do io
                    println(io, "step,t,Nu,vrms")
                    foreach(row -> println(io, join(row, ",")), rows)
                end
                _, tk, Nu, v = rows[end]
                @printf("ny = %3d: t = %.3f ly²/κ, %d steps, Nu = %.4f (%+.2e), vrms = %.3f (%+.2e)\n",
                        ny, tk, length(rows), Nu, Nu / NU_REF - 1, v, v / VRMS_REF - 1)
                println(io_s, join((ny, dy, tk, length(rows), Nu, v, NU_REF, VRMS_REF, Nu / NU_REF - 1, v / VRMS_REF - 1), ","))
                flush(io_s)
            end
        end
    finally
        MPI.Finalized() || MPI.Finalize()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    verify()
end

# Onset of convection: growth rate of a small perturbation around the conductive state against Ra.
# Execute from the repository root with
#   USE_GPU=true julia --project=. examples/verify_onset.jl
# env: NY (cells over the height, default 32), RAS (default "650,700,750,800,850,900,1000"),
#      T_END (in ly²/κ, default 0.08), OUT (default out/verification)
#
# Box lx = 2 ly, free slip everywhere, T = -ΔT y/ly + A cos(π(x + lx/2)/lx) sin(π(y + ly/2)/ly) with A = 1e-3,
# the fastest-growing mode that fits the box. Linear theory for free slip: Ra_c = (k² + π²)³/k² with k = π ly/lx,
# i.e. 125π⁴/16 ≈ 761.0 for lx = 2 ly. The growth rate σ is the slope of log(vrms) over the second half of the run,
# Ra_c the zero crossing of σ(Ra). The flow does not depend on z (thin box, free slip on the z faces).
ENV["USE_VISU"] = "false"
include(joinpath(@__DIR__, "..", "src", "solver_mpi.jl"))

const NY_ON = parse(Int, get(ENV, "NY", "32"))
const RAS   = parse.(Float64, split(get(ENV, "RAS", "650,700,750,800,850,900,1000"), ","))
const T_END = parse(Float64, get(ENV, "T_END", "0.08"))
const OUT   = get(ENV, "OUT", joinpath(@__DIR__, "..", "out", "verification"))
const LX, LY, AMP, NZ_ON = 2.0, 1.0, 1e-3, 6
const RA_C_THEORY = (π^2 * (LY / LX)^2 + π^2)^3 / (π^2 * (LY / LX)^2)

mode_1(x, y, z, dx, dy, dz) = -y ./ LY .+ AMP .* cos.(π .* (x .+ LX / 2) ./ LX) .* sin.(π .* (y .+ LY / 2) ./ LY) .+ 0 .* z

@views function vrms(vx, vy)
    u = (vx[2:end-2, 2:end-1, 2:end-1] .+ vx[3:end-1, 2:end-1, 2:end-1]) ./ 2
    v = (vy[2:end-1, 2:end-2, 2:end-1] .+ vy[2:end-1, 3:end-1, 2:end-1]) ./ 2
    return sqrt((sum(abs2, u) + sum(abs2, v)) / length(u))
end

# least-squares slope of log(v) against t over the second half of the run, in units of κ/ly²
function growth_rate(ts, vs)
    keep = ts .>= ts[end] / 2
    t, l = ts[keep], log.(vs[keep])
    return sum((t .- mean(t)) .* (l .- mean(l))) / sum(abs2, t .- mean(t))
end
mean(x) = sum(x) / length(x)

function verify(; ny=NY_ON, ras=RAS)
    mkpath(OUT)
    MPI.Init()
    try
        MPI.Comm_size(MPI.COMM_WORLD) == 1 || error("Run the verification on one rank")
        file = joinpath(OUT, "onset_ny$(lpad(ny, 3, '0')).csv")
        open(file, "w") do io
            println(io, "ny,Ra,sigma,steps,Ra_c_theory")
            for Ra in ras
                κ = LY^3 / Ra                                   # ρgα = ΔT = η = 1
                ts, vs = Float64[], Float64[]
                function observe(step, t, T, Vx, Vy, Vz, residual, divergence)
                    push!(ts, t * κ / LY^2); push!(vs, vrms(Array(Vx), Array(Vy)))
                    return ts[end] >= T_END ? :stop : nothing
                end
                r = free_convection_3d(; nx=2ny, ny, nz=NZ_ON, nt=10^7, lx=LX, ly=LY, lz=NZ_ON * LY / ny, Ra,
                                       T_init=mode_1, on_stokes=observe, do_visu=false, hide_comm=false,
                                       niter_debug=typemax(Int), finalize_MPI=false)
                r.converged || error("Stokes solve failed at Ra = $Ra")
                σ = growth_rate(ts, vs)
                @printf("ny = %3d  Ra = %7.1f  sigma = %+.4f  (%d steps)\n", ny, Ra, σ, length(ts))
                println(io, join((ny, Ra, σ, length(ts), RA_C_THEORY), ","))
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

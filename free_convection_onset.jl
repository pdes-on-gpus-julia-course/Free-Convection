# Onset of convection: does our model free_convection_3d() reproduce the textbook critical Rayleigh number?
#
# Reference (Rayleigh 1916; Chandrasekhar 1961, Hydrodynamic and Hydromagnetic Stability, ch. II): a fluid layer with
# free-slip top and bottom becomes unstable at Ra_c = 27π⁴/4 ≈ 657.5, with horizontal wavenumber a_c = π/√2.
# A box with lx = √2·ly holds exactly one roll of that wavelength, so the textbook value is also this box's Ra_c.
# Below Ra_c a small perturbation decays, above it grows, with rate σ = (a_c² + π²)(Ra/Ra_c − 1)  [units κ/ly²].
#
# Only the initial condition and the box change: conductive profile + small single-roll perturbation instead of noise.
# For every grid ny and Ra we measure σ from Vrms(t) and fit the zero crossing σ(Ra_c) = 0 → Ra_c(ny) → 657.5?
#
# Usage: NYS=16,32 RAS=500,650,800,1000,1200 OUT=results/onset.csv USE_VISU=false julia -t auto --project free_convection_onset.jl
#        (USE_GPU=true for the GPU; OUT gets lines "ny,Ra,sigma,sigma_theory", OUT with _vrms gets "ny,Ra,t,Vrms")

include(joinpath(@__DIR__, "free_convection_3d_xpu.jl"))   # the model

const Ra_c_ref = 27π^4 / 4
const a_c = π / sqrt(2)
σ_ref(Ra) = (a_c^2 + π^2) * (Ra / Ra_c_ref - 1)

function growth_rate(Ra, ny; t_end=0.2, A=1e-3)
    ly, lx = 10.0, sqrt(2) * 10.0
    nx, nz = round(Int, sqrt(2) * ny), 4               # quasi-2D: thin z-slab, the roll is z-independent
    κ = ly^3 / Ra                                     # ρgα = ΔT = η = 1 in free_convection_3d
    H(yc) = yc[end] - yc[1]                           # T = ±1/2 sits on the first/last cell centres
    T_init(xc, yc, zc) = [-y / H(yc) + A * cos(π * (x + lx/2) / lx) * sin(π * (y - yc[1]) / H(yc))
                          for x in xc, y in yc, z in zc]
    ts, vs = Float64[], Float64[]
    function record(it, t, T, Vx, Vy, Vz)             # every 10 steps: t* = tκ/ly², Vrms* = Vrms·ly/κ
        it % 10 == 1 && (push!(ts, t * κ / ly^2); push!(vs, sqrt(sum(abs2, Vy) / length(Vy)) * ly / κ))
        return !isempty(ts) && ts[end] >= t_end ? :stop : nothing
    end
    free_convection_3d(; nx=nx, ny=ny, nz=nz, nt=10^8, do_visu=false, niter_debug=10^8,
                       Ra=Ra, lx=lx, ly=ly, lz=nz * ly / ny, εtol=1e-10, T_init=T_init, callback=record)
    late = ts .>= ts[end] / 2                         # fit ln Vrms = c + σ t on the second half (skips transients)
    return slope(ts[late], log.(vs[late])), ts, vs
end

slope(x, y) = sum((x .- sum(x) / length(x)) .* y) / sum((x .- sum(x) / length(x)) .^ 2)

if abspath(PROGRAM_FILE) == @__FILE__
    nys = parse.(Int, split(get(ENV, "NYS", "16,32"), ","))
    Ras = parse.(Float64, split(get(ENV, "RAS", "500,650,800,1000,1200"), ","))
    out = get(ENV, "OUT", "results/onset.csv")
    mkpath(dirname(out))
    open(out, "a") do io
        open(replace(out, ".csv" => "_vrms.csv"), "a") do io_v
            for ny in nys
                σs = Float64[]
                for Ra in Ras
                    σ, ts, vs = growth_rate(Ra, ny)
                    push!(σs, σ)
                    println(io, "$ny,$Ra,$σ,$(σ_ref(Ra))"); flush(io)
                    foreach((t, v) -> println(io_v, "$ny,$Ra,$t,$v"), ts, vs); flush(io_v)
                    @printf("ny = %3d  Ra = %6.0f  σ = %8.3f  (theory %8.3f)\n", ny, Ra, σ, σ_ref(Ra))
                end
                k = slope(Ras, σs); Ra_c = sum(Ras) / length(Ras) - sum(σs) / length(σs) / k
                @printf("ny = %3d  Ra_c = %.1f  (textbook %.1f, %+.1f %%)\n", ny, Ra_c, Ra_c_ref, 100 * (Ra_c / Ra_c_ref - 1))
            end
        end
    end
end

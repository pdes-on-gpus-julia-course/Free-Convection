# Plot the scaling results written by scripts/benchmark_scaling.jl.
# Reads every out/benchmark_scaling/scaling_*.csv (one file per machine) and writes
#   out/benchmark_scaling/scaling_T_eff.png : T_eff (BenchmarkTools, solid) and wall-clock T_eff (dashed) vs grid size
#   out/benchmark_scaling/scaling_time.png  : wall time per inner iteration and total run time vs grid size
#
# Usage (from the repository root):
#   julia --project=. scripts/plot_scaling.jl

using CairoMakie

resdir = joinpath(@__DIR__, "..", "out", "benchmark_scaling")
files  = filter(f -> startswith(f, "scaling_") && endswith(f, ".csv"), readdir(resdir))
isempty(files) && error("no out/benchmark_scaling/scaling_*.csv found, run scripts/benchmark_scaling.jl first")

# minimal CSV reader: returns a Dict column name => vector of strings
function read_csv(path)
    lines = filter(!isempty, strip.(readlines(path)))
    cols  = split(lines[1], ",")
    rows  = [split(l, ",") for l in lines[2:end]]
    return Dict(c => [r[i] for r in rows] for (i, c) in enumerate(cols))
end
num(v) = parse.(Float64, v)

fig1 = Figure(size=(800, 560))
ax1  = Axis(fig1[1, 1]; xlabel="grid size n (n³ cells)", ylabel="T_eff [GB/s]",
            xscale=log2, title="Effective memory throughput")
fig2 = Figure(size=(1200, 520))
ax2a = Axis(fig2[1, 1]; xlabel="grid size n (n³ cells)", ylabel="time per inner iteration [s]",
            xscale=log2, yscale=log10, title="Time per iteration")
ax2b = Axis(fig2[1, 2]; xlabel="grid size n (n³ cells)", ylabel="total run time [s]",
            xscale=log2, yscale=log10, title="Total run time (time loop)")

for (k, f) in enumerate(sort(files))
    d     = read_csv(joinpath(resdir, f))
    label = d["machine"][1]
    n     = num(d["nx"])
    p     = sortperm(n)
    col   = Makie.wong_colors()[mod1(k, 7)]
    scatterlines!(ax1, n[p], num(d["T_eff_GBs"])[p]; color=col, label=label * ", BenchmarkTools")
    wall  = num(d["T_eff_wall_GBs"])[p]
    ok    = .!isnan.(wall)
    any(ok) && scatterlines!(ax1, n[p][ok], wall[ok]; color=col, linestyle=:dash, label=label * ", wall clock")
    scatterlines!(ax2a, n[p], num(d["t_it_s"])[p]; color=col, label=label * ", BenchmarkTools")
    tw = num(d["t_it_wall_s"])[p]
    any(.!isnan.(tw)) && scatterlines!(ax2a, n[p][.!isnan.(tw)], tw[.!isnan.(tw)]; color=col, linestyle=:dash, label=label * ", wall clock")
    tt = num(d["t_total_s"])[p]
    any(.!isnan.(tt)) && scatterlines!(ax2b, n[p][.!isnan.(tt)], tt[.!isnan.(tt)]; color=col,
                                       label="$(label), nt = $(d["nt"][1])")
end
# label the x axis with the grid sizes that were actually run
alln = sort(unique(vcat([num(read_csv(joinpath(resdir, f))["nx"]) for f in files]...)))
for ax in (ax1, ax2a, ax2b)
    ax.xticks = (alln, string.(Int.(alln)))
end
# legends below the axes so they never cover the data
Legend(fig1[2, 1], ax1; orientation=:horizontal, nbanks=2, framevisible=false)
Legend(fig2[2, 1], ax2a; orientation=:horizontal, nbanks=2, framevisible=false)
Legend(fig2[2, 2], ax2b; orientation=:horizontal, nbanks=2, framevisible=false)

save(joinpath(resdir, "scaling_T_eff.png"), fig1)
save(joinpath(resdir, "scaling_time.png"), fig2)
println("saved out/benchmark_scaling/scaling_T_eff.png and out/benchmark_scaling/scaling_time.png")

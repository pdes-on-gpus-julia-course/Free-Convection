# Plot the weak scaling results written by scripts/weak_scaling_mpi.jl.
# Reads out/benchmark_weak_scaling/weak_scaling_<machine>.csv (falls back to results/) and writes
#   out/benchmark_weak_scaling/weak_scaling.png : parallel efficiency t_it(1)/t_it(N) and T_eff per GPU vs number of GPUs
#
# Usage (from the repository root):
#   julia --project=. scripts/plot_weak_scaling.jl

using CairoMakie

outdir = joinpath(@__DIR__, "..", "out", "benchmark_weak_scaling")
srcdir = isdir(outdir) ? outdir : joinpath(@__DIR__, "..", "results")
files  = filter(f -> startswith(f, "weak_scaling_") && endswith(f, ".csv"), readdir(srcdir))
isempty(files) && error("no weak_scaling_*.csv found, run scripts/weak_scaling_mpi.jl first")

# minimal CSV reader: returns a Dict column name => vector of strings
function read_csv(path)
    lines = filter(!isempty, strip.(readlines(path)))
    cols  = split(lines[1], ",")
    rows  = [split(l, ",") for l in lines[2:end]]
    return Dict(c => [r[i] for r in rows] for (i, c) in enumerate(cols))
end
num(v) = parse.(Float64, v)

fig = Figure(size=(1200, 520))
axE = Axis(fig[1, 1]; xlabel="number of GPUs", ylabel="parallel efficiency t_it(1) / t_it(N)",
           xscale=log2, title="Weak scaling efficiency")
axT = Axis(fig[1, 2]; xlabel="number of GPUs", ylabel="T_eff per GPU [GB/s]",
           xscale=log2, title="Effective memory throughput per GPU")
alln = Float64[]
for (k, f) in enumerate(sort(files))
    d     = read_csv(joinpath(srcdir, f))
    # the file name tells the series apart: weak_scaling_<machine>[_smooth_hide|_smooth_nohide].csv
    tag   = occursin("_smooth_hide", f) ? ", smooth, hide_comm" : occursin("_smooth_nohide", f) ? ", smooth, no hiding" : ""
    label = "$(d["machine"][1]), local $(d["local_n"][1])³ per GPU$(tag)"
    n     = num(d["nprocs"]); p = sortperm(n); n = n[p]
    t     = num(d["t_it_s"])[p]
    col   = Makie.wong_colors()[mod1(k, 7)]
    scatterlines!(axE, n, t[1] ./ t; color=col, label=label)
    scatterlines!(axT, n, num(d["T_eff_per_proc_GBs"])[p]; color=col, label=label)
    append!(alln, n)
end
hlines!(axE, [1.0]; color=:gray, linestyle=:dash, label="ideal")
ylims!(axE, 0.6, 1.05); ylims!(axT, 0, nothing)
alln = sort(unique(alln))
for ax in (axE, axT)
    ax.xticks = (alln, string.(Int.(alln)))
end
Legend(fig[2, 1], axE; orientation=:horizontal, framevisible=false)
Legend(fig[2, 2], axT; orientation=:horizontal, framevisible=false)

mkpath(outdir)
save(joinpath(outdir, "weak_scaling.png"), fig)
println("saved out/benchmark_weak_scaling/weak_scaling.png")

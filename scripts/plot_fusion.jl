# Plot the kernel fusion comparison written by scripts/benchmark_fusion.jl.
# Reads results/fusion_<machine>.csv and writes
#   doc/figures/fusion.png : time per inner iteration and T_eff, unfused (d335605^) vs fused (HEAD), per grid size
#
# Usage (from the repository root):
#   julia --project=. scripts/plot_fusion.jl            # first results/fusion_*.csv
#   $env:MACHINE="rtx5070ti"; julia --project=. scripts/plot_fusion.jl

using CairoMakie
using Printf

resdir = joinpath(@__DIR__, "..", "results")
files  = filter(f -> startswith(f, "fusion_") && endswith(f, ".csv"), readdir(resdir))
isempty(files) && error("no results/fusion_*.csv found, run scripts/benchmark_fusion.jl first")
file   = haskey(ENV, "MACHINE") ? "fusion_$(ENV["MACHINE"]).csv" : sort(files)[1]

# minimal CSV reader: returns a Dict column name => vector of strings
function read_csv(path)
    lines = filter(!isempty, strip.(readlines(path)))
    cols  = split(lines[1], ",")
    rows  = [split(l, ",") for l in lines[2:end]]
    return Dict(c => [r[i] for r in rows] for (i, c) in enumerate(cols))
end
num(v) = parse.(Float64, v)

d       = read_csv(joinpath(resdir, file))
ns      = sort(unique(Int.(num(d["nx"]))))
vars    = ["unfused", "fused"]
labels  = ["before fusion (d335605^, 17 launches)", "after fusion (HEAD, 4 launches)"]
cols    = Makie.wong_colors()[[1, 2]]
# last entry per (variant, n) wins, so a re-run replaces older numbers
pick(col, v, n) = num(d[col])[findlast(i -> d["variant"][i] == v && Int(num(d["nx"])[i]) == n, eachindex(d["nx"]))]

xs    = repeat(1:length(ns), inner=2)
dodge = repeat(1:2, outer=length(ns))
t     = [pick("t_it_s", v, n) for n in ns for v in vars]
Te    = [pick("T_eff_GBs", v, n) for n in ns for v in vars]
Tk    = [pick("T_kern_GBs", v, n) for n in ns for v in vars]

fig = Figure(size=(1200, 520))
axt = Axis(fig[1, 1]; xlabel="grid size n (n³ cells)", ylabel="time per inner iteration [ms]",
           title="Time per iteration ($(d["device"][1]))", xticks=(1:length(ns), string.(ns)))
axT = Axis(fig[1, 2]; xlabel="grid size n (n³ cells)", ylabel="throughput [GB/s]",
           title="Effective memory throughput", xticks=(1:length(ns), string.(ns)))
barplot!(axt, xs, 1e3 .* t; dodge=dodge, color=cols[dodge],
         bar_labels=[@sprintf("%.2f", 1e3 * v) for v in t], label_size=14)
# speed-up above each pair
for (k, n) in enumerate(ns)
    s = pick("t_it_s", "unfused", n) / pick("t_it_s", "fused", n)
    text!(axt, k, 1e3 * pick("t_it_s", "unfused", n); text=@sprintf("%.2f× faster", s),
          align=(:center, :bottom), offset=(0, 22), fontsize=15, font=:bold)
end
ylims!(axt, 0, 1.3e3 * maximum(t))
barplot!(axT, xs, Te; dodge=dodge, color=cols[dodge], bar_labels=[@sprintf("%.0f", v) for v in Te], label_size=14)
# kernel traffic / t_it: what each variant really moves (dodge offsets match the bar centres)
xk = xs .+ (dodge .- 1.5) .* 0.4
scatter!(axT, xk, Tk; color=:black, marker=:hline, markersize=40, strokewidth=0)
ylims!(axT, 0, 1.15 * maximum(Tk))

elems = [PolyElement(color=c) for c in cols]
Legend(fig[2, 1:2], [elems..., MarkerElement(color=:black, marker=:hline, markersize=30)],
       [labels..., "kernel traffic / t_it (bars: T_eff = A_eff / t_it, same A_eff for both)"];
       orientation=:horizontal, framevisible=false)

figdir = joinpath(@__DIR__, "..", "doc", "figures")
mkpath(figdir)
save(joinpath(figdir, "fusion.png"), fig)
println("saved doc/figures/fusion.png from results/", file)

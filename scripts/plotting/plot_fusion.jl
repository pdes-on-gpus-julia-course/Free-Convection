# From the repository root: julia --project=. scripts/plotting/plot_fusion.jl
include("common.jl")
using Printf

resdir = joinpath(RESULTS, "fusion")
files  = filter(f -> startswith(f, "fusion_") && endswith(f, ".csv"), readdir(resdir))
isempty(files) && error("No fusion_*.csv in $resdir")
file   = length(files) == 1 ? only(files) : "fusion_$(ENV["MACHINE"]).csv"

d       = read_csv(joinpath(resdir, file))
ns      = sort(unique(Int.(num(d["nx"]))))
vars    = ["unfused", "fused"]
labels  = ["Unfused, 6 kernels + 12 boundary updates", "Fused, 4 kernels"]
cols    = Makie.wong_colors()[[1, 2]]
# last entry per (variant, n) wins, so a re-run replaces older numbers
pick(col, v, n) = num(d[col])[findlast(i -> d["variant"][i] == v && Int(num(d["nx"])[i]) == n, eachindex(d["nx"]))]

xs    = repeat(1:length(ns), inner=2)
dodge = repeat(1:2, outer=length(ns))
t     = [pick("t_it_s", v, n) for n in ns for v in vars]
Te    = [pick("T_eff_GBs", v, n) for n in ns for v in vars]
Tk    = [pick("T_kern_GBs", v, n) for n in ns for v in vars]

fig = Figure(size=(1200, 520))
axt = Axis(fig[1, 1]; xlabel=L"grid size $n$ ($n^3$ cells)", ylabel="time per inner iteration [ms]",
           title="Time per iteration ($(d["device"][1]))", xticks=(1:length(ns), string.(ns)))
axT = Axis(fig[1, 2]; xlabel=L"grid size $n$ ($n^3$ cells)", ylabel="throughput [GB/s]",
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
# Idealized traffic estimate. The horizontal markers match the bar centres.
xk = xs .+ (dodge .- 1.5) .* 0.4
scatter!(axT, xk, Tk; color=:black, marker=:hline, markersize=40, strokewidth=0)
ylims!(axT, 0, 1.15 * maximum(Tk))

elems = [PolyElement(color=c) for c in cols]
Legend(fig[2, 1:2], [elems..., MarkerElement(color=:black, marker=:hline, markersize=30)],
       [labels..., "Estimated kernel traffic / t_it"];
       orientation=:horizontal, framevisible=false)

save_plot("fusion.png", fig)

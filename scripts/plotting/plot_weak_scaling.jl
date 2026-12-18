# From the repository root: julia --project=. scripts/plotting/plot_weak_scaling.jl
include("common.jl")
using Printf

# The archive has one file per series. New Slurm jobs each write their own file.
function read_series(folder)
    data = Dict{Tuple{String,Int,Symbol},Dict{Int,Tuple{Float64,Float64}}}()
    for file in readdir(folder)
        startswith(file, "weak_scaling_") && endswith(file, ".csv") || continue
        mode = occursin("_smooth_nohide", file) ? :nohide :
               occursin("_smooth_hide", file) ? :hide : :baseline
        d = read_csv(joinpath(folder, file))
        for i in eachindex(d["nprocs"])
            key = (d["machine"][i], parse(Int, d["local_n"][i]), mode)
            points = get!(data, key, Dict{Int,Tuple{Float64,Float64}}())
            n = parse(Int, d["nprocs"][i])
            haskey(points, n) && error("Duplicate $n-process measurement for $key")
            points[n] = (parse(Float64, d["t_it_s"][i]), parse(Float64, d["T_eff_per_proc_GBs"][i]))
        end
    end
    isempty(data) && error("No weak scaling measurements in $folder")
    return data
end

function plot_weak_scaling(data, filename)
    fig = Figure(size=(1150, 510))
    axE = Axis(fig[1, 1]; ylabel=L"Weak scaling efficiency $t(1) / t(N)$",
               title="Stokes iteration including halo exchange", xscale=log2)
    axT = Axis(fig[1, 2]; ylabel=L"$T_\mathrm{eff}$ per GPU [GB/s]",
               title="Effective memory throughput", xscale=log2)
    styles = Dict(:baseline => ("Baseline", 1, :circle, :solid),
                  :nohide   => ("Smooth, no hiding", 2, :rect, :dash),
                  :hide     => ("Smooth, hiding", 3, :diamond, :solid))
    counts = Int[]
    max_throughput = 0.0
    for key in sort(collect(keys(data)); by=k -> (k[1], k[2], styles[k[3]][2]))
        machine, local_n, mode = key
        points = data[key]
        haskey(points, 1) || error("Missing 1-GPU baseline for $key")
        n = sort(collect(keys(points)))
        append!(counts, n)
        name, color, marker, linestyle = styles[mode]
        label = "$name ($machine, $(local_n)³ per GPU)"
        style = (; label, color=Makie.wong_colors()[color], marker, linestyle,
                   markersize=13, linewidth=2.5)
        efficiency = [points[1][1] / points[i][1] for i in n]
        scatterlines!(axE, n, efficiency; style...)
        throughput = [points[i][2] for i in n]
        max_throughput = max(max_throughput, maximum(throughput))
        scatterlines!(axT, n, throughput; style...)
        text!(axE, n[end], efficiency[end]; text=@sprintf("%.2f", efficiency[end]),
              offset=(10, 0), align=(:left, :center), fontsize=14)
    end
    hlines!(axE, [1.0]; color=:gray, linestyle=:dot)
    axE.xautolimitmargin = (0.05, 0.13)
    ylims!(axT, 0, 1.08 * max_throughput)
    ticks = sort(unique(counts))
    for ax in (axE, axT)
        ax.xticks = (ticks, string.(ticks))
        ax.xlabel = "Number of GPUs"
    end
    Legend(fig[2, 1:2], axE; orientation=:horizontal, framevisible=false, nbanks=cld(length(data), 3))
    save_plot(filename, fig)
end

series = read_series(joinpath(RESULTS, "weak_scaling"))
baseline = filter(pair -> first(pair)[3] == :baseline, series)
isempty(baseline) || plot_weak_scaling(baseline, "weak_scaling.png")
length(series) > length(baseline) && plot_weak_scaling(series, "weak_scaling_hide_comm.png")

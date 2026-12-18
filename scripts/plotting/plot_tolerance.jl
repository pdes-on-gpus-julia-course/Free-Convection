# From the repository root: julia --project=. scripts/plotting/plot_tolerance.jl
include("common.jl")

N = parse(Int, get(ENV, "N", "64"))
resdir = joinpath(RESULTS, "tolerance")

# The archive combines both precisions. New runs write one file per precision
# so rerunning a sweep never appends duplicate samples.
function read_study(kind)
    base = joinpath(resdir, "$(kind)_N$N")
    isfile("$base.csv") && return read_csv("$base.csv")
    d = read_csv("$(base)_Float64.csv")
    if isfile("$(base)_Float32.csv")
        f32 = read_csv("$(base)_Float32.csv")
        for name in keys(d)
            append!(d[name], f32[name])
        end
    end
    return d
end

steps, summ = read_study("steps"), read_study("summary")
step_tol = num(steps["tol"])
runs  = unique(zip(steps["precision"], step_tol))          # (precision, εtol), reference first
ref   = runs[1]
rows(r) = findall(i -> (steps["precision"][i], step_tol[i]) == r, eachindex(steps["it"]))
get_col(r, c) = num(steps[c][rows(r)])
tols    = sort(unique(last.(runs)))
color(r)  = Makie.wong_colors()[findfirst(==(r[2]), tols)]
style(r)  = r[1] == "Float32" ? :dash : :solid
label(r)  = L"%$(r[1]), $\varepsilon_\mathrm{tol} = 10^{%$(round(Int, log10(r[2])))}$"
pos(x)    = ifelse.(x .> 0, x, NaN)                                  # log axes: hide exact zeros
decades   = (10.0 .^ (-14:2), [rich("10", superscript(string(k))) for k in -14:2])  # ticks at integer powers of 10

vrms_ref, nu_ref = get_col(ref, "Vrms"), get_col(ref, "Nu")
backend = uppercase(only(unique(summ["backend"])))

fig1 = Figure(size=(1500, 520))
ax_T  = Axis(fig1[1, 1]; xlabel="Completed temperature updates", ylabel=L"\|T - T_\mathrm{ref}\|_2 / \|T_\mathrm{ref}\|_2", yscale=log10, yticks=decades, title="Temperature field")
ax_V  = Axis(fig1[1, 2]; xlabel="Completed temperature updates", ylabel=L"|V_\mathrm{rms} - V_\mathrm{rms,ref}| / V_\mathrm{rms,ref}", yscale=log10, yticks=decades, title="RMS velocity")
ax_Nu = Axis(fig1[1, 3]; xlabel="Completed temperature updates", ylabel=L"|\mathrm{Nu} - \mathrm{Nu}_\mathrm{ref}| / \mathrm{Nu}_\mathrm{ref}", yscale=log10, yticks=decades, title="Nusselt number")
fig2 = Figure(size=(1400, 560))
ax_w  = Axis(fig2[1, 1]; xlabel="Completed temperature updates", ylabel="wall time between samples [s]", yscale=log10,
             yticks=[0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10],
             title="Cost per sample ($backend, $(N)³)")
ax_p  = Axis(fig2[1, 2]; xlabel="total wall time [s]", ylabel=L"$\|T - T_\mathrm{ref}\|_2 / \|T_\mathrm{ref}\|_2$ at the last sample",
             xscale=log10, yscale=log10, xticks=[2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000],
             yticks=decades, title="Accuracy vs. cost")

for r in runs
    it = get_col(r, "it") .- 1   # sampled before the temperature advance
    it == 0:length(vrms_ref)-1 || error("Inconsistent sample indices for $r")
    kw = (color=color(r), linestyle=style(r), label=label(r))
    lines!(ax_w, it[2:end], get_col(r, "wall_step_s")[2:end]; kw...)  # step 1 includes compilation
    r == ref && continue
    lines!(ax_T,  it, pos(get_col(r, "errL2_rel")); kw...)
    lines!(ax_V,  it, pos(abs.(get_col(r, "Vrms") .- vrms_ref) ./ vrms_ref); kw...)
    lines!(ax_Nu, it, pos(abs.(get_col(r, "Nu") .- nu_ref) ./ nu_ref); kw...)
end
# accuracy vs. cost: one line per precision through its tolerances, labelled with εtol and iterations per step
ws, es, its = num(summ["wall_s"]), Float64[], num(summ["iter_per_step"])
for prec in ("Float64", "Float32")
    idx = [i for i in eachindex(ws) if summ["precision"][i] == prec && (prec, num(summ["tol"])[i]) != ref]
    isempty(idx) && continue
    e = [get_col((prec, num(summ["tol"])[i]), "errL2_rel")[end] for i in idx]
    append!(es, e)
    f32 = prec == "Float32"
    scatterlines!(ax_p, ws[idx], e; color=:gray40, linestyle=f32 ? :dash : :solid,
                  marker=f32 ? :utriangle : :circle, markersize=16,
                  markercolor=[color((prec, num(summ["tol"])[i])) for i in idx])
    for (k, i) in enumerate(idx)   # Float64 labels left of the point, Float32 above-right: both sides of a falling line stay free
        p10 = round(Int, log10(num(summ["tol"])[i]))
        text!(ax_p, ws[i], e[k]; text=L"$\varepsilon_\mathrm{tol} = 10^{%$(p10)}$, %$(round(Int, its[i])) it/step", fontsize=13,
              align=f32 ? (:left, :bottom) : (:right, :center), offset=f32 ? (10, 6) : (-12, 0))
    end
end
vlines!(ax_p, ws[1]; color=:gray, linestyle=:dot)
text!(ax_p, ws[1], maximum(es) * 6; text=" reference\n $(round(Int, ws[1])) s", fontsize=13, align=(:left, :top))
# limits with room for every marker and label (data span ≈ 13-260 s and 2e-5-1e-2; labels span ≈ 0.7 decades)
xlims!(ax_p, minimum(ws) / 8, maximum(ws) * 7)
ylims!(ax_p, minimum(es) / 4, maximum(es) * 8)
# legends below the axes so they never cover the data
Legend(fig1[2, 1:3], ax_T; orientation=:horizontal, nbanks=2, framevisible=false)
Legend(fig2[2, 1], ax_w; orientation=:horizontal, nbanks=3, framevisible=false)
Legend(fig2[2, 2], [MarkerElement(marker=:circle, color=:black), MarkerElement(marker=:utriangle, color=:black),
                    LineElement(color=:gray, linestyle=:dot)],
       ["Float64", "Float32", "reference run"]; orientation=:horizontal, framevisible=false)

save_plot("tolerance_error.png", fig1)
save_plot("tolerance_cost.png", fig2)

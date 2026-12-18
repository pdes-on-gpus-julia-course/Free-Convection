# From the repository root: julia --project=. scripts/plotting/plot_verification.jl
# Plots the verification runs (examples/verify_rayleigh_taylor.jl, examples/verify_blankenbach.jl, examples/verify_onset.jl).
include("common.jl")

resdir = joinpath(RESULTS, "verification")
colors = Makie.wong_colors()
decades = (10.0 .^ (-4:0), [rich("10", superscript(string(k))) for k in -4:0])

# Rayleigh-Taylor: growth rate scaled by ρgα ΔT h / (4η) = 1/8 (h = 1/2, ρgα = ΔT = η = 1)
nys = [32, 64, 128]
rt = Dict(ny => read_csv(joinpath(resdir, "rayleigh_taylor_ny$ny.csv")) for ny in nys)
kh_theory = 10 .^ range(log10(0.2), log10(10), 200)
s_theory = (tanh.(kh_theory) .- kh_theory .* sech.(kh_theory) .^ 2) ./ kh_theory

fig = Figure(size=(1300, 520), fontsize=18)
khticks = ([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
ax1 = Axis(fig[1, 1]; xlabel=L"kh", ylabel=L"s \cdot 4\eta / (\rho_0 g\alpha \Delta T\, h)", xscale=log10, xticks=khticks,
           title="Rayleigh–Taylor growth rate (one Stokes solve)")
lines!(ax1, kh_theory, s_theory; color=:black, label="linear theory")
for (i, ny) in enumerate(nys)
    scatter!(ax1, num(rt[ny]["kh"]), num(rt[ny]["s_num"]) .* 8; color=colors[i], markersize=11, label=L"h/\Delta y = %$(ny ÷ 2)")
end
axislegend(ax1; position=:rt)
ax2 = Axis(fig[1, 2]; xlabel=L"h / \Delta y", ylabel=L"|s - s_\mathrm{theory}| / s_\mathrm{theory}", xscale=log2, yscale=log10,
           yticks=decades, xticks=(nys .÷ 2, string.(nys .÷ 2)), title="Convergence")
for (j, kh) in enumerate((0.25, 1.5, 8.0))
    err = [abs(num(rt[ny]["rel_err"])[argmin(abs.(num(rt[ny]["kh"]) .- kh))]) for ny in nys]
    scatterlines!(ax2, nys .÷ 2, err; color=colors[3 + j], markersize=11, label=L"kh \approx %$(kh)")
end
lines!(ax2, nys .÷ 2, 0.06 .* (16 ./ (nys .÷ 2)); color=:gray, linestyle=:dash, label=L"\propto \Delta y")
axislegend(ax2; position=:rt)
save_plot("verification_rayleigh_taylor.png", fig)

# Blankenbach case 1a: time series at the finest grid and error against the benchmark
bb = read_csv(joinpath(resdir, "blankenbach_1a.csv"))
nyb = parse.(Int, bb["ny"])
Nu_ref, vrms_ref = num(bb["Nu_ref"])[1], num(bb["vrms_ref"])[1]
ts = read_csv(joinpath(resdir, "blankenbach_1a_ny$(lpad(nyb[end], 3, '0')).csv"))
fig = Figure(size=(1300, 520), fontsize=18)
ax1 = Axis(fig[1, 1]; xlabel=L"t\,\kappa / l_y^2", ylabel=L"\mathrm{Nu}", title=L"Blankenbach 1a, $\mathrm{Ra} = 10^4$, $%$(nyb[end])^2$ cells")
ax1r = Axis(fig[1, 1]; ylabel=L"v_\mathrm{rms}\, l_y / \kappa", yaxisposition=:right, ylabelcolor=colors[2], yticklabelcolor=colors[2])
hidespines!(ax1r); hidexdecorations!(ax1r)
lines!(ax1, num(ts["t"]), num(ts["Nu"]); color=colors[1])
lines!(ax1r, num(ts["t"]), num(ts["vrms"]); color=colors[2])
hlines!(ax1, [Nu_ref]; color=colors[1], linestyle=:dash)
hlines!(ax1r, [vrms_ref]; color=colors[2], linestyle=:dash)
ax2 = Axis(fig[1, 2]; xlabel=L"l_y / \Delta y", ylabel="relative error", xscale=log2, yscale=log10, yticks=decades,
           xticks=(nyb, string.(nyb)), title=L"Error against $\mathrm{Nu} = %$(Nu_ref)$, $v_\mathrm{rms} = %$(vrms_ref)$")
scatterlines!(ax2, nyb, abs.(num(bb["err_Nu"])); color=colors[1], markersize=11, label=L"\mathrm{Nu}")
scatterlines!(ax2, nyb, abs.(num(bb["err_vrms"])); color=colors[2], markersize=11, label=L"v_\mathrm{rms}")
lines!(ax2, nyb, abs(num(bb["err_vrms"])[1]) .* (nyb[1] ./ nyb); color=:gray, linestyle=:dash, label=L"\propto \Delta y")
axislegend(ax2; position=:rt)
save_plot("verification_blankenbach.png", fig)

# Onset of convection (examples/verify_onset.jl): growth rate against Ra, and Ra_c (zero crossing) against resolution
nyo = [32, 48, 64, 96]
on = Dict(ny => read_csv(joinpath(resdir, "onset_ny$(lpad(ny, 3, '0')).csv")) for ny in nyo)
Ra_c_theory = num(on[nyo[1]]["Ra_c_theory"])[1]
function zero_crossing(Ra, σ)
    i = findfirst(>(0), σ)
    return Ra[i-1] - σ[i-1] * (Ra[i] - Ra[i-1]) / (σ[i] - σ[i-1])
end
Ra_c = [zero_crossing(num(on[ny]["Ra"]), num(on[ny]["sigma"])) for ny in nyo]
fig = Figure(size=(1300, 520), fontsize=18)
ax1 = Axis(fig[1, 1]; xlabel=L"\mathrm{Ra}", ylabel=L"growth rate $\sigma\, l_y^2 / \kappa$", title="Onset of convection, box 2:1, free slip")
hlines!(ax1, [0.0]; color=:black, linewidth=1)
vlines!(ax1, [Ra_c_theory]; color=:black, linestyle=:dash, label=L"theory $\mathrm{Ra}_c = %$(round(Ra_c_theory; digits=1))$")
for (i, ny) in enumerate(nyo)
    scatterlines!(ax1, num(on[ny]["Ra"]), num(on[ny]["sigma"]); color=colors[i], markersize=11, label=L"l_y/\Delta y = %$(ny)")
end
axislegend(ax1; position=:lt)
err = (Ra_c .- Ra_c_theory) ./ Ra_c_theory
ax2 = Axis(fig[1, 2]; xlabel=L"l_y / \Delta y", ylabel=L"(\mathrm{Ra}_c - \mathrm{Ra}_{c,\mathrm{theory}}) / \mathrm{Ra}_{c,\mathrm{theory}}", xscale=log2, yscale=log10,
           yticks=decades, xticks=(nyo, string.(nyo)), title="Error of the measured onset")
scatterlines!(ax2, nyo, err; color=colors[1], markersize=11, label=L"measured $\mathrm{Ra}_c$")
lines!(ax2, nyo, err[1] .* (nyo[1] ./ nyo); color=:gray, linestyle=:dash, label=L"\propto \Delta y")
axislegend(ax2; position=:rt)
save_plot("verification_onset.png", fig)
for (ny, r, e) in zip(nyo, Ra_c, err)
    println("ny = $ny  Ra_c = $(round(r; digits=1))  ($(round(100e; digits=1)) %)")
end

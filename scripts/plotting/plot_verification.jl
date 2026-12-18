# From the repository root: julia --project=. scripts/plotting/plot_verification.jl
# Plots the two verification runs (examples/verify_rayleigh_taylor.jl, examples/verify_blankenbach.jl).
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
ax1 = Axis(fig[1, 1]; xlabel="kh", ylabel="s · 4η / (ρ₀gα ΔT h)", xscale=log10, xticks=khticks,
           title="Rayleigh–Taylor growth rate (one Stokes solve)")
lines!(ax1, kh_theory, s_theory; color=:black, label="linear theory")
for (i, ny) in enumerate(nys)
    scatter!(ax1, num(rt[ny]["kh"]), num(rt[ny]["s_num"]) .* 8; color=colors[i], markersize=11, label="h/Δy = $(ny ÷ 2)")
end
axislegend(ax1; position=:rt)
ax2 = Axis(fig[1, 2]; xlabel="h / Δy", ylabel="|s − s_theory| / s_theory", xscale=log2, yscale=log10,
           yticks=decades, xticks=(nys .÷ 2, string.(nys .÷ 2)), title="Convergence")
for (j, kh) in enumerate((0.25, 1.5, 8.0))
    err = [abs(num(rt[ny]["rel_err"])[argmin(abs.(num(rt[ny]["kh"]) .- kh))]) for ny in nys]
    scatterlines!(ax2, nys .÷ 2, err; color=colors[3 + j], markersize=11, label="kh ≈ $kh")
end
lines!(ax2, nys .÷ 2, 0.06 .* (16 ./ (nys .÷ 2)); color=:gray, linestyle=:dash, label="∝ Δy")
axislegend(ax2; position=:rt)
save_plot("verification_rayleigh_taylor.png", fig)

# Blankenbach case 1a: time series at the finest grid and error against the benchmark
bb = read_csv(joinpath(resdir, "blankenbach_1a.csv"))
nyb = parse.(Int, bb["ny"])
Nu_ref, vrms_ref = num(bb["Nu_ref"])[1], num(bb["vrms_ref"])[1]
ts = read_csv(joinpath(resdir, "blankenbach_1a_ny$(lpad(nyb[end], 3, '0')).csv"))
fig = Figure(size=(1300, 520), fontsize=18)
ax1 = Axis(fig[1, 1]; xlabel="t κ / l_y²", ylabel="Nu", title="Blankenbach 1a, Ra = 10⁴, $(nyb[end])² cells")
ax1r = Axis(fig[1, 1]; ylabel="v_rms l_y / κ", yaxisposition=:right, ylabelcolor=colors[2], yticklabelcolor=colors[2])
hidespines!(ax1r); hidexdecorations!(ax1r)
lines!(ax1, num(ts["t"]), num(ts["Nu"]); color=colors[1])
lines!(ax1r, num(ts["t"]), num(ts["vrms"]); color=colors[2])
hlines!(ax1, [Nu_ref]; color=colors[1], linestyle=:dash)
hlines!(ax1r, [vrms_ref]; color=colors[2], linestyle=:dash)
ax2 = Axis(fig[1, 2]; xlabel="l_y / Δy", ylabel="relative error", xscale=log2, yscale=log10, yticks=decades,
           xticks=(nyb, string.(nyb)), title="Error against Nu = $Nu_ref, v_rms = $vrms_ref")
scatterlines!(ax2, nyb, abs.(num(bb["err_Nu"])); color=colors[1], markersize=11, label="Nu")
scatterlines!(ax2, nyb, abs.(num(bb["err_vrms"])); color=colors[2], markersize=11, label="v_rms")
lines!(ax2, nyb, abs(num(bb["err_vrms"])[1]) .* (nyb[1] ./ nyb); color=:gray, linestyle=:dash, label="∝ Δy")
axislegend(ax2; position=:rt)
save_plot("verification_blankenbach.png", fig)

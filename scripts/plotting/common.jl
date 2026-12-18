# Shared by the four plotting scripts. The archive is read-only.
using CairoMakie

# LaTeX fonts (Computer Modern) for all text; math in labels uses L"..." strings
set_theme!(theme_latexfonts())

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const RESULTS = get(ENV, "RESULTS_DIR", joinpath(ROOT, "results"))
const FIGURES = get(ENV, "FIGURES_DIR", joinpath(ROOT, "out", "figures"))

function save_plot(name, figure)
    mkpath(FIGURES)
    path = joinpath(FIGURES, name)
    save(path, figure)
    println("Saved ", path)
end

# These CSVs use only unquoted fields without embedded commas.
function read_csv(path)
    lines = filter(!isempty, strip.(readlines(path)))
    length(lines) > 1 || error("No measurements in $path")
    names = split(first(lines), ",")
    rows = [split(line, ",") for line in lines[2:end]]
    all(row -> length(row) == length(names), rows) || error("Inconsistent columns in $path")
    return Dict(name => [row[i] for row in rows] for (i, name) in enumerate(names))
end

num(values) = parse.(Float64, values)

# Render Julia sources as Markdown without executing simulations (lecture 8).
#   julia --project=doc/literate doc/literate/make.jl          (from the repository root)
# Commit the regenerated pages with the source changes. CI checks for drift.
#
# The scripts are plain Julia files, not written in Literate's format, so `docs_as_text` adapts them first
# (only for the rendering, the scripts themselves are unchanged):
#   - docstrings ("""...""" at the start of a line, before a function) become the Markdown text of the page;
#   - ordinary comments ("# ..." at the start of a line) stay code comments ("## ..." in Literate's format)
#     instead of being turned into text.
using Literate

const ROOT    = joinpath(@__DIR__, "..", "..")
const OUTDIR  = joinpath(ROOT, "doc", "md")
const PAGES = [
    "examples/run_convection.jl"       => "Run the 3D model",
    "examples/validation.jl"           => "Sample a convection run",
    "src/solver_mpi.jl"               => "Multi-GPU convection with communication hiding",
    "src/kernels_3d.jl"               => "Staggered-grid kernels",
    "src/numerics.jl"                 => "Time step and damping",
    "src/solver_xpu.jl"               => "Single-device solver",
    "src/solver_mpi_baseline.jl"      => "MPI baseline",
    "examples/free_convection_2d.jl"   => "2D convection in Julia",
    "examples/free_convection_3d_cpu.jl" => "3D convection in Julia",
]

const DOC_OPENERS = ("@doc raw\"\"\"", "\"\"\"")   # raw docstrings (LaTeX-safe) and plain ones

function docs_as_text(content)
    out = String[]
    in_doc, raw = false, false
    for line in split(content, '\n')
        opener = in_doc ? nothing : findfirst(o -> startswith(line, o), DOC_OPENERS)
        if opener !== nothing
            # opening """ (any text after it on the same line belongs to the docstring)
            in_doc, raw = true, opener == 1
            rest = line[ncodeunits(DOC_OPENERS[opener])+1:end]
            !isempty(rest) && push!(out, "# " * rest)
        elseif in_doc
            if startswith(line, "\"\"\"")
                in_doc = false
            else
                # a plain """ string needs escaped \\ and \$; show them as the docstring does
                text = raw ? line : replace(line, "\\\\" => "\\", "\\\$" => "\$")
                push!(out, isempty(text) ? "#" : "# " * text)
            end
        elseif occursin(r"^\s*#", line)
            # "# comment" -> "## comment" (also when indented): stays a comment in the code
            push!(out, replace(line, r"^(\s*)#" => s"\1##"))
        else
            push!(out, line)
        end
    end
    return join(out, '\n')
end

for (path, title) in PAGES
    header = "# # $title\n#\n# [Project](../../README.md) · [Julia source](../../$path) · [Run guide](../setup.md)\n#\n"
    render(code) = header * docs_as_text(code)
    Literate.markdown(joinpath(ROOT, path), OUTDIR; preprocess=render,
                      postprocess=content -> rstrip(content) * "\n",
                      execute=false, documenter=false, credit=false)
end

# Render the solver scripts into Markdown with Literate.jl (lecture 8). The scripts are not executed (they need a
# GPU and MPI). Output: doc/md/<script>.md, rendered by GitHub.
#   julia --project=doc/literate doc/literate/make.jl          (from the repository root)
# Run it by hand after changing one of the scripts below, and commit the regenerated doc/md/*.md.
#
# The scripts are plain Julia files, not written in Literate's format, so `docs_as_text` adapts them first
# (only for the rendering, the scripts themselves are unchanged):
#   - docstrings ("""...""" at the start of a line, before a function) become the Markdown text of the page;
#   - ordinary comments ("# ..." at the start of a line) stay code comments ("## ..." in Literate's format)
#     instead of being turned into text.
using Literate

const ROOT    = joinpath(@__DIR__, "..", "..")
const OUTDIR  = joinpath(ROOT, "doc", "md")
const SCRIPTS = ["free_convection_2d_template.jl",
                 "free_convection_3d.jl",
                 "free_convection_3d_xpu.jl",
                 "free_convection_3d_xpu_mpi_smooth.jl",
                 joinpath("src", "kernels_3d.jl")]      # the shared kernels, with their docstrings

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

for s in SCRIPTS
    Literate.markdown(joinpath(ROOT, s), OUTDIR; preprocess=docs_as_text,
                      execute=false, documenter=false, credit=false)
end

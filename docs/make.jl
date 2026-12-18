# Builds the documentation website from the existing Markdown files:
#   julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # once
#   julia --project=docs docs/make.jl                          # then open docs/build/index.html
#
# The pages are not duplicated in the repository. This script copies README.md, doc/*.md, results/README.md
# and the Literate pages in doc/md/ to docs/src/ (not tracked), and rewrites what GitHub renders but
# Documenter does not: <img> tags, $$ math blocks, and relative links to files that are not part of the site.
using Documenter

const ROOT = normpath(joinpath(@__DIR__, ".."))
const SRC  = joinpath(@__DIR__, "src")
const REPO = "https://github.com/pdes-on-gpus-julia-course/Free-Convection/blob/main/"

# repository file => page on the site
const PAGES = Dict(
    "README.md"          => "index.md",
    "doc/model.md"       => "model.md",
    "doc/validation.md"  => "validation.md",
    "doc/tolerance.md"   => "tolerance.md",
    "doc/performance.md" => "performance.md",
    "doc/setup.md"       => "setup.md",
    "results/README.md"  => "results.md",
)
for f in readdir(joinpath(ROOT, "doc", "md"))
    endswith(f, ".md") && (PAGES["doc/md/$f"] = "code/$f")
end
const ASSET_DIRS = ("doc/figures" => "figures", "doc/media" => "media")

# where a repository path ends up: a site page, a copied asset, or nothing (then link to GitHub)
function site_path(repo_path)
    haskey(PAGES, repo_path) && return PAGES[repo_path]
    repo_path == "doc/md" && return "code/run_convection.md"       # the folder of Literate pages
    for (from, to) in ASSET_DIRS
        startswith(repo_path, from * "/") && return to * repo_path[length(from)+1:end]
    end
    return nothing
end

function rewrite_link(target, page_repo, page_site)
    occursin(r"^[a-z]+:", target) && return target          # http(s), mailto
    startswith(target, "#") && return target
    path, frag = occursin('#', target) ? split(target, '#'; limit=2) .|> String : (target, "")
    frag = isempty(frag) ? "" : "#" * frag
    repo_path = normpath(joinpath(dirname(page_repo), path))
    repo_path = replace(repo_path, '\\' => '/')
    dest = site_path(repo_path)
    dest === nothing && return REPO * rstrip(repo_path, '/') * frag
    rel = relpath(dest, dirname(page_site) == "" ? "." : dirname(page_site))
    return replace(rel, '\\' => '/') * frag
end

# $x$ (GitHub) -> ``x`` (Documenter), leaving code spans and escaped \$ alone
function inline_math(line)
    parts = split(line, r"`+[^`]*`+"; keepempty=true)
    codes = [m.match for m in eachmatch(r"`+[^`]*`+", line)]
    parts = [replace(p, r"(?<![\\$])\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)" => s"``\1``") for p in parts]
    return join([isodd(i) ? parts[(i + 1) ÷ 2] : codes[i ÷ 2] for i in 1:(length(parts) + length(codes))])
end

function convert_page(text, page_repo, page_site)
    out = String[]
    fence = ""
    in_math = false
    for line in split(text, '\n')
        m = match(r"^(`{3,}|~{3,})", line)
        if fence == "" && m !== nothing
            fence = m.captures[1]; push!(out, line); continue
        elseif fence != "" && startswith(line, fence)
            fence = ""; push!(out, line); continue
        elseif fence != ""
            push!(out, line); continue
        end
        if strip(line) == "\$\$"                                   # display math
            push!(out, in_math ? "```" : "```math"); in_math = !in_math; continue
        end
        in_math && (push!(out, line); continue)
        m = match(r"^\s*\$\$(.+)\$\$\s*$", line)                    # display math on one line
        if m !== nothing
            append!(out, ["```math", m.captures[1], "```"]); continue
        end
        line = inline_math(line)
        # <img src=".." alt=".."> (inside <p align=center>) -> Markdown images; <em> captions -> italics
        line = replace(line, r"<img src=\"([^\"]+)\"[^>]*?alt=\"([^\"]*)\"[^>]*>" => s"![\2](\1)")
        had_img = occursin("![", line) && occursin("<p", line)
        line = replace(line, r"</?p[^>]*>" => "", "<em>" => "*", "</em>" => "*")
        line = replace(line, r"(!?\[[^\]]*\])\(([^)\s]+)\)" => s -> begin
            m = match(r"(!?\[[^\]]*\])\(([^)\s]+)\)", s)
            m.captures[1] * "(" * rewrite_link(m.captures[2], page_repo, page_site) * ")"
        end)
        push!(out, line)
        had_img && push!(out, "")                                   # keep the caption a paragraph of its own
    end
    return join(out, '\n')
end

rm(SRC; force=true, recursive=true); mkpath(SRC)
for (from, to) in ASSET_DIRS
    cp(joinpath(ROOT, from), joinpath(SRC, to))
end
for (repo_path, page) in PAGES
    dest = joinpath(SRC, page)
    mkpath(dirname(dest))
    write(dest, convert_page(read(joinpath(ROOT, repo_path), String), repo_path, page))
end

code_pages = [
    "Run the 3D model"         => "code/run_convection.md",
    "Sample a convection run"  => "code/validation.md",
    "Multi-GPU solver"         => "code/solver_mpi.md",
    "Staggered-grid kernels"   => "code/kernels_3d.md",
    "Time step and damping"    => "code/numerics.md",
    "Single-device solver"     => "code/solver_xpu.md",
    "MPI baseline"             => "code/solver_mpi_baseline.md",
    "2D convection"            => "code/free_convection_2d.md",
    "3D convection on the CPU" => "code/free_convection_3d_cpu.md",
]
@assert sort(last.(code_pages)) == sort(filter(startswith("code/"), collect(values(PAGES))))

makedocs(;
    sitename = "Free convection on GPUs",
    authors  = "Qiyu Lu, David Doebel",
    repo     = Remotes.GitHub("pdes-on-gpus-julia-course", "Free-Convection"),
    remotes  = nothing,
    format   = Documenter.HTML(; prettyurls = get(ENV, "CI", nothing) == "true", edit_link = nothing,
                               repolink = "https://github.com/pdes-on-gpus-julia-course/Free-Convection",
                               inventory_version = "1.0.0",
                               size_threshold = nothing),
    pages = [
        "Home"        => "index.md",
        "Model"       => "model.md",
        "Validation"  => "validation.md",
        "Performance" => "performance.md",
        "Solver tolerance" => "tolerance.md",
        "Running the code" => "setup.md",
        "Data"        => "results.md",
        "Source code" => code_pages,
    ],
)

deploydocs(; repo = "github.com/pdes-on-gpus-julia-course/Free-Convection.git", devbranch = "main",
             push_preview = false)

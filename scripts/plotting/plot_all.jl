# From the repository root: julia --project=. scripts/plotting/plot_all.jl
# Keep each standalone plotting script's data and figure variables separate.
module Scaling
include("plot_scaling.jl")
end

module Fusion
include("plot_fusion.jl")
end

module WeakScaling
include("plot_weak_scaling.jl")
end

module Tolerance
include("plot_tolerance.jl")
end

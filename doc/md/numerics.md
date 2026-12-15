# Time step and damping

[Project](../../README.md) · [Julia source](../../src/numerics.jl) · [Run guide](../setup.md)

    advection_dt(rate_x, rate_y, rate_z)

CFL limit for a single unsplit upwind update. Each rate is the global
maximum absolute face velocity in that direction divided by its spacing.
For stationary flow only the separate diffusion limit restricts the step.

````julia
function advection_dt(rate_x, rate_y, rate_z)
    rate = rate_x + rate_y + rate_z
    isfinite(rate) && min(rate_x, rate_y, rate_z) >= 0 ||
        throw(DomainError(rate, "Expected finite, non-negative advection rates"))
    return iszero(rate) ? Inf : 0.9 / rate
end
````

    damping(β, numerator, denominator)

Update the dynamic relaxation coefficient using global dot products.
A zero search direction carries no information about the spectrum.
Keep the previous value until the next convergence check in that case.

````julia
function damping(β, numerator, denominator)
    isfinite(numerator) && isfinite(denominator) && denominator >= 0 ||
        throw(DomainError((numerator, denominator), "Invalid damping dot products"))
    iszero(denominator) && return β
    next_β = (1 - sqrt(abs(numerator) / denominator))^2
    isfinite(next_β) || throw(DomainError(next_β, "Non-finite damping coefficient"))
    return next_β
end
````

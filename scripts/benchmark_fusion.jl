# Kernel fusion: inner-iteration performance before vs after fusion (single GPU, Float64).
#
# Both variants run in the same process on the same arrays sizes:
#   - "unfused": the inner iteration of free_convection_3d_xpu.jl before commit d335605 (kernels copied verbatim
#                from d335605^ into the module Unfused below): update_V!, 12 broadcast boundary updates,
#                compute_ε̇!, compute_τ!, compute_R!, precondition!, update_D!  (5 kernels + 12 broadcasts)
#   - "fused":   compute! of the current free_convection_3d_xpu.jl (src/kernels_3d.jl):
#                compute_τ! (with ε̇), compute_R!, update_D! (with preconditioner and V update), boundary_V!  (4 kernels)
# One full inner iteration (without the convergence check and the β update) is timed with BenchmarkTools,
# exactly like do_benchmark=true in the solver.
#
# Columns of the CSV:
#   A_eff_GB    : course convention, identical for both variants (2x Vx,Vy,Vz,Dx,Dy,Dz + 1x P0,T)
#   T_eff_GBs   : A_eff / t_it  (the "effective" throughput, comparable between the variants)
#   A_kern_GB   : memory traffic the kernels really need (every array a kernel reads or writes counted once,
#                 perfect caching of the stencil neighbours, boundary faces neglected)
#   T_kern_GBs  : A_kern / t_it (how close each variant gets to the hardware bandwidth)
#
# Usage (from the repository root):
#   USE_GPU=true julia --project=. scripts/benchmark_fusion.jl
# Optional environment variables:
#   SIZES="128,256"     grid sizes (cubic n³)
#   MACHINE=rtx5070ti   label used in the CSV and the file name (default: host name)
#
# PowerShell example:
#   $env:USE_GPU="true"; $env:MACHINE="rtx5070ti"; julia --project=. scripts/benchmark_fusion.jl
# The result is appended to results/fusion_<machine>.csv; plot it with scripts/plot_fusion.jl.

ENV["USE_VISU"] = get(ENV, "USE_VISU", "false")   # no CairoMakie needed for the benchmark
include(joinpath(@__DIR__, "..", "free_convection_3d_xpu.jl"))   # fused kernels + compute! (in Main)

using Random

const SIZES   = parse.(Int, split(get(ENV, "SIZES", "128,256"), ","))
const MACHINE = get(ENV, "MACHINE", gethostname())
const DEVICE  = @static USE_GPU ? CUDA.name(CUDA.device()) : "CPU $(Threads.nthreads()) threads"

# ---------------------------------------------------------------------------------------------------------------
# unfused inner iteration, kernels verbatim from d335605^:free_convection_3d_xpu.jl
module Unfused
    using ParallelStencil
    using ParallelStencil.FiniteDifferences3D
    import ..USE_GPU
    @static if USE_GPU
        using CUDA
        @init_parallel_stencil(CUDA, Float64, 3, inbounds=true)
    else
        @init_parallel_stencil(Threads, Float64, 3, inbounds=false)
    end

    @parallel function update_V!(Vx, Vy, Vz, Dx, Dy, Dz, α)
        @inn(Vx) = @inn(Vx) + α * @all(Dx)
        @inn(Vy) = @inn(Vy) + α * @all(Dy)
        @inn(Vz) = @inn(Vz) + α * @all(Dz)
        return
    end
    @parallel function compute_ε̇!(ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, θ̇, Vx, Vy, Vz, _dx, _dy, _dz)
        @all(ε̇xx) = @d_xa(Vx) * _dx
        @all(ε̇yy) = @d_ya(Vy) * _dy
        @all(ε̇zz) = @d_za(Vz) * _dz
        @all(ε̇xy) = 0.5 * (@d_yi(Vx) * _dy + @d_xi(Vy) * _dx)
        @all(ε̇xz) = 0.5 * (@d_zi(Vx) * _dz + @d_xi(Vz) * _dx)
        @all(ε̇yz) = 0.5 * (@d_zi(Vy) * _dz + @d_yi(Vz) * _dy)
        @all(θ̇) = @all(ε̇xx) + @all(ε̇yy) + @all(ε̇zz)
        return
    end
    @parallel function compute_τ!(P, τxx, τyy, τzz, τxy, τxz, τyz, P0, θ̇, ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, η, δ)
        @all(P) = @all(P0) - δ * @all(θ̇)
        @all(τxx) = 2η * @inn_yz(ε̇xx)
        @all(τyy) = 2η * @inn_xz(ε̇yy)
        @all(τzz) = 2η * @inn_xy(ε̇zz)
        @all(τxy) = 2η * @all(ε̇xy)
        @all(τxz) = 2η * @all(ε̇xz)
        @all(τyz) = 2η * @all(ε̇yz)
        return
    end
    @parallel function compute_R!(Rx, Ry, Rz, τxx, τyy, τzz, τxy, τxz, τyz, P, T, ρgα, _dx, _dy, _dz)
        @all(Rx) = @d_xa(τxx) * _dx + @d_ya(τxy) * _dy + @d_za(τxz) * _dz - @d_xi(P) * _dx
        @all(Ry) = @d_ya(τyy) * _dy + @d_xa(τxy) * _dx + @d_za(τyz) * _dz - @d_yi(P) * _dy + ρgα * @av_yi(T)
        @all(Rz) = @d_za(τzz) * _dz + @d_xa(τxz) * _dx + @d_ya(τyz) * _dy - @d_zi(P) * _dz
        return
    end
    @parallel function precondition!(Zx, Zy, Zz, Rx, Ry, Rz, Qx, Qy, Qz)
        @all(Zx) = Qx * @all(Rx)
        @all(Zy) = Qy * @all(Ry)
        @all(Zz) = Qz * @all(Rz)
        return
    end
    @parallel function update_D!(Dx, Dy, Dz, Zx, Zy, Zz, β)
        @all(Dx) = @all(Dx) * β + @all(Zx)
        @all(Dy) = @all(Dy) * β + @all(Zy)
        @all(Dz) = @all(Dz) * β + @all(Zz)
        return
    end

    # one inner iteration of the d335605^ iteration loop, without the convergence check and the β update
    @views function iteration!(β, Vx, Vy, Vz, Dx, Dy, Dz, Rx, Ry, Rz, Zx, Zy, Zz,
                               ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, θ̇, τxx, τyy, τzz, τxy, τxz, τyz,
                               P0, P, T, Qx, Qy, Qz, ρgα, η, δ, _dx, _dy, _dz)
        α = 0.99 * (1 + β)
        @parallel update_V!(Vx, Vy, Vz, Dx, Dy, Dz, α)
        @. Vx[:, 1, :] = Vx[:, 2, :]
        @. Vx[:, end, :] = Vx[:, end-1, :]
        @. Vx[:, :, 1] = Vx[:, :, 2]
        @. Vx[:, :, end] = Vx[:, :, end-1]
        @. Vy[1, :, :] = Vy[2, :, :]
        @. Vy[end, :, :] = Vy[end-1, :, :]
        @. Vy[:, :, 1] = Vy[:, :, 2]
        @. Vy[:, :, end] = Vy[:, :, end-1]
        @. Vz[1, :, :] = Vz[2, :, :]
        @. Vz[end, :, :] = Vz[end-1, :, :]
        @. Vz[:, 1, :] = Vz[:, 2, :]
        @. Vz[:, end, :] = Vz[:, end-1, :]
        @parallel compute_ε̇!(ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, θ̇, Vx, Vy, Vz, _dx, _dy, _dz)
        @parallel compute_τ!(P, τxx, τyy, τzz, τxy, τxz, τyz, P0, θ̇, ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, η, δ)
        @parallel compute_R!(Rx, Ry, Rz, τxx, τyy, τzz, τxy, τxz, τyz, P, T, ρgα, _dx, _dy, _dz)
        @parallel precondition!(Zx, Zy, Zz, Rx, Ry, Rz, Qx, Qy, Qz)
        @parallel update_D!(Dx, Dy, Dz, Zx, Zy, Zz, β)
        return
    end
end
# ---------------------------------------------------------------------------------------------------------------

L(As...) = sum(length, As)
GB(n)    = sizeof(Float64) * n / 1e9

function run_size(n)
    nx = ny = nz = n
    lx, ly, lz = 20.0, 10.0, 10.0
    ρgα, η, δ, ΔT, β = 1.0, 1.0, 8.0, 1.0, 0.8
    _dx, _dy, _dz = nx / lx, ny / ly, nz / lz
    Qx = inv(4η*_dx^2 + 2η*_dy^2 + 2η*_dz^2 + 2δ*_dx^2 + 2(η + δ)*_dx*_dy + 2(η + δ)*_dx*_dz)
    Qy = inv(2η*_dx^2 + 4η*_dy^2 + 2η*_dz^2 + 2δ*_dy^2 + 2(η + δ)*_dx*_dy + 2(η + δ)*_dy*_dz)
    Qz = inv(2η*_dx^2 + 2η*_dy^2 + 4η*_dz^2 + 2δ*_dz^2 + 2(η + δ)*_dx*_dz + 2(η + δ)*_dy*_dz)
    # fields used by both variants (same sizes as in the solver)
    P, P0 = @zeros(nx, ny, nz), @zeros(nx, ny, nz)
    Vx, Vy, Vz = @zeros(nx+1, ny, nz), @zeros(nx, ny+1, nz), @zeros(nx, ny, nz+1)
    Dx, Dy, Dz = @zeros(nx-1, ny-2, nz-2), @zeros(nx-2, ny-1, nz-2), @zeros(nx-2, ny-2, nz-1)
    Rx, Ry, Rz = @zeros(nx-1, ny-2, nz-2), @zeros(nx-2, ny-1, nz-2), @zeros(nx-2, ny-2, nz-1)
    θ̇ = @zeros(nx, ny, nz)
    τxx, τyy, τzz = @zeros(nx, ny-2, nz-2), @zeros(nx-2, ny, nz-2), @zeros(nx-2, ny-2, nz)
    τxy, τxz, τyz = @zeros(nx-1, ny-1, nz-2), @zeros(nx-1, ny-2, nz-1), @zeros(nx-2, ny-1, nz-1)
    Random.seed!(1234)
    T = Data.Array(ΔT .* (rand(nx, ny, nz) .- 0.5))
    # extra fields of the unfused variant
    Zx, Zy, Zz = @zeros(nx-1, ny-2, nz-2), @zeros(nx-2, ny-1, nz-2), @zeros(nx-2, ny-2, nz-1)
    ε̇xx, ε̇yy, ε̇zz = @zeros(nx, ny, nz), @zeros(nx, ny, nz), @zeros(nx, ny, nz)
    ε̇xy, ε̇xz, ε̇yz = @zeros(nx-1, ny-1, nz-2), @zeros(nx-1, ny-2, nz-1), @zeros(nx-2, ny-1, nz-1)

    SV, SD, SR, SZ = L(Vx, Vy, Vz), L(Dx, Dy, Dz), L(Rx, Ry, Rz), L(Zx, Zy, Zz)
    Sτ, Sε, Sθ     = L(τxx, τyy, τzz, τxy, τxz, τyz), L(ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz), length(θ̇)
    SP, SP0, ST    = length(P), length(P0), length(T)
    A_eff = GB(2 * (SV + SD) + SP0 + ST)   # same definition as in free_convection_3d_xpu.jl
    # kernel traffic, kernel by kernel (reads + writes; @inn(V) touches as many points as D)
    A_unfused = GB((3SD)                          # update_V!:     V(inn) r/w, D r
                 + (SV + Sε + Sθ)                 # compute_ε̇!:   V r, ε̇ w, θ̇ w
                 + (SP0 + Sθ + Sε + SP + Sτ)      # compute_τ!:    P0, θ̇, ε̇ r, P, τ w
                 + (Sτ + SP + ST + SR)            # compute_R!:    τ, P, T r, R w
                 + (SR + SZ)                      # precondition!: R r, Z w
                 + (2SD + SZ))                    # update_D!:     D r/w, Z r
    A_fused   = GB((SV + SP0 + Sθ + SP + Sτ)      # compute_τ!:    V, P0 r, θ̇, P, τ w
                 + (Sτ + SP + ST + SR)            # compute_R!:    τ, P, T r, R w
                 + (2SD + SR + 2SD))              # update_D!:     D r/w, R r, V(inn) r/w

    t_unf = @belapsed Unfused.iteration!($β, $Vx, $Vy, $Vz, $Dx, $Dy, $Dz, $Rx, $Ry, $Rz, $Zx, $Zy, $Zz,
                                         $ε̇xx, $ε̇yy, $ε̇zz, $ε̇xy, $ε̇xz, $ε̇yz, $θ̇, $τxx, $τyy, $τzz, $τxy, $τxz, $τyz,
                                         $P0, $P, $T, $Qx, $Qy, $Qz, $ρgα, $η, $δ, $_dx, $_dy, $_dz)
    t_fus = @belapsed compute!($β, $Vx, $Vy, $Vz, $Dx, $Dy, $Dz, $Rx, $Ry, $Rz,
                               $τxx, $τyy, $τzz, $τxy, $τxz, $τyz, $θ̇,
                               $P0, $P, $T, $Qx, $Qy, $Qz, $ρgα, $η, $δ, $_dx, $_dy, $_dz)
    return [("unfused", "d335605^", 17, A_eff, A_unfused, t_unf), ("fused", "HEAD", 4, A_eff, A_fused, t_fus)]
end

resdir  = joinpath(@__DIR__, "..", "results")
mkpath(resdir)
outfile = joinpath(resdir, "fusion_$(MACHINE).csv")
header  = "machine,device,variant,code,launches_per_iter,nx,ny,nz,ncells,A_eff_GB,A_kern_GB,t_it_s,T_eff_GBs,T_kern_GBs"
isfile(outfile) || open(io -> println(io, header), outfile, "w")

println("warm-up (compilation) ...")
run_size(16)

for n in SIZES
    @printf("\n===== n = %d (%s, %s) =====\n", n, MACHINE, DEVICE)
    rows = run_size(n)
    open(outfile, "a") do io
        for (variant, code, nl, A_eff, A_kern, t_it) in rows
            @printf("%-8s t_it = %1.3e s, T_eff = %7.1f GB/s, T_kern = %7.1f GB/s (A_kern = %.2f A_eff)\n",
                    variant, t_it, A_eff / t_it, A_kern / t_it, A_kern / A_eff)
            @printf(io, "%s,%s,%s,%s,%d,%d,%d,%d,%d,%.6e,%.6e,%.6e,%.3f,%.3f\n", MACHINE, DEVICE, variant, code, nl,
                    n, n, n, n^3, A_eff, A_kern, t_it, A_eff / t_it, A_kern / t_it)
        end
    end
    @printf("speed-up fused / unfused: %.2fx\n", rows[1][6] / rows[2][6])
    GC.gc()
    @static if USE_GPU CUDA.reclaim() end
end
println("\nfusion data appended to ", outfile)

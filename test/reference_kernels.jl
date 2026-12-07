# Reference (unfused) kernels, copied from the pre-fusion version of free_convection_3d_xpu.jl
# (branch free-convection-3d). The fused kernels in src/kernels_3d.jl must give the same result.

@parallel function ref_compute_ε̇!(ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, θ̇, Vx, Vy, Vz, _dx, _dy, _dz)
    @all(ε̇xx) = @d_xa(Vx) * _dx
    @all(ε̇yy) = @d_ya(Vy) * _dy
    @all(ε̇zz) = @d_za(Vz) * _dz
    @all(ε̇xy) = 0.5 * (@d_yi(Vx) * _dy + @d_xi(Vy) * _dx)
    @all(ε̇xz) = 0.5 * (@d_zi(Vx) * _dz + @d_xi(Vz) * _dx)
    @all(ε̇yz) = 0.5 * (@d_zi(Vy) * _dz + @d_yi(Vz) * _dy)
    @all(θ̇) = @all(ε̇xx) + @all(ε̇yy) + @all(ε̇zz)
    return
end
@parallel function ref_compute_τ!(P, τxx, τyy, τzz, τxy, τxz, τyz, P0, θ̇, ε̇xx, ε̇yy, ε̇zz, ε̇xy, ε̇xz, ε̇yz, η, δ)
    @all(P) = @all(P0) - δ * @all(θ̇)
    @all(τxx) = 2η * @inn_yz(ε̇xx)
    @all(τyy) = 2η * @inn_xz(ε̇yy)
    @all(τzz) = 2η * @inn_xy(ε̇zz)
    @all(τxy) = 2η * @all(ε̇xy)
    @all(τxz) = 2η * @all(ε̇xz)
    @all(τyz) = 2η * @all(ε̇yz)
    return
end
@parallel function ref_update_V!(Vx, Vy, Vz, Dx, Dy, Dz, α)
    @inn(Vx) = @inn(Vx) + α * @all(Dx)
    @inn(Vy) = @inn(Vy) + α * @all(Dy)
    @inn(Vz) = @inn(Vz) + α * @all(Dz)
    return
end
@parallel function ref_update_D!(Dx, Dy, Dz, Zx, Zy, Zz, β)
    @all(Dx) = @all(Dx) * β + @all(Zx)
    @all(Dy) = @all(Dy) * β + @all(Zy)
    @all(Dz) = @all(Dz) * β + @all(Zz)
    return
end
# sequential face-by-face velocity BC (the version before boundary_V! became one parallel kernel)
@views function ref_boundary_V!(Vx, Vy, Vz)
    @. Vx[:, 1, :]   = Vx[:, 2, :]
    @. Vx[:, end, :] = Vx[:, end-1, :]
    @. Vx[:, :, 1]   = Vx[:, :, 2]
    @. Vx[:, :, end] = Vx[:, :, end-1]
    @. Vy[1, :, :]   = Vy[2, :, :]
    @. Vy[end, :, :] = Vy[end-1, :, :]
    @. Vy[:, :, 1]   = Vy[:, :, 2]
    @. Vy[:, :, end] = Vy[:, :, end-1]
    @. Vz[1, :, :]   = Vz[2, :, :]
    @. Vz[end, :, :] = Vz[end-1, :, :]
    @. Vz[:, 1, :]   = Vz[:, 2, :]
    @. Vz[:, end, :] = Vz[:, end-1, :]
    return
end

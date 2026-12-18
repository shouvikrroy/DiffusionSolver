#=
Geometric multigrid, used as a preconditioner for CG (MGCG).

Why: CG needs ~√κ iterations and κ(J) ∝ 1/h², so iterations double every time the mesh is
refined. Multigrid makes the preconditioned condition number independent of h:

  - a smoother (damped Jacobi) quickly removes the high-frequency part of the error, the
    part that varies from cell to cell;
  - what is left is smooth, so it can be represented and solved on a grid with half the
    cells per direction (coarse-grid correction), recursively down to a tiny grid.

One V-cycle (pre-smooth → restrict residual → recurse → prolong correction → post-smooth)
is applied as z = B r inside PCG. WaterLily uses the same ingredients (smoother +
coarse-grid correction on halved Cartesian grids) for its pressure Poisson solve.

Design choices, all made so that B is SYMMETRIC POSITIVE DEFINITE (required by CG):
  - damped Jacobi smoother, same number of sweeps before and after the coarse correction
  - restriction R = Pᵀ / 2^D, the scaled transpose of the prolongation P
  - coarse operators rediscretised (same terms, BCs, α, β on the coarse grid): SPD
  - coarsest level: a fixed number of Jacobi sweeps (a symmetric polynomial in J)

Transfers for cell-centred grids (per direction, then tensor product):
  fine cell centres sit at ±h_c/4 from their parent's centre, so bilinear/trilinear
  interpolation uses weight 3/4 for the parent and 1/4 for the neighbour on the child's
  side. At a domain boundary that neighbour is a ghost whose value is ∓ the parent's
  (homogeneous Dirichlet: −, Neumann: +), which folds into the parent's weight:
  3/4 ∓ 1/4. Restriction is the transpose: each coarse cell gathers the 4 fine cells per
  direction that its interpolation touches (weights 1/4, 3/4, 3/4, 1/4), divided by 2^D.

Currently for finite volume (SerialDecomposition). Q1 needs nodal transfers (future work).
=#

"""
    Multigrid(; smoothing=2, ω=0, coarse_sweeps=30, min_cells=4, max_levels=30)

Geometric multigrid V-cycle used as a CG preconditioner:
`CG(preconditioner=Multigrid())`.

- `smoothing`: damped-Jacobi sweeps before and after each coarse-grid correction
- `ω`: Jacobi damping; `0` = automatic, 2D/(2D+1) (4/5 in 2D, 6/7 in 3D)
- `coarse_sweeps`: Jacobi sweeps on the coarsest grid
- coarsening stops when a direction would drop below `min_cells` or has an odd count
"""
Base.@kwdef struct Multigrid
    smoothing::Int = 2
    ω::Float64 = 0.0
    coarse_sweeps::Int = 30
    min_cells::Int = 4
    max_levels::Int = 30
end

# ----------------------------------------------------------------------------
# Coarsening of decompositions and terms
# ----------------------------------------------------------------------------

"Can the decomposition be halved in every direction while keeping ≥ min_cells cells?"
can_coarsen(d::AbstractDecomposition, min_cells) =
    all(n -> iseven(n) && n ÷ 2 >= min_cells, local_size(d))

"The decomposition of the next coarser grid (half the cells per direction)."
function coarsen(d::SerialDecomposition)
    g = global_grid(d)
    gc = CartesianGrid(g.N .÷ 2, g.lo, g.hi; T=eltype(g))
    return SerialDecomposition(gc; ghost_width=ghost_width(d), backend=compute_backend(d))
end
coarsen(d::AbstractDecomposition) =
    throw(ArgumentError("multigrid is not implemented for $(nameof(typeof(d))) yet"))

"""
    coarsen_term(term, fine, coarse)

The term rediscretised on the coarse grid, or `nothing` for explicit terms (they do not
enter the operator). Implicit terms without a method make multigrid unavailable.
"""
coarsen_term(t::AbstractTerm, fine, coarse) =
    is_implicit(t) ? throw(ArgumentError("multigrid: no coarsening rule for $(typeof(t))")) : nothing
coarsen_term(t::LinearReaction, fine, coarse) = t
coarsen_term(t::Diffusion{<:Number}, fine, coarse) = t
# Constant-velocity advection rediscretises to the same term; SUPG's τ recomputes from each
# level's h inside the kernel. Explicit advection does not enter the operator (→ nothing).
coarsen_term(t::Advection, fine, coarse) = is_implicit(t) ? t : nothing

"Variable κ: each coarse cell gets the average of its 2^D children; ghosts copy the nearest interior cell."
function coarsen_term(t::Diffusion{<:AbstractArray}, fine::AbstractDecomposition{D},
                      coarse::AbstractDecomposition{D}) where {D}
    Kf = Array(t.κ)
    T = eltype(Kf)
    ng = ghost_width(fine)
    Kc = zeros(T, array_size(coarse))
    Rc = interior_indices(coarse)
    for C in Rc
        c = ntuple(d -> C[d] - ng, Val(D))
        s = zero(T)
        for o in CartesianIndices(ntuple(_ -> 0:1, Val(D)))
            s += Kf[CartesianIndex(ntuple(d -> 2c[d] - 1 + o[d] + ng, Val(D)))]
        end
        Kc[C] = s / (1 << D)
    end
    for C in CartesianIndices(Kc)       # ghost layer: copy the nearest interior value
        C in Rc && continue
        Kc[C] = Kc[CartesianIndex(ntuple(d -> clamp(C[d], first(Rc)[d], last(Rc)[d]), Val(D)))]
    end
    return Diffusion(to_device(coarse, Kc))
end

# ----------------------------------------------------------------------------
# Transfer operators
# ----------------------------------------------------------------------------

"Ghost relation of homogeneous BCs: u_ghost = s · u_interior (Dirichlet −1, Neumann +1)."
ghost_sign(::Dirichlet) = -1
ghost_sign(::Neumann) = 1

"""
1D prolongation weight P[f, c]: contribution of coarse cell c to fine cell f (both 1-based
over owned cells), with the boundary ghost folded in via the signs sL, sH.
"""
@inline function p1weight(f::Int, c::Int, Nc::Int, sL::T, sH::T) where {T}
    p = (f + 1) >> 1                       # parent
    q = isodd(f) ? p - 1 : p + 1           # neighbour on the child's side
    wp = T(3) / 4
    wq = T(1) / 4
    if q < 1
        wp += sL / 4; wq = zero(T)
    elseif q > Nc
        wp += sH / 4; wq = zero(T)
    end
    return (c == p ? wp : zero(T)) + (c == q ? wq : zero(T))
end

"e_fine += P e_coarse"
@kernel function prolong_add_kernel!(ef::AbstractArray{T,D}, @Const(ec), Nc, signs, ng, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    f = ntuple(d -> I[d] - ng, Val(D))
    acc = zero(T)
    for j in 0:(1<<D)-1                    # parent or neighbour in each direction
        w = one(T)
        C = ntuple(Val(D)) do d
            p = (f[d] + 1) >> 1
            q = isodd(f[d]) ? p - 1 : p + 1
            (j >> (d - 1)) & 1 == 0 ? p : q
        end
        valid = true
        for d in 1:D
            valid &= 1 <= C[d] <= Nc[d]
        end
        if valid
            for d in 1:D
                w *= p1weight(f[d], C[d], Nc[d], signs[d][1], signs[d][2])
            end
            @inbounds acc += w * ec[CartesianIndex(ntuple(d -> C[d] + ng, Val(D)))]
        end
    end
    @inbounds ef[I] += acc
end

"r_coarse = (1/2^D) Pᵀ r_fine"
@kernel function restrict_kernel!(rc::AbstractArray{T,D}, @Const(rf), Nc, Nf, signs, ng, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    c = ntuple(d -> I[d] - ng, Val(D))
    acc = zero(T)
    for j in 0:(4^D)-1                     # fine cells 2c−2 … 2c+1 in each direction
        f = ntuple(d -> 2c[d] - 2 + (j ÷ 4^(d - 1)) % 4, Val(D))
        valid = true
        for d in 1:D
            valid &= 1 <= f[d] <= Nf[d]
        end
        if valid
            w = one(T)
            for d in 1:D
                w *= p1weight(f[d], c[d], Nc[d], signs[d][1], signs[d][2])
            end
            @inbounds acc += w * rf[CartesianIndex(ntuple(d -> f[d] + ng, Val(D)))]
        end
    end
    @inbounds rc[I] = acc / (1 << D)
end

transfer_signs(bcs::BoundaryConditions{D}, ::Type{T}) where {D,T} =
    ntuple(d -> (T(ghost_sign(bcs[d, 1])), T(ghost_sign(bcs[d, 2]))), Val(D))

# ----------------------------------------------------------------------------
# Smoother
# ----------------------------------------------------------------------------

"e = ω D⁻¹ r   (first sweep from a zero initial guess)"
@kernel function jacobi_first_kernel!(e, @Const(r), @Const(Dinv), ω, offset)
    I = @index(Global, Cartesian) + offset
    @inbounds e[I] = ω * Dinv[I] * r[I]
end

"e += ω D⁻¹ (r − t),  t = J e"
@kernel function jacobi_kernel!(e, @Const(r), @Const(t), @Const(Dinv), ω, offset)
    I = @index(Global, Cartesian) + offset
    @inbounds e[I] += ω * Dinv[I] * (r[I] - t[I])
end

"t = r − t   (t held J e)"
@kernel function residual_kernel!(t, @Const(r), offset)
    I = @index(Global, Cartesian) + offset
    @inbounds t[I] = r[I] - t[I]
end

# ----------------------------------------------------------------------------
# Hierarchy and V-cycle
# ----------------------------------------------------------------------------

struct MGLevel{A,F}
    A::A        # operator on this level
    e::F        # correction (level 1: unused, the output z is passed in)
    r::F        # right-hand side (level 1: unused, the CG residual is passed in)
    t::F        # scratch
    Dinv::F     # inverse diagonal for Jacobi
end

struct MGHierarchy{L,S,T}
    levels::L
    signs::S
    ω::T
    smoothing::Int
    coarse_sweeps::Int
    key::Tuple{Any,Any,UInt}     # (α, β, objectid(terms)) the hierarchy was built for
end

"Discretisations with multigrid transfers implemented (finite volume so far)."
supports_multigrid(::AbstractDecomposition) = false
supports_multigrid(::SerialDecomposition) = true

function build_hierarchy(A::ImplicitOperator, x::Field, mg::Multigrid)
    supports_multigrid(x.decomp) ||
        throw(ArgumentError("multigrid is not implemented for $(nameof(typeof(x.decomp))) yet; use Jacobi-CG"))
    D = ndims(x.decomp)
    T = eltype(x)
    decomps = Any[x.decomp]
    while length(decomps) < mg.max_levels && can_coarsen(decomps[end], mg.min_cells)
        push!(decomps, coarsen(decomps[end]))
    end
    levels = Any[]
    terms = A.terms
    for (ℓ, dℓ) in enumerate(decomps)
        if ℓ > 1
            terms = Tuple(filter(!isnothing, map(t -> coarsen_term(t, decomps[ℓ-1], dℓ), terms)))
        end
        ctx = TermContext(dℓ, A.ctx.bcs, A.ctx.fields)
        Aℓ = ℓ == 1 ? A : ImplicitOperator(terms, ctx, A.α, A.β, Field(:mg_tmp, dℓ))
        f(s) = Field(s, dℓ)
        Dinv = f(:mg_dinv)
        diagonal!(Dinv, Aℓ)
        interior(Dinv) .= inv.(interior(Dinv))
        push!(levels, MGLevel(Aℓ, f(:mg_e), f(:mg_r), f(:mg_t), Dinv))
    end
    ω = mg.ω > 0 ? T(mg.ω) : T(2D / (2D + 1))
    return MGHierarchy(Tuple(levels), transfer_signs(A.ctx.bcs, T), ω, mg.smoothing, mg.coarse_sweeps,
                       (A.α, A.β, objectid(A.terms)))
end

matches(h::MGHierarchy, A::ImplicitOperator) = h.key == (A.α, A.β, objectid(A.terms))

"ν damped-Jacobi sweeps on J e = r; `from_zero` skips the first operator application."
function smooth!(L::MGLevel, e::Field, r::Field, ν::Int, ω, from_zero::Bool)
    d = e.decomp
    for k in 1:ν
        if k == 1 && from_zero
            launch_interior!(jacobi_first_kernel!, d, e.data, r.data, L.Dinv.data, ω)
        else
            apply!(L.t, L.A, e)
            launch_interior!(jacobi_kernel!, d, e.data, r.data, L.t.data, L.Dinv.data, ω)
        end
    end
    return e
end

# ----------------------------------------------------------------------------
# Grid transfers. Each discretisation supplies a restriction/prolongation pair so
# vcycle! stays discretisation-agnostic: finite volume uses the cell-centred kernels
# above; Q1 adds nodal ones (see q1.jl). restriction is R, prolongation is P.
# ----------------------------------------------------------------------------

"rc = R rf  — finite-volume cell-centred restriction (Pᵀ / 2ᴰ, ghost signs folded in)."
function mg_restrict!(rc::Field{D,T,A,<:SerialDecomposition}, rf::Field, h::MGHierarchy) where {D,T,A}
    dc = rc.decomp
    launch_interior!(restrict_kernel!, dc, rc.data, rf.data, local_size(dc), local_size(rf.decomp),
                     h.signs, ghost_width(dc))
end

"zf += P ec  — finite-volume cell-centred prolongation."
function mg_prolong_add!(zf::Field{D,T,A,<:SerialDecomposition}, ec::Field, h::MGHierarchy) where {D,T,A}
    launch_interior!(prolong_add_kernel!, zf.decomp, zf.data, ec.data, local_size(ec.decomp),
                     h.signs, ghost_width(zf.decomp))
end

"""
    vcycle!(z, r, h)

z = B r: one V-cycle with zero initial guess on the hierarchy `h` (level 1 = fine grid).
"""
function vcycle!(z::Field, r::Field, h::MGHierarchy, ℓ::Int=1)
    L = h.levels[ℓ]
    if ℓ == length(h.levels)
        return smooth!(L, z, r, max(h.coarse_sweeps, 1), h.ω, true)
    end
    smooth!(L, z, r, h.smoothing, h.ω, true)
    apply!(L.t, L.A, z)
    launch_interior!(residual_kernel!, z.decomp, L.t.data, r.data)          # t = r − J z
    C = h.levels[ℓ+1]
    mg_restrict!(C.r, L.t, h)                                                # C.r = R (r − J z)
    vcycle!(C.e, C.r, h, ℓ + 1)
    mg_prolong_add!(z, C.e, h)                                               # z += P C.e
    smooth!(L, z, r, h.smoothing, h.ω, false)
    return z
end

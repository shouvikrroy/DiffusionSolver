#=
Physics is written as a sum of terms:

    du/dt = F(u, t) = sum_k term_k(u, t)

Each term implements (defaults below are for purely explicit terms):

    rhs!(out, term, u, ctx, t)       out .+= term(u, t) on owned cells.
                                     u's ghosts are already filled (BCs at time t).
    jvp!(out, term, v, ctx)          out .+= (d term / du) * v   (linearised action).
                                     v's ghosts are filled with HOMOGENEOUS BCs.
    add_diagonal!(diag, term, ctx)   diag .+= diagonal of (d term / du)  (for Jacobi).
    is_implicit(term)                does the term enter the implicit operator?
    is_symmetric(term)               is its linearisation symmetric? (CG needs this)
    required_ghost_width(term)       stencil radius.
    stable_dt(term, decomp)          explicit stability limit (Inf if none).

Adding physics = adding a struct + these methods. Nothing else changes.

---------------------------------------------------------------------------------
Future: Advection (where it plugs in)
---------------------------------------------------------------------------------
    struct Advection{V,S} <: AbstractTerm
        velocity::V   # constant tuple, function (x,t)->tuple, or a named field
                      # coming from another solver (e.g. a flow solver), read via ctx.fields
        scheme::S     # Upwind1(), or a TVD/limited scheme (QUICK, van Leer, ...)
    end
  - rhs!: face fluxes  -(1/h) [ (a u)_{i+1/2} - (a u)_{i-1/2} ], face value from the scheme
  - jvp!: same flux with the scheme's linearisation (exact for upwind)
  - is_symmetric = false  -> CG is no longer valid; FieldProblem refuses the combination,
    so a non-symmetric Krylov solver (BiCGStab/GMRES) has to be added in linear_solvers.jl
  - required_ghost_width = 2 for higher-order schemes; build the decomposition with
    `ghost_width=2` (fill_face! currently fills the first ghost layer only, so the BC
    layer also needs extending for that case)
  - stable_dt: CFL limit h / |a| when treated explicitly
  (In the FE version this is where SUPG stabilisation would be attached.)
=#

abstract type AbstractTerm end

"""
    TermContext(decomp, bcs, fields)

What a term may look at while being evaluated: the decomposition, the BCs of the field
being solved for, and *all* fields of the multiphysics problem (latest iterates), by name.
"""
struct TermContext{Dc<:AbstractDecomposition,B<:BoundaryConditions}
    decomp::Dc
    bcs::B
    fields::Dict{Symbol,Any}
end

rhs!(out::Field, term::AbstractTerm, u::Field, ctx::TermContext, t) =
    error("rhs! not implemented for $(typeof(term))")
jvp!(out::Field, ::AbstractTerm, v::Field, ::TermContext) = out
add_diagonal!(diag::Field, ::AbstractTerm, ::TermContext) = diag
is_implicit(::AbstractTerm) = false
is_symmetric(::AbstractTerm) = true
required_ghost_width(::AbstractTerm) = 1
stable_dt(::AbstractTerm, ::AbstractDecomposition) = Inf

# ----------------------------------------------------------------------------
# Diffusion:  div(κ grad u)
# ----------------------------------------------------------------------------

"""
    Diffusion(κ::Real)
    Diffusion(κ::Function, decomp)   # κ(x::NTuple{D}) -> value

Finite-volume diffusion `∇·(κ∇u)` on the 2D+1 point stencil (5-point in 2D,
7-point in 3D). Variable κ is stored at cell centres (ghosts included, evaluated
directly from the function, so no communication is needed) and averaged to faces
with the harmonic mean, which is the flux-continuous choice for jumps in κ.
"""
struct Diffusion{K} <: AbstractTerm
    κ::K
end

function Diffusion(κfun::Function, decomp::AbstractDecomposition)
    T = eltype(decomp)
    K = zeros(T, array_size(decomp))
    for I in CartesianIndices(K)
        K[I] = κfun(cell_center(decomp, I))
    end
    return Diffusion(K)
end

is_implicit(::Diffusion) = true

@inline face_kappa(κ::Number, I, J) = κ
@inline function face_kappa(κ::AbstractArray, I, J)
    a = κ[I]
    b = κ[J]
    return 2a * b / (a + b)
end

"out[I] += sum_d (1/h_d^2) [κ_{+}(u[I+e]-u[I]) - κ_{-}(u[I]-u[I-e])]"
function diffusion_kernel!(out::AbstractArray{T,D}, κ, u::AbstractArray{T,D},
                           decomp::AbstractDecomposition{D}) where {T,D}
    h = global_grid(decomp).h
    ih2 = ntuple(d -> inv(h[d]^2), Val(D))
    @inbounds for I in interior_indices(decomp)
        acc = zero(T)
        uI = u[I]
        for d in 1:D
            e = unit(Val(D), d)
            Ip = I + e
            Im = I - e
            acc += (face_kappa(κ, I, Ip) * (u[Ip] - uI) - face_kappa(κ, Im, I) * (uI - u[Im])) * ih2[d]
        end
        out[I] += acc
    end
    return out
end

rhs!(out::Field, term::Diffusion, u::Field, ctx::TermContext, t) =
    (diffusion_kernel!(out.data, term.κ, u.data, ctx.decomp); out)

jvp!(out::Field, term::Diffusion, v::Field, ctx::TermContext) =
    (diffusion_kernel!(out.data, term.κ, v.data, ctx.decomp); out)

function add_diagonal!(diag::Field{D}, term::Diffusion, ctx::TermContext) where {D}
    decomp = ctx.decomp
    T = eltype(diag)
    # weight of each block face: process boundaries behave like interior faces (1),
    # physical boundaries depend on the BC type (Dirichlet 2, Neumann 0)
    w = ntuple(dim -> ntuple(side -> is_physical_boundary(decomp, dim, side) ?
                                     T(diag_weight(ctx.bcs[dim, side])) : one(T), 2), Val(D))
    diffusion_diag_kernel!(diag.data, term.κ, decomp, w)
    return diag
end

function diffusion_diag_kernel!(dg::AbstractArray{T,D}, κ, decomp::AbstractDecomposition{D},
                                w) where {T,D}
    h = global_grid(decomp).h
    ng = ghost_width(decomp)
    n = local_size(decomp)
    @inbounds for I in interior_indices(decomp)
        acc = zero(T)
        for d in 1:D
            e = unit(Val(D), d)
            ih2 = inv(h[d]^2)
            wm = I[d] == ng + 1 ? w[d][1] : one(T)
            wp = I[d] == ng + n[d] ? w[d][2] : one(T)
            acc -= (wm * face_kappa(κ, I - e, I) + wp * face_kappa(κ, I, I + e)) * ih2
        end
        dg[I] += acc
    end
    return dg
end

function stable_dt(term::Diffusion, decomp::AbstractDecomposition{D}) where {D}
    κmax = term.κ isa Number ? term.κ : global_max(decomp, maximum(term.κ))
    h = global_grid(decomp).h
    return 1 / (2κmax * sum(d -> inv(h[d]^2), 1:D))
end

# ----------------------------------------------------------------------------
# Source:  f(x, t)   (explicit, does not depend on u)
# ----------------------------------------------------------------------------

"""
    Source(f)

Volumetric source. `f` is a number or `f(x, t)`.
"""
struct Source{F} <: AbstractTerm
    f::F
end

@inline evalsource(f::Number, x, t) = f
@inline evalsource(f::Function, x, t) = f(x, t)

function rhs!(out::Field, term::Source, u::Field, ctx::TermContext, t)
    T = eltype(out)
    @inbounds for I in interior_indices(ctx.decomp)
        out.data[I] += T(evalsource(term.f, cell_center(ctx.decomp, I), t))
    end
    return out
end

# ----------------------------------------------------------------------------
# LinearReaction:  -k u   (implicit; decay for k > 0)
# ----------------------------------------------------------------------------

"""
    LinearReaction(k)

Linear reaction/decay term `-k u`, treated implicitly. Example of an implicit term
that is not a stencil.
"""
struct LinearReaction{T<:Real} <: AbstractTerm
    k::T
end

is_implicit(::LinearReaction) = true

function rhs!(out::Field, term::LinearReaction, u::Field, ctx::TermContext, t)
    @inbounds for I in interior_indices(ctx.decomp)
        out.data[I] -= term.k * u.data[I]
    end
    return out
end

jvp!(out::Field, term::LinearReaction, v::Field, ctx::TermContext) =
    rhs!(out, term, v, ctx, nothing)

function add_diagonal!(diag::Field, term::LinearReaction, ctx::TermContext)
    @inbounds for I in interior_indices(ctx.decomp)
        diag.data[I] -= term.k
    end
    return diag
end

# ----------------------------------------------------------------------------
# FieldCoupling:  f(x, t, u_a, u_b, ...)  from OTHER fields (explicit / lagged)
# ----------------------------------------------------------------------------

"""
    FieldCoupling(f, sources::Symbol...)

Partitioned coupling to other fields: adds `f(x, t, u_a, u_b, ...)` where `u_a, ...`
are the cell values of the named fields at their latest iterate. It is treated
explicitly in the field being solved for; sub-iterations in `MultiPhysicsProblem`
tighten the coupling. Example: heating proportional to concentration,
`FieldCoupling((x, t, c) -> q * c, :c)` on the temperature field.
"""
struct FieldCoupling{F,N} <: AbstractTerm
    f::F
    sources::NTuple{N,Symbol}
end

FieldCoupling(f, sources::Symbol...) = FieldCoupling(f, sources)

function rhs!(out::Field, term::FieldCoupling, u::Field, ctx::TermContext, t)
    arrays = map(s -> ctx.fields[s].data, term.sources)
    coupling_kernel!(out.data, term.f, arrays, ctx.decomp, t)
    return out
end

function coupling_kernel!(out::AbstractArray{T}, f, arrays, decomp, t) where {T}
    @inbounds for I in interior_indices(decomp)
        out[I] += T(f(cell_center(decomp, I), t, map(a -> a[I], arrays)...))
    end
    return out
end

#=
Matrix-free operators built from a tuple of terms.

  evaluate_rhs!       F(u, t)          full right-hand side (BC data at time t)
  ImplicitOperator    J v = α M v - β L(v),  L = linearisation of the implicit terms,
                      M = mass matrix (identity for finite volume, see the hooks below)

The implicit operator covers both use cases:
  θ-method step : α = 1, β = θΔt     ->  J = I - θΔt L
  steady solve  : α = 0, β = 1       ->  J = -L
For diffusion (+ reaction k ≥ 0) with Dirichlet/Neumann BCs, J is symmetric positive
definite (positive semidefinite for pure Neumann steady problems, which are not supported).

Fusion: the first implicit term writes  out = α v − β L₁ v  in a single pass (it reads
v once and writes out once); further implicit terms accumulate into out. For the
common single-term case (diffusion only) applying J costs exactly one read of v and
one write of out, plus the thin ghost-layer fill.
=#

# ---------------------------------------------------------------------------
# Hooks a discretisation can override (defaults: finite volume, identity mass)
# ---------------------------------------------------------------------------
# Finite elements give M du/dt = F(u) with a mass matrix M; finite volume has M = I.

"Is the mass matrix the identity? (allows the explicit forward-Euler shortcut)"
identity_mass(::AbstractDecomposition) = true

"out = α M v on owned entries"
function apply_mass!(out::Field, v::Field, α, ctx::TermContext)
    interior(out) .= α .* interior(v)
    return out
end

"""
    atol_scale(decomp)

Factor `s` such that `|r|₂ ≤ atol·s` means `‖r‖_L2 ≤ atol`, where `‖r‖_L2` is the discrete L2
norm of the residual expressed as a density (a pointwise value per unit volume). This makes
the solvers' `atol` independent of the mesh size and the same for every discretisation.
FV: residual entries are pointwise values, `‖r‖_L2 = √V |r|₂`, so `s = 1/√V` (V = cell volume).
"""
atol_scale(d::AbstractDecomposition) = inv(sqrt(cell_volume(global_grid(d))))

"Zero residual entries that are fixed by constraints (Dirichlet nodes in FE). FV: none."
constrain_residual!(res::Field, ctx::TermContext) = res

"Turn diag(L) (stored in dg) into diag(J) = α diag(M) − β diag(L)."
function finish_diagonal!(dg::Field, α, β, ctx::TermContext)
    interior(dg) .= α .- β .* interior(dg)
    return dg
end

"""
    evaluate_rhs!(out, u, terms, ctx, t; include=nothing)

`out .= Σ_k rhs!(term_k)` on owned cells. With `include` (a predicate on a term) only the
terms for which it is true are summed — used by the θ-method to split forward-Euler-lagged
explicit terms from the θ-weighted ones.
"""
function evaluate_rhs!(out::Field, u::Field, terms::Tuple, ctx::TermContext, t; include=nothing)
    fill_ghosts!(u, ctx.bcs, t)
    fill!(out.data, 0)
    for term in terms
        (include === nothing || include(term)) && rhs!(out, term, u, ctx, t)
    end
    return out
end

"""
    ImplicitOperator(terms, ctx, α, β, tmp)

Matrix-free `J v = α v - β L(v)`. `tmp` is a scratch field.
"""
struct ImplicitOperator{Tm<:Tuple,C<:TermContext,T<:Real,F<:Field}
    terms::Tm
    ctx::C
    α::T
    β::T
    tmp::F
end

function apply!(out::Field, A::ImplicitOperator, v::Field)
    fill_ghosts!(v, A.ctx.bcs, nothing; homogeneous=true)
    first = true
    for term in A.terms
        is_implicit(term) || continue
        jvp!(out, term, v, A.ctx, -A.β, first ? A.α : zero(A.α), !first)
        first = false
    end
    first && apply_mass!(out, v, A.α, A.ctx)          # no implicit terms: J = α M
    return out
end

"Diagonal of J on owned cells; ghost entries are set to zero."
function diagonal!(dg::Field, A::ImplicitOperator)
    fill!(dg.data, 0)
    for term in A.terms
        is_implicit(term) && add_diagonal!(dg, term, A.ctx)
    end
    return finish_diagonal!(dg, A.α, A.β, A.ctx)
end

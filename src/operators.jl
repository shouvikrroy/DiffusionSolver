#=
Matrix-free operators built from a tuple of terms.

  evaluate_rhs!       F(u, t)          full right-hand side (BC data at time t)
  ImplicitOperator    J v = α v - β L(v),  L = linearisation of the implicit terms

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

function evaluate_rhs!(out::Field, u::Field, terms::Tuple, ctx::TermContext, t)
    fill_ghosts!(u, ctx.bcs, t)
    fill!(out.data, 0)
    for term in terms
        rhs!(out, term, u, ctx, t)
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
    first && (interior(out) .= A.α .* interior(v))   # no implicit terms: J = α I
    return out
end

"Diagonal of J on owned cells; ghost entries are set to zero."
function diagonal!(dg::Field, A::ImplicitOperator)
    fill!(dg.data, 0)
    for term in A.terms
        is_implicit(term) && add_diagonal!(dg, term, A.ctx)
    end
    α, β = A.α, A.β
    interior(dg) .= α .- β .* interior(dg)
    return dg
end

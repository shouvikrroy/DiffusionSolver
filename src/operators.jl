#=
Matrix-free operators built from a tuple of terms.

  evaluate_rhs!       F(u, t)          full right-hand side (BC data at time t)
  apply_linearized!   L(v) = F'(v)     linearised action (homogeneous BCs)
  ImplicitOperator    J v = α v - β L(v)

The implicit operator covers both use cases:
  θ-method step : α = 1, β = θΔt     ->  J = I - θΔt L
  steady solve  : α = 0, β = 1       ->  J = -L
For diffusion (+ reaction k ≥ 0) with Dirichlet/Neumann BCs, J is symmetric positive
definite (positive semidefinite for pure Neumann steady problems, which are not supported).
=#

function evaluate_rhs!(out::Field, u::Field, terms::Tuple, ctx::TermContext, t)
    fill_ghosts!(u, ctx.bcs, t)
    fill!(out.data, 0)
    for term in terms
        rhs!(out, term, u, ctx, t)
    end
    return out
end

function apply_linearized!(out::Field, v::Field, terms::Tuple, ctx::TermContext)
    fill_ghosts!(v, ctx.bcs, nothing; homogeneous=true)
    fill!(out.data, 0)
    for term in terms
        is_implicit(term) && jvp!(out, term, v, ctx)
    end
    return out
end

function linearized_diagonal!(diag::Field, terms::Tuple, ctx::TermContext)
    fill!(diag.data, 0)
    for term in terms
        is_implicit(term) && add_diagonal!(diag, term, ctx)
    end
    return diag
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
    apply_linearized!(A.tmp, v, A.terms, A.ctx)
    α, β = A.α, A.β
    @. out.data = α * v.data - β * A.tmp.data
    return out
end

"Diagonal of J on owned cells; ghost entries are set to zero."
function diagonal!(dg::Field, A::ImplicitOperator)
    linearized_diagonal!(A.tmp, A.terms, A.ctx)
    fill!(dg.data, 0)
    @inbounds for I in interior_indices(dg.decomp)
        dg.data[I] = A.α - A.β * A.tmp.data[I]
    end
    return dg
end

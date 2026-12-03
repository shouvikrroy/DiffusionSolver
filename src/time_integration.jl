#=
θ-method for du/dt = F(u, t):

    (u^{n+1} - u^n)/Δt = θ F(u^{n+1}, t^{n+1}) + (1-θ) F(u^n, t^n)

θ = 0 forward Euler (explicit), θ = 1/2 Crank–Nicolson, θ = 1 backward Euler.

Written in residual form so that nonlinear terms (κ(u), reactions, ...) drop in later
without changing the integrator:

    R(w) = w - θΔt F(w, t^{n+1}) - b0,     b0 = u^n + (1-θ)Δt F(u^n, t^n)
    J    = I - θΔt F'                      (ImplicitOperator with α = 1, β = θΔt)
    Newton: J δ = -R(w),  w ← w + δ

For linear problems one Newton step is exact up to the linear-solver tolerance,
which is why `nonlinear_maxiter` defaults to 1.
=#

"""
    ThetaMethod(θ)

`θ ∈ [0, 1]`. See `BackwardEuler()`, `CrankNicolson()`, `ForwardEuler()`.
For θ < 1/2 the scheme is only conditionally stable; `step!` warns if Δt is too large.
"""
struct ThetaMethod{T<:Real}
    θ::T
    function ThetaMethod(θ::T) where {T<:Real}
        0 <= θ <= 1 || throw(ArgumentError("θ must lie in [0, 1], got $θ"))
        return new{T}(θ)
    end
end

BackwardEuler() = ThetaMethod(1.0)
CrankNicolson() = ThetaMethod(0.5)
ForwardEuler() = ThetaMethod(0.0)

"Explicit stability limit of the θ-method for the given terms (Inf if unconditionally stable)."
function theta_stability_limit(method::ThetaMethod, terms::Tuple, decomp)
    method.θ >= 0.5 && return Inf
    dt = minimum((stable_dt(term, decomp) for term in terms); init=Inf)
    return dt / (1 - 2method.θ)
end

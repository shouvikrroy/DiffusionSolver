#=
Problems and the partitioned multiphysics driver.

FieldProblem         one unknown field + its BCs + its terms + its linear solver
MultiPhysicsProblem  several FieldProblems advanced together with a partitioned
                     (block Gauss–Seidel) scheme:

    for each time step
        explicit parts F(u_i^n) of all fields, using all fields at t^n
        for k = 1 : coupling_iterations
            for each field i, in order
                implicit θ-step for u_i, other fields at their latest iterate
        stop early if the largest relative change between sweeps < coupling_rtol

With coupling_iterations = 1 this is the standard lagged (loosely coupled) scheme.
More iterations converge towards the monolithic (strongly coupled) solution.
=#

mutable struct FieldProblem{F<:Field,B<:BoundaryConditions,Tm<:Tuple,LS<:AbstractLinearSolver,W}
    u::F
    bcs::B
    terms::Tm
    linsolver::LS
    nonlinear_maxiter::Int
    nonlinear_rtol::Float64
    # work arrays
    un::F
    f_old::F
    f_exp::F
    f_new::F
    b0::F
    res::F
    δ::F
    tmp::F
    prev::F
    ws::W
    last_stats::SolveStats
end

"""
    FieldProblem(u, bcs, terms; linsolver=CG(), nonlinear_maxiter=1, nonlinear_rtol=1e-8)

`terms` is a tuple of `AbstractTerm`s whose sum is du/dt.
"""
function FieldProblem(u::Field{D}, bcs::BoundaryConditions{D}, terms::Tuple;
                      linsolver::AbstractLinearSolver=CG(), nonlinear_maxiter::Integer=1,
                      nonlinear_rtol::Real=1e-8) where {D}
    all(t -> t isa AbstractTerm, terms) || throw(ArgumentError("all terms must be AbstractTerms"))
    ngreq = maximum(required_ghost_width, terms; init=1)
    ghost_width(u.decomp) >= ngreq ||
        throw(ArgumentError("terms need ghost width $ngreq, decomposition has $(ghost_width(u.decomp))"))
    if linsolver isa CG && any(t -> is_implicit(t) && !is_symmetric(t), terms)
        throw(ArgumentError("CG requires a symmetric operator; an implicit term is non-symmetric " *
                            "(e.g. implicit advection). Use GMRES()."))
    end
    mk(s) = similar(u, s)
    return FieldProblem(u, bcs, terms, linsolver, Int(nonlinear_maxiter), Float64(nonlinear_rtol),
                        mk(:un), mk(:f_old), mk(:f_exp), mk(:f_new), mk(:b0), mk(:res), mk(:δ), mk(:tmp),
                        mk(:prev), workspace(linsolver, u), SolveStats(0, 0.0, true))
end

Base.nameof(fp::FieldProblem) = fp.u.name

"""
    MultiPhysicsProblem(problems::FieldProblem...; integrator=BackwardEuler(), t0=0.0,
                        coupling_iterations=1, coupling_rtol=1e-8)

Fields are advanced in the order given. A single-field problem is just
`MultiPhysicsProblem(fp)`.
"""
mutable struct MultiPhysicsProblem{I<:ThetaMethod}
    problems::Vector{FieldProblem}
    integrator::I
    t::Float64
    coupling_iterations::Int
    coupling_rtol::Float64
    fields::Dict{Symbol,Any}
    last_coupling_iterations::Int
end

function MultiPhysicsProblem(problems::FieldProblem...; integrator::ThetaMethod=BackwardEuler(),
                             t0::Real=0.0, coupling_iterations::Integer=1, coupling_rtol::Real=1e-8)
    isempty(problems) && throw(ArgumentError("need at least one FieldProblem"))
    names = map(nameof, problems)
    allunique(names) || throw(ArgumentError("field names must be unique, got $names"))
    d1 = problems[1].u.decomp
    for fp in problems
        dc = fp.u.decomp
        (global_grid(dc) == global_grid(d1) && local_size(dc) == local_size(d1) &&
         global_offset(dc) == global_offset(d1) && ghost_width(dc) == ghost_width(d1)) ||
            throw(ArgumentError("all fields must share the same decomposition (cell-by-cell coupling)"))
    end
    coupling_iterations >= 1 || throw(ArgumentError("coupling_iterations must be >= 1"))
    fields = Dict{Symbol,Any}(nameof(fp) => fp.u for fp in problems)
    return MultiPhysicsProblem(collect(FieldProblem, problems), integrator, Float64(t0),
                               Int(coupling_iterations), Float64(coupling_rtol), fields, 0)
end

"The solution field with the given name."
field(mp::MultiPhysicsProblem, name::Symbol) = mp.fields[name]::Field

context(fp::FieldProblem, mp::MultiPhysicsProblem) = TermContext(fp.u.decomp, fp.bcs, mp.fields)

_not_lagged(term) = !lag_explicit(term)
_has_lagged(terms::Tuple) = any(lag_explicit, terms)

"""
Newton loop on R(w) = α M w - β F(w, t) - b0 with J = α M - β F'  (M = I for finite volume).

`include` restricts the residual's F to the terms it accepts; the θ-method passes it so the
new-time residual carries only the terms that are θ-weighted (implicit + θ-weighted explicit),
while forward-Euler-lagged explicit terms (explicit advection) are held in b0 at the old time.
"""
function nonlinear_solve!(fp::FieldProblem, ctx::TermContext, α, β, t; include=nothing)
    T = eltype(fp.u)
    α, β = T(α), T(β)
    A = ImplicitOperator(fp.terms, ctx, α, β, fp.tmp)
    r0 = 0.0
    for it in 1:fp.nonlinear_maxiter
        evaluate_rhs!(fp.f_new, fp.u, fp.terms, ctx, t; include=include)
        apply_mass!(fp.tmp, fp.u, α, ctx)                      # α M w
        @. fp.res.data = -(fp.tmp.data - β * fp.f_new.data - fp.b0.data)
        constrain_residual!(fp.res, ctx)
        rn = norm_interior(fp.res)
        it == 1 && (r0 = rn)
        it > 1 && rn <= fp.nonlinear_rtol * r0 && break
        fill!(fp.δ.data, 0)
        stats = solve!(fp.δ, A, fp.res, fp.linsolver, fp.ws)
        fp.last_stats = stats
        stats.converged ||
            @warn "linear solver did not converge for field $(nameof(fp))" stats.iterations stats.residual
        @. fp.u.data += fp.δ.data
    end
    return fp
end

function theta_update!(fp::FieldProblem, ctx::TermContext, θ, Δt, t_new)
    T = eltype(fp.u)
    θ, Δt = T(θ), T(Δt)
    if θ == 0 && identity_mass(ctx.decomp)     # explicit: no linear solve when M = I
        @. fp.u.data = fp.un.data + Δt * fp.f_old.data
        return fp
    end
    # θ-method RHS: implicit and θ-weighted explicit terms (e.g. a time-dependent Source) are
    # split (1−θ) at tⁿ / θ at tⁿ⁺¹ via b0 and the new-time residual. Forward-Euler-lagged
    # explicit terms (explicit advection) enter only at tⁿ, at full weight Δt — so a
    # time-dependent velocity does not leak into the new time. b0 carries their old-time value:
    # (1−θ)Δt from f_old (all terms) plus the remaining θΔt from f_exp (lagged terms only).
    apply_mass!(fp.b0, fp.un, one(θ), ctx)                       # M uⁿ
    θ < 1 && (@. fp.b0.data += (1 - θ) * Δt * fp.f_old.data)
    θ > 0 && _has_lagged(fp.terms) && (@. fp.b0.data += θ * Δt * fp.f_exp.data)
    return nonlinear_solve!(fp, ctx, one(θ), θ * Δt, t_new; include=_not_lagged)
end

"""
    step!(mp, Δt)

Advance all fields by one θ-method step with partitioned coupling.
"""
function step!(mp::MultiPhysicsProblem, Δt::Real)
    θ = mp.integrator.θ
    t, t_new = mp.t, mp.t + Δt

    for fp in mp.problems
        limit = theta_stability_limit(mp.integrator, fp.terms, fp.u.decomp)
        Δt > limit && @warn "Δt = $Δt exceeds the θ-method stability limit $limit for field $(nameof(fp))" maxlog = 1
        copyto!(fp.un, fp.u)
    end
    for fp in mp.problems   # old-time RHS pieces, all fields consistently at t^n
        ctx = context(fp, mp)
        θ < 1 && evaluate_rhs!(fp.f_old, fp.u, fp.terms, ctx, t)                     # all terms
        θ > 0 && _has_lagged(fp.terms) &&
            evaluate_rhs!(fp.f_exp, fp.u, fp.terms, ctx, t; include=lag_explicit)    # lagged terms
    end

    for k in 1:mp.coupling_iterations
        change = 0.0
        for fp in mp.problems
            copyto!(fp.prev, fp.u)
            theta_update!(fp, context(fp, mp), θ, Δt, t_new)
            change = max(change, relative_change(fp.u, fp.prev))
        end
        mp.last_coupling_iterations = k
        k > 1 && change <= mp.coupling_rtol && break
    end
    mp.t = t_new
    return mp
end

"""
    run!(mp, t_final, Δt; callback=nothing)

Step to `t_final` with a fixed Δt (must divide the interval). `callback(mp, n)` is
called after every step.
"""
function run!(mp::MultiPhysicsProblem, t_final::Real, Δt::Real; callback=nothing)
    nsteps = round(Int, (t_final - mp.t) / Δt)
    isapprox(mp.t + nsteps * Δt, t_final; rtol=1e-10, atol=1e-14) ||
        throw(ArgumentError("Δt must divide (t_final - t)"))
    for n in 1:nsteps
        step!(mp, Δt)
        callback === nothing || callback(mp, n)
    end
    mp.t = Float64(t_final)
    return mp
end

"""
    solve_steady!(mp; t=mp.t)

Solve F(u) = 0 for every field (J = -F', SPD for diffusion with at least one
Dirichlet face), using partitioned sweeps over fields.
"""
function solve_steady!(mp::MultiPhysicsProblem; t::Real=mp.t)
    for k in 1:mp.coupling_iterations
        change = 0.0
        for fp in mp.problems
            copyto!(fp.prev, fp.u)
            fill!(fp.b0.data, 0)
            nonlinear_solve!(fp, context(fp, mp), 0.0, 1.0, t)
            change = max(change, relative_change(fp.u, fp.prev))
        end
        mp.last_coupling_iterations = k
        k > 1 && change <= mp.coupling_rtol && break
    end
    return mp
end

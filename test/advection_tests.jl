# Phase A: explicit finite-volume advection (Upwind1 / Central2), the multi-layer ghost
# fill it relies on, and the IMEX stability limit.

using DiffusionSolver: evaluate_rhs!, ghost_value

"""
L2 error of the discrete -a·∇u against its analytic value, over a convergence sweep.
`margin` (a fraction of the domain) excludes cells near the boundary: MUSCL's one-sided
reconstruction against boundary ghosts drops to 1st order there, which is expected and
independent of the interior scheme's order.
"""
function advection_operator_errors(D, Ns, a, uex, adotgrad, scheme; margin=0.0)
    ng = required_ghost_width(Advection(a, scheme))
    errs = Float64[]
    for N in Ns
        dc = SerialDecomposition(unit_grid(D, N); ghost_width=ng)
        u = Field(:u, dc)
        set!(u, uex)
        bcs = uniform_bcs(D, Dirichlet((x, t) -> uex(x)))
        ctx = TermContext(dc, bcs, Dict{Symbol,Any}())
        out = Field(:out, dc)
        evaluate_rhs!(out, u, (Advection(a, scheme),), ctx, 0.0)
        A = to_host(out)
        V = cell_volume(global_grid(dc))
        skip = round(Int, margin * N)
        g = ghost_width(dc)
        s = 0.0
        for I in interior_indices(dc)
            all(g + 1 + skip <= I[d] <= g + N - skip for d in 1:D) || continue
            x = cell_center(dc, I)
            s += (A[I] - (-adotgrad(x)))^2
        end
        push!(errs, sqrt(s * V))
    end
    return errs
end

@testset "advection" begin

# ----------------------------------------------------------------------------
# Multi-layer ghost fill (ghost_width = 2), used by higher-order schemes
# ----------------------------------------------------------------------------
@testset "two ghost layers from the BC extrapolation" begin
    for D in (2, 3)
        dc = SerialDecomposition(unit_grid(D, 8); ghost_width=2)
        @test ghost_width(dc) == 2
        u = Field(:u, dc)
        set!(u, x -> 1 + sum(x))                       # a smooth linear-ish field
        # x-low Dirichlet g=2, x-high Neumann g=0.5; others Dirichlet 0
        bcs = BoundaryConditions(((Dirichlet(2.0), Neumann(0.5)),
                                  (ntuple(_ -> (Dirichlet(0.0), Dirichlet(0.0)), D - 1))...)...)
        fill_ghosts!(u, bcs, 0.0)
        A = to_host(u)
        ng = 2
        n = local_size(dc)
        h = global_grid(dc).h[1]
        e1(ℓ) = CartesianIndex(ntuple(k -> k == 1 ? ℓ : 0, D))
        lo = [I for I in interior_indices(dc) if I[1] == ng + 1]      # first owned column
        hi = [I for I in interior_indices(dc) if I[1] == ng + n[1]]   # last owned column
        # x-low Dirichlet and x-high Neumann, both ghost layers, against the extrapolation
        @test all(A[I-e1(ℓ)] ≈ ghost_value(Dirichlet(2.0), A[I], 2.0, h, ℓ) for I in lo, ℓ in 1:ng)
        @test all(A[I+e1(ℓ)] ≈ ghost_value(Neumann(0.5), A[I], 0.5, h, ℓ) for I in hi, ℓ in 1:ng)
    end
end

# ----------------------------------------------------------------------------
# Spatial truncation order of the discrete advection operator -∇·(a u) = -a·∇u.
# Set u = uex, apply the term alone, compare to the analytic -a·∇u.
# ----------------------------------------------------------------------------
@testset "operator convergence (2D), constant velocity" begin
    a = (1.3, -0.7)
    uex = x -> sinpi(x[1]) * sinpi(x[2])
    adotgrad = x -> a[1] * π * cospi(x[1]) * sinpi(x[2]) + a[2] * π * sinpi(x[1]) * cospi(x[2])
    Ns = (16, 32, 64, 128)
    println("\nAdvection operator, 2D, constant a (expect upwind 1, central 2):")
    eu = advection_operator_errors(2, Ns, a, uex, adotgrad, Upwind1())
    ec = advection_operator_errors(2, Ns, a, uex, adotgrad, Central2())
    report("Upwind1 ", Ns, eu)
    report("Central2", Ns, ec)
    @test all(o -> o > 0.9, orders(eu))
    @test all(o -> isapprox(o, 2; atol=0.2), orders(ec))
end

@testset "limited scheme is 2nd order on smooth monotone data" begin
    # a monotone exponential has no interior extremum, so the van Leer limiter stays
    # inactive and the MUSCL reconstruction is fully 2nd order
    a = (1.3, -0.7)
    uex = x -> exp(0.8x[1] + 0.5x[2])
    adotgrad = x -> (a[1] * 0.8 + a[2] * 0.5) * uex(x)
    Ns = (32, 64, 128, 256)
    el = advection_operator_errors(2, Ns, a, uex, adotgrad, Limited(); margin=0.1)
    report("Limited (interior)", Ns, el)
    @test orders(el)[end] > 1.8      # interior MUSCL recovers 2nd order (boundary rows drop to 1st)
end

@testset "limited and upwind are monotone (TVD), central is not stable to march" begin
    # a steep interior top-hat advected by a constant velocity: a TVD scheme must create
    # no value outside the initial range [0, 1] (no new extrema)
    a = (0.6, 0.0)
    hat(x1) = 0.5 * (1 + tanh((x1 - 0.28) / 0.02)) * 0.5 * (1 + tanh((0.52 - x1) / 0.02))
    tf = 0.2
    for scheme in (Upwind1(), Limited())
        N = 128
        ng = required_ghost_width(Advection(a, scheme))
        dc = SerialDecomposition(unit_grid(2, N); ghost_width=ng)
        u = Field(:u, dc)
        set!(u, x -> hat(x[1]))
        bcs = uniform_bcs(2, Neumann(0.0))          # zero-gradient: ghosts inject no new extrema
        term = Advection(a, scheme)
        mp = MultiPhysicsProblem(FieldProblem(u, bcs, (term,)); integrator=ForwardEuler())
        dt = 0.5 * stable_dt(term, dc)
        run!(mp, tf, tf / ceil(Int, tf / dt))
        lo, hi = extrema(host_interior(u))
        @test hi <= 1 + 1e-6                        # no overshoot
        @test lo >= -1e-6                           # no undershoot
    end
end

@testset "operator convergence (3D) + divergence-free rotation" begin
    # solid-body rotation in the x-y plane about the box centre: ∇·a = 0
    a = (x, t) -> (-(x[2] - 0.5), (x[1] - 0.5), 0.0)
    uex = x -> sinpi(x[1]) * sinpi(x[2]) * sinpi(x[3])
    adotgrad = x -> -(x[2] - 0.5) * π * cospi(x[1]) * sinpi(x[2]) * sinpi(x[3]) +
                    (x[1] - 0.5) * π * sinpi(x[1]) * cospi(x[2]) * sinpi(x[3])
    Ns = (12, 24, 48)
    ec = advection_operator_errors(3, Ns, a, uex, adotgrad, Central2())
    report("Central2 3D rotation", Ns, ec)
    @test all(o -> isapprox(o, 2; atol=0.3), orders(ec))
end

# ----------------------------------------------------------------------------
# End-to-end: pure advection of a smooth bump by a constant velocity is an exact
# translation u(x,t) = u0(x - a t). Forward Euler + upwind, Δt below CFL.
# ----------------------------------------------------------------------------
@testset "translation of a smooth bump (upwind, forward Euler)" begin
    a = (0.6, 0.3)
    σ² = 0.01
    bump(x, t) = exp(-((x[1] - 0.35 - a[1] * t)^2 + (x[2] - 0.35 - a[2] * t)^2) / (2σ²))
    tf = 0.2
    Ns = (32, 64, 128)
    errs = Float64[]
    for N in Ns
        dc = SerialDecomposition(unit_grid(2, N))
        u = Field(:u, dc)
        set!(u, x -> bump(x, 0.0))
        bcs = uniform_bcs(2, Dirichlet((x, t) -> bump(x, t)))
        term = Advection(a, Upwind1())
        mp = MultiPhysicsProblem(FieldProblem(u, bcs, (term,)); integrator=ForwardEuler())
        dt_lim = stable_dt(term, dc)
        nsteps = ceil(Int, tf / (0.5dt_lim))
        run!(mp, tf, tf / nsteps)
        push!(errs, error_norms(u, x -> bump(x, tf)).L2)
    end
    report("translation", Ns, errs)
    @test all(o -> o > 0.8, orders(errs))     # first-order upwind
    @test errs[end] < 5e-2
end

# ----------------------------------------------------------------------------
# IMEX: explicit advection is CFL-limited even with implicit (θ ≥ 1/2) diffusion.
# ----------------------------------------------------------------------------
@testset "CFL limit and IMEX stability warning" begin
    N = 32
    dc = SerialDecomposition(unit_grid(2, N))
    a = (2.0, 1.0)
    h = global_grid(dc).h
    @test stable_dt(Advection(a), dc) ≈ 1 / (a[1] / h[1] + a[2] / h[2])

    # backward Euler diffusion (unconditionally stable) + explicit advection: the
    # θ-method limit must still reflect the advective CFL, so stepping above it warns.
    u = Field(:u, dc)
    prob = FieldProblem(u, uniform_bcs(2, Dirichlet(0.0)), (Diffusion(0.1), Advection(a)))
    mp = MultiPhysicsProblem(prob; integrator=BackwardEuler())
    dt_lim = stable_dt(Advection(a), dc)
    @test_logs (:warn, r"stability limit") step!(mp, 2dt_lim)
end

# ----------------------------------------------------------------------------
# End-to-end IMEX: implicit (backward-Euler) diffusion + explicit central advection.
# The fixed point of the IMEX step satisfies the full steady equation L u* + A(u*) + s = 0,
# so marching to steady reproduces the manufactured advection-diffusion solution. One grid
# (a convergence sweep by marching is too costly for the suite); 2nd-order spatial accuracy
# is proven separately by the operator-convergence test above.
# ----------------------------------------------------------------------------
@testset "advection-diffusion steady state by IMEX marching (central)" begin
    κ = 0.1
    a = (1.0, 0.5)
    N = 48
    uex = x -> sinpi(x[1]) * sinpi(x[2])
    lap = x -> -2π^2 * sinpi(x[1]) * sinpi(x[2])
    adg = x -> a[1] * π * cospi(x[1]) * sinpi(x[2]) + a[2] * π * sinpi(x[1]) * cospi(x[2])
    f = x -> adg(x) - κ * lap(x)                       # a·∇u - κΔu
    dc = SerialDecomposition(unit_grid(2, N))
    @test a[1] * global_grid(dc).h[1] / (2κ) < 1       # cell Péclet < 1: central is stable here
    u = Field(:u, dc)
    bcs = uniform_bcs(2, Dirichlet(0.0))
    term = Advection(a, Central2())
    terms = (Diffusion(κ), term, Source((x, t) -> f(x)))
    mp = MultiPhysicsProblem(FieldProblem(u, bcs, terms; linsolver=CG(preconditioner=Multigrid()));
                             integrator=BackwardEuler())
    dt = 0.8 * stable_dt(term, dc)
    prev = fill(Inf, size(interior(u)))
    steps = 0
    for s in 1:8000
        step!(mp, dt)
        cur = Array(interior(u))
        steps = s
        maximum(abs.(cur .- prev)) < 1e-8 && break
        prev = cur
    end
    err = error_norms(u, uex).L2
    @printf("\n  adv-diff IMEX: N = %d, %d steps, L2 error = %.3e\n", N, steps, err)
    @test steps < 8000                                 # actually reached steady state
    @test err < 5e-4                                   # consistent with 2nd order at N = 48
end

# ----------------------------------------------------------------------------
# Explicit terms are forward-Euler lagged to tⁿ, not θ-weighted into the new time.
# With a time-dependent velocity a(x,t) = 1 + 4t (a doubles over Δt = 0.25), one filled cell
# advects a fraction a(tⁿ)·Δt/h = 0.25 into its right neighbour — for EVERY θ. When the
# θ-fraction wrongly used a(tⁿ⁺¹) = 2 the step gave 0.50 (BE) / 0.375 (CN). The steady fixed
# point is unaffected (constant velocity), which is why the marching test above still passes.
# ----------------------------------------------------------------------------
@testset "explicit advection is lagged to the old time (time-dependent velocity)" begin
    function neighbour_fraction(integrator)
        dc = SerialDecomposition(CartesianGrid((7,), (0.0,), (7.0,)))   # h = 1
        u = Field(:u, dc)
        set!(u, x -> (2.0 < x[1] < 3.0) ? 1.0 : 0.0)                    # unit pulse in cell 3
        a = (x, t) -> (1.0 + 4.0 * t,)                                  # a(0) = 1, a(0.25) = 2
        mp = MultiPhysicsProblem(
            FieldProblem(u, uniform_bcs(1, Dirichlet(0.0)), (Advection(a, Upwind1()),));
            integrator=integrator)
        step!(mp, 0.25)
        return host_interior(u)[4]                                      # right neighbour, was 0
    end
    @test neighbour_fraction(ForwardEuler()) ≈ 0.25 atol = 1e-12
    @test neighbour_fraction(CrankNicolson()) ≈ 0.25 atol = 1e-12
    @test neighbour_fraction(BackwardEuler()) ≈ 0.25 atol = 1e-12
end

end

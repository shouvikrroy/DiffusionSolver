# Phase B: implicit advection (jvp!/add_diagonal! on the Advection term) solved with the
# non-symmetric Krylov method GMRES(m). Checks the solver itself (against CG on an SPD
# operator), its robustness across cell Péclet numbers, the end-to-end steady
# convection-diffusion order, equivalence with the explicit IMEX path, unconditional
# stability, the Limited deferred correction, and the FieldProblem solver gate.

"True residual ‖b − A x‖₂ over the owned cells (host)."
function true_residual(A, x, b)
    Ax = similar(b, :Ax)
    DiffusionSolver.apply!(Ax, A, x)
    return sqrt(sum(abs2, host_interior(b) .- host_interior(Ax)))
end

"""
Steady convection-diffusion MMS: κΔu − a·∇u + f = 0 with u = sin(πx)sin(πy) and
f = a·∇u + 2κπ²u, solved with implicit advection + GMRES. Returns the L2 errors over Ns.
"""
function cd_steady_errors(Ns, a, κ, scheme; maxiter=1)
    uex = x -> sinpi(x[1]) * sinpi(x[2])
    adg = x -> a[1] * π * cospi(x[1]) * sinpi(x[2]) + a[2] * π * sinpi(x[1]) * cospi(x[2])
    f = x -> adg(x) + 2κ * π^2 * uex(x)
    errs = Float64[]
    for N in Ns
        ng = required_ghost_width(Advection(a, scheme))
        dc = SerialDecomposition(unit_grid(2, N); ghost_width=ng)
        u = Field(:u, dc)
        terms = (Diffusion(κ), Advection(a, scheme; implicit=true), Source((x, t) -> f(x)))
        mp = MultiPhysicsProblem(FieldProblem(u, uniform_bcs(2, Dirichlet(0.0)), terms;
                                              linsolver=GMRES(rtol=1e-11, restart=50),
                                              nonlinear_maxiter=maxiter, nonlinear_rtol=1e-11))
        solve_steady!(mp)
        push!(errs, error_norms(u, uex).L2)
    end
    return errs
end

@testset "gmres + implicit advection" begin

# ----------------------------------------------------------------------------
# GMRES must reproduce CG on a symmetric positive-definite operator.
# ----------------------------------------------------------------------------
@testset "GMRES matches CG on an SPD operator" begin
    dc = SerialDecomposition(unit_grid(2, 24))
    bcs = BoundaryConditions((Dirichlet(0.0), Neumann(0.0)), (Dirichlet(0.0), Dirichlet(0.0)))
    terms = (Diffusion(x -> 1 + x[1], dc), LinearReaction(0.5))
    ctx = TermContext(dc, bcs, Dict{Symbol,Any}())
    A = DiffusionSolver.ImplicitOperator(terms, ctx, 1.0, 0.01, Field(:tmp, dc))
    b = set!(Field(:b, dc), x -> exp(x[1]) * sin(π * x[2]))

    xcg = Field(:xcg, dc)
    DiffusionSolver.solve!(xcg, A, b, CG(rtol=1e-12), DiffusionSolver.workspace(CG(), xcg))
    xg = Field(:xg, dc)
    sg = GMRES(rtol=1e-12)
    stg = DiffusionSolver.solve!(xg, A, b, sg, DiffusionSolver.workspace(sg, xg))

    @test stg.converged
    @test host_interior(xg) ≈ host_interior(xcg) rtol = 1e-9
    @test true_residual(A, xg, b) <= 1e-11 * norm_interior(b) + 1e-12
end

# ----------------------------------------------------------------------------
# The headline: GMRES drives the non-symmetric convection-diffusion operator
# (J = −κΔ + a·∇, from steady α = 0, β = 1) to tolerance at low AND high cell Péclet.
# Upwind adds numerical diffusion (an M-matrix) and stays robust across the whole range;
# central is tested where it is well-behaved. BiCGStab would risk breakdown here.
# ----------------------------------------------------------------------------
@testset "GMRES across cell Péclet numbers" begin
    N = 48
    dc = SerialDecomposition(unit_grid(2, N))
    bcs = uniform_bcs(2, Dirichlet(0.0))
    a = (1.0, 0.3)
    amag = sqrt(a[1]^2 + a[2]^2)
    h = global_grid(dc).h[1]
    b = set!(Field(:b, dc), x -> exp(x[1]) * sin(π * x[2]))
    println("\nGMRES on −κΔ + a·∇ (N = $N):")
    for (scheme, κs) in ((Upwind1(), (1.0, 0.1, 0.01, 1e-3, 1e-4)), (Central2(), (1.0, 0.1)))
        for κ in κs
            terms = (Diffusion(κ), Advection(a, scheme; implicit=true))
            ctx = TermContext(dc, bcs, Dict{Symbol,Any}())
            A = DiffusionSolver.ImplicitOperator(terms, ctx, 0.0, 1.0, Field(:tmp, dc))
            x = Field(:x, dc)
            s = GMRES(rtol=1e-9, restart=50, maxiter=20_000)
            stats = DiffusionSolver.solve!(x, A, b, s, DiffusionSolver.workspace(s, x))
            res = true_residual(A, x, b)
            @printf("  %-9s κ = %.0e  cell Pe = %7.1f  iters = %4d  converged = %s\n",
                    nameof(typeof(scheme)), κ, amag * h / κ, stats.iterations, stats.converged)
            @test stats.converged
            @test res <= 1e-8 * norm_interior(b) + 1e-12
        end
    end
end

# ----------------------------------------------------------------------------
# End-to-end spatial order: implicit central advection + GMRES on the steady MMS.
# ----------------------------------------------------------------------------
@testset "steady convection-diffusion MMS is 2nd order (implicit central + GMRES)" begin
    println("\nSteady convection-diffusion, implicit central + GMRES (expect order 2):")
    Ns = (16, 32, 64)
    e = cd_steady_errors(Ns, (1.0, 0.5), 0.1, Central2())
    report("central, κ = 0.1", Ns, e)
    @test all(o -> isapprox(o, 2; atol=0.15), orders(e))
end

# ----------------------------------------------------------------------------
# The implicit operator and the explicit IMEX rhs discretise the SAME flux, so they must
# reach the same steady root F(u) = 0. Solve it implicitly (one "infinite-Δt" GMRES solve)
# and explicitly (IMEX marching) and compare — a cross-check of the two code paths.
# ----------------------------------------------------------------------------
@testset "implicit-GMRES steady == explicit-IMEX-marched steady" begin
    N, κ, a = 32, 0.1, (1.0, 0.5)
    uex = x -> sinpi(x[1]) * sinpi(x[2])
    adg = x -> a[1] * π * cospi(x[1]) * sinpi(x[2]) + a[2] * π * sinpi(x[1]) * cospi(x[2])
    f = x -> adg(x) + 2κ * π^2 * uex(x)
    mkterms() = (Diffusion(κ), Source((x, t) -> f(x)))

    # (a) implicit advection, single steady GMRES solve
    dc = SerialDecomposition(unit_grid(2, N))
    ui = Field(:ui, dc)
    ti = (mkterms()..., Advection(a, Central2(); implicit=true))
    mpi = MultiPhysicsProblem(FieldProblem(ui, uniform_bcs(2, Dirichlet(0.0)), ti;
                                           linsolver=GMRES(rtol=1e-12, restart=60)))
    solve_steady!(mpi)

    # (b) explicit central advection, IMEX marching to steady (backward-Euler diffusion)
    ue = Field(:ue, dc)
    adv = Advection(a, Central2())
    te = (mkterms()..., adv)
    mpe = MultiPhysicsProblem(FieldProblem(ue, uniform_bcs(2, Dirichlet(0.0)), te;
                                           linsolver=CG(preconditioner=Multigrid()));
                              integrator=BackwardEuler())
    dt = 0.8 * stable_dt(adv, dc)
    prev = fill(Inf, size(interior(ue)))
    for _ in 1:8000
        step!(mpe, dt)
        cur = Array(interior(ue))
        maximum(abs.(cur .- prev)) < 1e-10 && break
        prev = cur
    end
    @test host_interior(ui) ≈ host_interior(ue) rtol = 1e-6
end

# ----------------------------------------------------------------------------
# Unconditional stability: with advection implicit there are no explicit terms, so the
# θ-method stability limit is infinite and a Δt far above the CFL steps without warning.
# ----------------------------------------------------------------------------
@testset "implicit advection removes the advective CFL" begin
    N = 32
    dc = SerialDecomposition(unit_grid(2, N))
    a = (2.0, 1.0)
    u = set!(Field(:u, dc), x -> exp(-30 * ((x[1] - 0.5)^2 + (x[2] - 0.5)^2)))
    adv = Advection(a, Upwind1(); implicit=true)
    terms = (Diffusion(0.05), adv)
    prob = FieldProblem(u, uniform_bcs(2, Dirichlet(0.0)), terms; linsolver=GMRES(rtol=1e-10))
    @test DiffusionSolver.theta_stability_limit(BackwardEuler(), prob.terms, dc) == Inf

    mp = MultiPhysicsProblem(prob; integrator=BackwardEuler())
    dt_cfl = stable_dt(Advection(a, Upwind1()), dc)
    @test_logs step!(mp, 50 * dt_cfl)          # 50× CFL, no stability warning
    @test prob.last_stats.converged
    lo, hi = extrema(host_interior(u))
    @test isfinite(lo) && isfinite(hi)          # did not blow up
    @test -1e-6 <= lo && hi <= 1 + 1e-6         # upwind stays monotone even at 50× CFL
end

# ----------------------------------------------------------------------------
# Deferred correction: the nonlinear Limited flux uses the upwind Jacobian in the implicit
# operator but the true limited flux in the residual, so Newton iterations converge to the
# same steady solution as the explicit Limited scheme.
# ----------------------------------------------------------------------------
@testset "implicit Limited (deferred correction) matches explicit Limited steady" begin
    N, κ, a = 32, 0.1, (1.0, 0.5)
    uex = x -> sinpi(x[1]) * sinpi(x[2])
    adg = x -> a[1] * π * cospi(x[1]) * sinpi(x[2]) + a[2] * π * sinpi(x[1]) * cospi(x[2])
    f = x -> adg(x) + 2κ * π^2 * uex(x)
    ng = required_ghost_width(Advection(a, Limited()))

    # implicit Limited: upwind Jacobian + limited residual, several Newton steps
    dc = SerialDecomposition(unit_grid(2, N); ghost_width=ng)
    ui = Field(:ui, dc)
    ti = (Diffusion(κ), Advection(a, Limited(); implicit=true), Source((x, t) -> f(x)))
    mpi = MultiPhysicsProblem(FieldProblem(ui, uniform_bcs(2, Dirichlet(0.0)), ti;
                                           linsolver=GMRES(rtol=1e-12, restart=60),
                                           nonlinear_maxiter=12, nonlinear_rtol=1e-10))
    solve_steady!(mpi)
    @test mpi.problems[1].last_stats.converged

    # explicit Limited marched to steady
    ue = Field(:ue, dc)
    adv = Advection(a, Limited())
    te = (Diffusion(κ), adv, Source((x, t) -> f(x)))
    mpe = MultiPhysicsProblem(FieldProblem(ue, uniform_bcs(2, Dirichlet(0.0)), te;
                                           linsolver=CG(preconditioner=Multigrid()));
                              integrator=BackwardEuler())
    dt = 0.8 * stable_dt(adv, dc)
    prev = fill(Inf, size(interior(ue)))
    for _ in 1:8000
        step!(mpe, dt)
        cur = Array(interior(ue))
        maximum(abs.(cur .- prev)) < 1e-10 && break
        prev = cur
    end
    @test host_interior(ui) ≈ host_interior(ue) rtol = 1e-5
end

# ----------------------------------------------------------------------------
# The solver gate: CG is refused for an implicit (non-symmetric) advection; GMRES is fine.
# ----------------------------------------------------------------------------
@testset "FieldProblem refuses CG for implicit advection, accepts GMRES" begin
    dc = SerialDecomposition(unit_grid(2, 8))
    u = Field(:u, dc)
    bcs = uniform_bcs(2, Dirichlet(0.0))
    terms = (Diffusion(0.1), Advection((1.0, 0.0), Upwind1(); implicit=true))
    @test_throws ArgumentError FieldProblem(u, bcs, terms)                       # default CG
    @test_throws ArgumentError FieldProblem(u, bcs, terms; linsolver=CG())
    @test FieldProblem(u, bcs, terms; linsolver=GMRES()) isa FieldProblem        # non-symmetric OK
    # an explicit advection is still fine with CG (it is not in the implicit operator)
    @test FieldProblem(u, bcs, (Diffusion(0.1), Advection((1.0, 0.0)))) isa FieldProblem
end

end

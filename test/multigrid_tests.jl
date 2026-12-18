# Geometric multigrid preconditioner: verification.
# Included from runtests.jl (uses unit_grid, orders, π²).

using Random

const DSm = DiffusionSolver

function mg_operator(D, N; κ=1.0, bcs=uniform_bcs(D, Dirichlet(0.0)), α=0.0, β=1.0, k=0.0)
    dc = SerialDecomposition(unit_grid(D, N))
    diff = κ isa Function ? Diffusion(κ, dc) : Diffusion(κ)
    terms = k == 0 ? (diff,) : (diff, LinearReaction(k))
    ctx = TermContext(dc, bcs, Dict{Symbol,Any}())
    return dc, DSm.ImplicitOperator(terms, ctx, α, β, Field(:tmp, dc))
end

@testset "Multigrid" begin

@testset "restriction is the scaled transpose of prolongation ($(D)D)" for D in (2, 3)
    Random.seed!(3)
    N = D == 2 ? 12 : 8
    bcs = BoundaryConditions(((d == 1 ? (Dirichlet(0.0), Neumann(0.0)) : (Neumann(0.0), Dirichlet(0.0))) for d in 1:D)...)
    df = SerialDecomposition(unit_grid(D, N)); dc = DSm.coarsen(df)
    signs = DSm.transfer_signs(bcs, Float64)
    rf = Field(:rf, df); interior(rf) .= randn(size(interior(rf)))
    ec = Field(:ec, dc); interior(ec) .= randn(size(interior(ec)))
    Rr = Field(:Rr, dc); Pe = Field(:Pe, df)
    DSm.launch_interior!(DSm.restrict_kernel!, dc, Rr.data, rf.data, local_size(dc), local_size(df), signs, 1)
    DSm.launch_interior!(DSm.prolong_add_kernel!, df, Pe.data, ec.data, local_size(dc), signs, 1)
    @test dot_interior(Rr, ec) ≈ dot_interior(rf, Pe) / 2^D rtol = 1e-12
    # prolongation of a constant away from boundaries reproduces the constant
    set!(ec, 1.0); fill!(Pe.data, 0)
    DSm.launch_interior!(DSm.prolong_add_kernel!, df, Pe.data, ec.data, local_size(dc), signs, 1)
    inner = CartesianIndices(ntuple(_ -> 3:N, D))
    @test all(≈(1.0), Pe.data[inner])
end

@testset "V-cycle preconditioner is symmetric positive definite ($(D)D)" for D in (2, 3)
    Random.seed!(4)
    N = D == 2 ? 32 : 16
    dc, A = mg_operator(D, N; κ=x -> 1 + x[1] + x[D]^2,
                        bcs=BoundaryConditions(((d == 1 ? (Dirichlet(0.0), Neumann(0.0)) : (Neumann(0.0), Dirichlet(0.0))) for d in 1:D)...),
                        α=1.0, β=0.01, k=0.5)
    x = Field(:x, dc)
    h = DSm.build_hierarchy(A, x, Multigrid())
    @test length(h.levels) >= 3
    r1 = Field(:r1, dc); r2 = Field(:r2, dc); z1 = Field(:z1, dc); z2 = Field(:z2, dc)
    interior(r1) .= randn(size(interior(r1))); interior(r2) .= randn(size(interior(r2)))
    DSm.vcycle!(z1, r1, h); DSm.vcycle!(z2, r2, h)
    @test dot_interior(z1, r2) ≈ dot_interior(r1, z2) rtol = 1e-10
    @test dot_interior(z1, r1) > 0
end

@testset "mesh-independent iteration counts ($(D)D)" for D in (2, 3)
    Random.seed!(5)
    Ns = D == 2 ? (32, 64, 128, 256) : (16, 32, 64)
    its = Int[]
    for N in Ns
        dc, A = mg_operator(D, N)
        b = Field(:b, dc); interior(b) .= randn(size(interior(b)))
        x = Field(:x, dc); s = CG(rtol=1e-8, preconditioner=Multigrid())
        st = DSm.solve!(x, A, b, s, DSm.workspace(s, x))
        @test st.converged
        push!(its, st.iterations)
    end
    println("  MG-CG iterations, $(D)D, N = $(Ns): $(its)")
    @test maximum(its) <= 12
    @test maximum(its) - minimum(its) <= 2
end

@testset "same solution as Jacobi-CG (variable κ, mixed BCs, reaction)" begin
    Random.seed!(6)
    bcs = BoundaryConditions((Dirichlet(0.0), Neumann(0.0)), (Neumann(0.0), Dirichlet(0.0)))
    dc, A = mg_operator(2, 64; κ=x -> 1 + 10x[1], bcs=bcs, α=1.0, β=1e-3, k=2.0)
    b = Field(:b, dc); interior(b) .= randn(64, 64)
    xj = Field(:xj, dc); xm = Field(:xm, dc)
    sj = CG(rtol=1e-12); sm = CG(rtol=1e-12, preconditioner=Multigrid())
    stj = DSm.solve!(xj, A, b, sj, DSm.workspace(sj, xj))
    stm = DSm.solve!(xm, A, b, sm, DSm.workspace(sm, xm))
    @test stj.converged && stm.converged
    @test stm.iterations < stj.iterations ÷ 4
    @test host_interior(xm) ≈ host_interior(xj) rtol = 1e-9
end

@testset "MG-CG inside the solver: MMS order and transient accuracy" begin
    u2(x) = sin(π * x[1]) * sin(π * x[2])
    errs = Float64[]
    for N in (16, 32, 64, 128)
        dc = SerialDecomposition(unit_grid(2, N))
        u = Field(:u, dc)
        fp = FieldProblem(u, uniform_bcs(2, Dirichlet(0.0)),
                          (Diffusion(x -> 1 + x[1] / 2, dc),
                           Source((x, t) -> 2(1 + x[1] / 2) * π² * sin(π * x[1]) * sin(π * x[2]) - π / 2 * cos(π * x[1]) * sin(π * x[2])));
                          linsolver=CG(rtol=1e-12, preconditioner=Multigrid()))
        solve_steady!(MultiPhysicsProblem(fp))
        @test fp.last_stats.iterations <= 15
        push!(errs, error_norms(u, u2).L2)
    end
    @test all(o -> isapprox(o, 2; atol=0.1), orders(errs))

    # transient: identical answers to Jacobi-CG; hierarchy built once and reused
    function run(prec)
        g = CartesianGrid((64, 64), (-1, -1), (1, 1)); dc = SerialDecomposition(g)
        u = set!(Field(:u, dc), x -> exp(-10 * sum(abs2, x)))
        fp = FieldProblem(u, uniform_bcs(2, Neumann(0.0)), (Diffusion(0.1),); linsolver=CG(rtol=1e-12, preconditioner=prec))
        mp = MultiPhysicsProblem(fp; integrator=CrankNicolson())
        m0 = integrate(u)
        run!(mp, 0.2, 0.02)
        return host_interior(u), integrate(u) / m0, fp
    end
    uj, cj, _ = run(nothing)
    um, cm, fpm = run(Multigrid())
    @test um ≈ uj rtol = 1e-9
    @test cm ≈ 1 rtol = 1e-10                      # conservation with zero-flux boundaries
    h = fpm.ws.mg[]
    @test h !== nothing && length(h.levels) >= 4
end

@testset "Q1 nodal multigrid" begin
    # Restriction is the exact transpose of prolongation: R = Pᵀ (σ = 1, no 1/2ᴰ — that
    # factor normalises FV cell averages and does not apply to nodal FE transfers).
    @testset "nodal restriction = transpose of prolongation ($(D)D)" for D in (2, 3)
        Random.seed!(7)
        N = D == 2 ? 12 : 8
        df = Q1Space(unit_grid(D, N)); dc = DSm.coarsen(df)
        rf = Field(:rf, df); interior(rf) .= randn(size(interior(rf)))
        ec = Field(:ec, dc); interior(ec) .= randn(size(interior(ec)))
        Rr = Field(:Rr, dc); Pe = Field(:Pe, df)
        DSm.launch_interior!(DSm.q1_restrict_kernel!, dc, Rr.data, rf.data, local_size(df), 1)
        DSm.launch_interior!(DSm.q1_prolong_add_kernel!, df, Pe.data, ec.data, local_size(dc), 1)
        @test dot_interior(Rr, ec) ≈ dot_interior(rf, Pe) rtol = 1e-12
        # prolongation of a constant reproduces that constant at every node (boundaries included)
        set!(ec, 1.0); fill!(Pe.data, 0)
        DSm.launch_interior!(DSm.q1_prolong_add_kernel!, df, Pe.data, ec.data, local_size(dc), 1)
        @test all(≈(1.0), host_interior(Pe))
    end

    # Direct SPD operator (Neumann + mass = M + K, cleanly positive definite on the full node
    # space): MG-CG is mesh-independent, Jacobi-CG grows ~1/h.
    q1_op(N) = (sp = Q1Space(unit_grid(2, N));
                (sp, DSm.ImplicitOperator((Diffusion(1.0),),
                                          TermContext(sp, uniform_bcs(2, Neumann(0.0)), Dict{Symbol,Any}()),
                                          1.0, 1.0, Field(:tmp, sp))))
    @testset "mesh-independent iterations, same answer as Jacobi-CG" begin
        Random.seed!(8)
        Ns = (32, 64, 128); itj = Int[]; itm = Int[]
        for N in Ns
            sp, A = q1_op(N)
            b = Field(:b, sp); interior(b) .= randn(size(interior(b)))
            xj = Field(:xj, sp); xm = Field(:xm, sp)
            sj = CG(rtol=1e-10, maxiter=20000); sm = CG(rtol=1e-10, preconditioner=Multigrid())
            stj = DSm.solve!(xj, A, b, sj, DSm.workspace(sj, xj))
            stm = DSm.solve!(xm, A, b, sm, DSm.workspace(sm, xm))
            @test stj.converged && stm.converged
            @test host_interior(xm) ≈ host_interior(xj) rtol = 1e-8
            push!(itj, stj.iterations); push!(itm, stm.iterations)
        end
        println("  Q1 MG-CG iterations, N = $(Ns): $(itm)  (Jacobi-CG: $(itj))")
        @test maximum(itm) <= 10
        @test maximum(itm) - minimum(itm) <= 2
        @test 10 * itm[end] < itj[end]            # MG flat while Jacobi grows with the mesh
    end

    # Inside the solver: Q1 Poisson MMS keeps 2nd-order accuracy with MG-CG in few iterations.
    @testset "MG-CG inside the solver: Poisson MMS order 2" begin
        u2(x) = sin(π * x[1]) * sin(π * x[2])
        errs = Float64[]; its = Int[]
        for N in (16, 32, 64, 128)
            sp = Q1Space(unit_grid(2, N))
            u = Field(:u, sp)
            fp = FieldProblem(u, uniform_bcs(2, Dirichlet(0.0)),
                              (Diffusion(1.0), Source((x, t) -> 2π² * sin(π * x[1]) * sin(π * x[2])));
                              linsolver=CG(rtol=1e-10, preconditioner=Multigrid()))
            solve_steady!(MultiPhysicsProblem(fp))
            @test fp.last_stats.converged
            push!(its, fp.last_stats.iterations); push!(errs, error_norms(u, u2).L2)
        end
        println("  Q1 MG-CG in-solver iterations: $(its)")
        @test maximum(its) <= 12
        @test all(o -> isapprox(o, 2; atol=0.1), orders(errs))
    end
end

@testset "Q1 multigrid-GMRES for advection–diffusion (SUPG)" begin
    # The non-symmetric SUPG operator uses GMRES; multigrid goes in as a right-preconditioner
    # (one V-cycle per Arnoldi step). This is the boundary-layer benchmark case.
    κ = 0.05; a = (1.0, 0.5)
    layer = BoundaryConditions((Dirichlet(1.0), Dirichlet(0.0)), (Dirichlet(1.0), Dirichlet(0.0)))
    Ns = (40, 80, 160); itj = Int[]; itm = Int[]
    for N in Ns
        sp = Q1Space(CartesianGrid((N, N), (0.0, 0.0), (1.0, 1.0)))
        terms = (Diffusion(κ), Advection(a, SUPG(κ); implicit=true))
        uj = Field(:uj, sp); um = Field(:um, sp)
        fpj = FieldProblem(uj, layer, terms; linsolver=GMRES(rtol=1e-9, restart=120, maxiter=200_000))
        fpm = FieldProblem(um, layer, terms;
                           linsolver=GMRES(rtol=1e-9, restart=120, maxiter=200_000, preconditioner=Multigrid()))
        solve_steady!(MultiPhysicsProblem(fpj)); solve_steady!(MultiPhysicsProblem(fpm))
        @test fpj.last_stats.converged && fpm.last_stats.converged
        @test host_interior(um) ≈ host_interior(uj) rtol = 1e-6
        push!(itj, fpj.last_stats.iterations); push!(itm, fpm.last_stats.iterations)
    end
    println("  Q1 MG-GMRES iterations (SUPG), N = $(Ns): $(itm)  (Jacobi-GMRES: $(itj))")
    @test maximum(itm) <= 15
    @test maximum(itm) - minimum(itm) <= 3
    @test 10 * itm[end] < itj[end]            # flat while Jacobi-GMRES grows with the mesh
end

@testset "non-coarsenable grids fall back to Jacobi sweeps" begin
    # a grid that cannot be halved collapses to a single level (Jacobi sweeps): still converges
    dc, A = mg_operator(2, 7)
    b = set!(Field(:b, dc), 1.0); x = Field(:x, dc); s = CG(rtol=1e-10, preconditioner=Multigrid())
    @test DSm.solve!(x, A, b, s, DSm.workspace(s, x)).converged
end

end

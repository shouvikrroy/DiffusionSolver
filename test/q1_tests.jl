# Q1 Galerkin finite elements: verification.
# Included from runtests.jl (uses its helpers: unit_grid, orders, report, π²).

using SparseArrays, LinearAlgebra

"""
Independent reference: assemble the Q1 mass and stiffness matrices in 2D with Gauss
quadrature and Lagrange shape functions (no tensor-product shortcuts), constant κ.
Node numbering: column-major over the (N+1)×(N+1) node grid.
"""
function assemble_q1_2d(N, κ)
    h = 1 / N
    n1 = N + 1
    gid(i, j) = i + 1 + j * n1
    ξ = (-1 / sqrt(3), 1 / sqrt(3))
    φ1(a, x) = a == 0 ? (1 - x) / 2 : (1 + x) / 2
    dφ1(a, x) = a == 0 ? -0.5 : 0.5
    Iv = Int[]; Jv = Int[]; Mv = Float64[]; Kv = Float64[]
    for ey in 0:N-1, ex in 0:N-1
        for (ai, bi) in Iterators.product(0:3, 0:3)
            a = (ai & 1, ai >> 1); b = (bi & 1, bi >> 1)
            m = 0.0; k = 0.0
            for qx in ξ, qy in ξ
                w = (h / 2)^2
                φa = φ1(a[1], qx) * φ1(a[2], qy); φb = φ1(b[1], qx) * φ1(b[2], qy)
                ga = (dφ1(a[1], qx) * φ1(a[2], qy) * 2 / h, φ1(a[1], qx) * dφ1(a[2], qy) * 2 / h)
                gb = (dφ1(b[1], qx) * φ1(b[2], qy) * 2 / h, φ1(b[1], qx) * dφ1(b[2], qy) * 2 / h)
                m += w * φa * φb
                k += w * κ * (ga[1] * gb[1] + ga[2] * gb[2])
            end
            push!(Iv, gid(ex + a[1], ey + a[2])); push!(Jv, gid(ex + b[1], ey + b[2]))
            push!(Mv, m); push!(Kv, k)
        end
    end
    return sparse(Iv, Jv, Mv, n1^2, n1^2), sparse(Iv, Jv, Kv, n1^2, n1^2)
end

"""
Independent reference for the Q1 advection matrix C_ij = ∫ φ_i (a·∇φ_j) in 1D, a constant
velocity `a`, assembled with 2-point Gauss quadrature and linear shape functions.
"""
function assemble_q1_adv_1d(N, a)
    h = 1 / N; n1 = N + 1
    ξ = (-1 / sqrt(3), 1 / sqrt(3))
    φ(p, x) = p == 0 ? (1 - x) / 2 : (1 + x) / 2
    dφ(p) = p == 0 ? -0.5 : 0.5
    Iv = Int[]; Jv = Int[]; Cv = Float64[]
    for e in 0:N-1, ai in 0:1, bi in 0:1
        c = 0.0
        for qx in ξ
            c += (h / 2) * φ(ai, qx) * (a * dφ(bi) * 2 / h)   # weight 1, Jacobian h/2
        end
        push!(Iv, e + ai + 1); push!(Jv, e + bi + 1); push!(Cv, c)
    end
    return sparse(Iv, Jv, Cv, n1, n1)
end

"Independent reference for the 2D Q1 advection matrix, constant velocity `avel = (ax, ay)`."
function assemble_q1_adv_2d(N, avel)
    ax, ay = avel
    h = 1 / N; n1 = N + 1
    gid(i, j) = i + 1 + j * n1
    ξ = (-1 / sqrt(3), 1 / sqrt(3))
    φ1(p, x) = p == 0 ? (1 - x) / 2 : (1 + x) / 2
    dφ1(p) = p == 0 ? -0.5 : 0.5
    Iv = Int[]; Jv = Int[]; Cv = Float64[]
    for ey in 0:N-1, ex in 0:N-1, ai in 0:3, bi in 0:3
        a = (ai & 1, ai >> 1); b = (bi & 1, bi >> 1)
        c = 0.0
        for qx in ξ, qy in ξ
            w = (h / 2)^2
            φa = φ1(a[1], qx) * φ1(a[2], qy)
            gbx = dφ1(b[1]) * (2 / h) * φ1(b[2], qy)
            gby = φ1(b[1], qx) * dφ1(b[2]) * (2 / h)
            c += w * φa * (ax * gbx + ay * gby)
        end
        push!(Iv, gid(ex + a[1], ey + a[2])); push!(Jv, gid(ex + b[1], ey + b[2])); push!(Cv, c)
    end
    return sparse(Iv, Jv, Cv, n1^2, n1^2)
end

"Independent reference for the 1D SUPG matrix S_ij = ∫ τ (a φ_i')(a φ_j'), constant a and τ."
function assemble_q1_supg_1d(N, a, τ)
    h = 1 / N; n1 = N + 1
    ξ = (-1 / sqrt(3), 1 / sqrt(3))
    dφ(p) = p == 0 ? -0.5 : 0.5
    Iv = Int[]; Jv = Int[]; Sv = Float64[]
    for e in 0:N-1, ai in 0:1, bi in 0:1
        s = 0.0
        for qx in ξ
            gai = dφ(ai) * 2 / h; gbi = dφ(bi) * 2 / h
            s += (h / 2) * τ * (a * gai) * (a * gbi)
        end
        push!(Iv, e + ai + 1); push!(Jv, e + bi + 1); push!(Sv, s)
    end
    return sparse(Iv, Jv, Sv, n1, n1)
end

"Independent reference for the 2D SUPG matrix S_ij = ∫ τ (a·∇φ_i)(a·∇φ_j), constant a and τ."
function assemble_q1_supg_2d(N, avel, τ)
    ax, ay = avel
    h = 1 / N; n1 = N + 1
    gid(i, j) = i + 1 + j * n1
    ξ = (-1 / sqrt(3), 1 / sqrt(3))
    φ1(p, x) = p == 0 ? (1 - x) / 2 : (1 + x) / 2
    dφ1(p) = p == 0 ? -0.5 : 0.5
    Iv = Int[]; Jv = Int[]; Sv = Float64[]
    for ey in 0:N-1, ex in 0:N-1, ai in 0:3, bi in 0:3
        a = (ai & 1, ai >> 1); b = (bi & 1, bi >> 1)
        s = 0.0
        for qx in ξ, qy in ξ
            w = (h / 2)^2
            gax = dφ1(a[1]) * (2 / h) * φ1(a[2], qy); gay = φ1(a[1], qx) * dφ1(a[2]) * (2 / h)
            gbx = dφ1(b[1]) * (2 / h) * φ1(b[2], qy); gby = φ1(b[1], qx) * dφ1(b[2]) * (2 / h)
            s += w * τ * (ax * gax + ay * gay) * (ax * gbx + ay * gby)
        end
        push!(Iv, gid(ex + a[1], ey + a[2])); push!(Jv, gid(ex + b[1], ey + b[2])); push!(Sv, s)
    end
    return sparse(Iv, Jv, Sv, n1^2, n1^2)
end

function q1_steady_errors(D, Ns, uex, f, bcs; κ=1.0, k=0.0, mass=:consistent)
    errs = Float64[]
    for N in Ns
        sp = Q1Space(unit_grid(D, N); mass=mass)
        u = Field(:u, sp)
        diff = κ isa Function ? Diffusion(κ, sp) : Diffusion(κ)
        terms = k == 0 ? (diff, Source((x, t) -> f(x))) : (diff, LinearReaction(k), Source((x, t) -> f(x)))
        solve_steady!(MultiPhysicsProblem(FieldProblem(u, bcs, terms; linsolver=CG(rtol=1e-12))))
        push!(errs, error_norms(u, uex).L2)
    end
    return errs
end

@testset "Q1 finite elements" begin

@testset "Q1 operator matches independent sparse assembly" begin
    N, κ, α, β = 7, 1.7, 0.8, 0.3
    M, K = assemble_q1_2d(N, κ)
    sp = Q1Space(unit_grid(2, N))
    bcs = BoundaryConditions((Dirichlet(0.0), Neumann(0.0)), (Neumann(0.0), Dirichlet(0.0)))
    ctx = TermContext(sp, bcs, Dict{Symbol,Any}())
    A = DiffusionSolver.ImplicitOperator((Diffusion(κ),), ctx, α, β, Field(:tmp, sp))
    v = Field(:v, sp); Av = Field(:Av, sp)
    interior(v) .= randn(N + 1, N + 1)
    DiffusionSolver.apply!(Av, A, v)          # zeroes v on Dirichlet nodes first
    free = [!(i == 0 || j == N) for i in 0:N, j in 0:N]    # x = 0 and y = 1 are Dirichlet
    vv = vec(host_interior(v)); ref = (α * M + β * K) * vv
    @test vec(host_interior(Av))[vec(free)] ≈ ref[vec(free)] rtol = 1e-12
    @test all(vv[.!vec(free)] .== 0)
    # mass alone (apply_mass!) and the stiffness part of the right-hand side
    mv = Field(:mv, sp); DiffusionSolver.apply_mass!(mv, v, 1.0, ctx)
    @test vec(host_interior(mv))[vec(free)] ≈ (M*vv)[vec(free)] rtol = 1e-12
    Fv = Field(:Fv, sp); fill!(Fv.data, 0); rhs!(Fv, Diffusion(κ), v, ctx, 0.0)
    @test vec(host_interior(Fv))[vec(free)] ≈ -(K*vv)[vec(free)] rtol = 1e-12
end

@testset "Q1 Galerkin advection operator matches independent assembly" begin
    # The advection term's rhs! adds −C u; compare against an independently assembled C on
    # the free (non-Dirichlet) nodes, exactly as the diffusion stiffness check above.
    # --- 1D ---
    let N = 9, a = 1.3
        C = assemble_q1_adv_1d(N, a)
        sp = Q1Space(unit_grid(1, N))
        bcs = BoundaryConditions((Dirichlet(0.0), Dirichlet(0.0)))
        ctx = TermContext(sp, bcs, Dict{Symbol,Any}())
        v = Field(:v, sp); Fv = Field(:Fv, sp)
        interior(v) .= randn(N + 1)
        fill!(Fv.data, 0); rhs!(Fv, Advection((a,), Galerkin()), v, ctx, 0.0)
        vv = vec(host_interior(v))
        free = [!(i == 0 || i == N) for i in 0:N]
        @test vec(host_interior(Fv))[free] ≈ (-(C * vv))[free] rtol = 1e-12
    end
    # --- 2D ---
    let N = 7, avel = (0.9, -1.4)
        C = assemble_q1_adv_2d(N, avel)
        sp = Q1Space(unit_grid(2, N))
        bcs = BoundaryConditions((Dirichlet(0.0), Dirichlet(0.0)), (Dirichlet(0.0), Dirichlet(0.0)))
        ctx = TermContext(sp, bcs, Dict{Symbol,Any}())
        v = Field(:v, sp); Fv = Field(:Fv, sp)
        interior(v) .= randn(N + 1, N + 1)
        fill!(Fv.data, 0); rhs!(Fv, Advection(avel, Galerkin()), v, ctx, 0.0)
        vv = vec(host_interior(v))
        free = vec([!(i == 0 || i == N || j == 0 || j == N) for i in 0:N, j in 0:N])
        @test vec(host_interior(Fv))[free] ≈ (-(C * vv))[free] rtol = 1e-12
    end
end

@testset "Q1 Galerkin advection: HW2 Pe=20 Galerkin oscillation (vs FEniCSx reference)" begin
    # Steady 1D advection-diffusion  a u_x = κ u_xx,  a=1, κ=0.05 (global Péclet 20),
    # u(0)=0, u(1)=10 — MECE E6106 HW2 Problem 2. Unstabilised Galerkin oscillates when the
    # cell Péclet Pe^h = a h/κ > 2; SUPG (next) cures it. Solved with GMRES (non-symmetric).
    a = 1.0; κ = 0.05
    uexact(x) = 10 * (exp(20x) - 1) / (exp(20) - 1)
    function solve_hw2(N)
        sp = Q1Space(unit_grid(1, N))
        u = Field(:u, sp)
        bcs = BoundaryConditions((Dirichlet(0.0), Dirichlet(10.0)))
        terms = (Diffusion(κ), Advection((a,), Galerkin(); implicit=true))
        solve_steady!(MultiPhysicsProblem(FieldProblem(u, bcs, terms;
                                                       linsolver=GMRES(rtol=1e-12, restart=60))))
        return host_interior(u)
    end
    # Coarse grid, cell Péclet 4 > 2: Galerkin oscillates and undershoots below 0.
    uc = solve_hw2(5)
    @test count(diff(uc) .< -1e-9) ≥ 1                 # non-monotone (oscillation)
    @test minimum(uc) ≈ -3.2787 atol = 1e-3            # matches the HW2 FEniCSx/JAX value exactly
    # Fine grid, cell Péclet 0.5 < 2: monotone and converging to the exact solution.
    N = 40; uf = solve_hw2(N); xs = range(0, 1; length=N + 1)
    @test count(diff(uf) .< -1e-9) == 0                # monotone, no spurious wiggles
    @test minimum(uf) ≥ -1e-8
    @test maximum(abs.(uf .- uexact.(xs))) < 0.1       # 2nd-order Galerkin, converging
end

@testset "Q1 SUPG stabilised operator matches independent (C+S) assembly" begin
    # rhs! of the SUPG advection adds −(C+S) u; compare against independently assembled C and S
    # (with the code's own τ) on the free nodes.
    let N = 9, a = 1.3, κ = 0.07
        τ = DiffusionSolver.q1_supg_tau((a,), (1 / N,), κ)
        A = assemble_q1_adv_1d(N, a) + assemble_q1_supg_1d(N, a, τ)
        sp = Q1Space(unit_grid(1, N))
        ctx = TermContext(sp, BoundaryConditions((Dirichlet(0.0), Dirichlet(0.0))), Dict{Symbol,Any}())
        v = Field(:v, sp); Fv = Field(:Fv, sp); interior(v) .= randn(N + 1)
        fill!(Fv.data, 0); rhs!(Fv, Advection((a,), SUPG(κ)), v, ctx, 0.0)
        vv = vec(host_interior(v)); free = [!(i == 0 || i == N) for i in 0:N]
        @test vec(host_interior(Fv))[free] ≈ (-(A * vv))[free] rtol = 1e-12
    end
    let N = 7, avel = (0.9, -1.4), κ = 0.1
        τ = DiffusionSolver.q1_supg_tau(avel, (1 / N, 1 / N), κ)
        A = assemble_q1_adv_2d(N, avel) + assemble_q1_supg_2d(N, avel, τ)
        sp = Q1Space(unit_grid(2, N))
        ctx = TermContext(sp, BoundaryConditions((Dirichlet(0.0), Dirichlet(0.0)),
                                                 (Dirichlet(0.0), Dirichlet(0.0))), Dict{Symbol,Any}())
        v = Field(:v, sp); Fv = Field(:Fv, sp); interior(v) .= randn(N + 1, N + 1)
        fill!(Fv.data, 0); rhs!(Fv, Advection(avel, SUPG(κ)), v, ctx, 0.0)
        vv = vec(host_interior(v)); free = vec([!(i == 0 || i == N || j == 0 || j == N) for i in 0:N, j in 0:N])
        @test vec(host_interior(Fv))[free] ≈ (-(A * vv))[free] rtol = 1e-12
    end
end

@testset "Q1 SUPG: nodal exactness at Pe=20 (HW2) — cures the Galerkin oscillation" begin
    # Optimal τ makes 1D linear SUPG nodally exact at ANY mesh, including the coarse grids where
    # unstabilised Galerkin oscillates (cf. the test above: min u = −3.28, error 3.46 at N=5).
    a = 1.0; κ = 0.05
    uexact(x) = 10 * (exp(20x) - 1) / (exp(20) - 1)
    function solve_supg(N)
        sp = Q1Space(unit_grid(1, N))
        u = Field(:u, sp)
        bcs = BoundaryConditions((Dirichlet(0.0), Dirichlet(10.0)))
        terms = (Diffusion(κ), Advection((a,), SUPG(κ); implicit=true))
        solve_steady!(MultiPhysicsProblem(FieldProblem(u, bcs, terms;
                                                       linsolver=GMRES(rtol=1e-13, restart=60))))
        return host_interior(u)
    end
    for N in (5, 10, 40)
        u = solve_supg(N); xs = range(0, 1; length=N + 1)
        @test maximum(abs.(u .- uexact.(xs))) < 1e-10      # nodally exact at every resolution
        @test minimum(u) ≥ -1e-10                           # monotone: no undershoot
    end
end

@testset "Q1 SUPG steady 2D MMS: second-order convergence (advection-diffusion)" begin
    # Manufactured u = sin(πx)sin(πy) on the unit square, a·∇u − κΔu = f with the matching f.
    # SUPG with the consistency source load keeps full 2nd order in the diffusion-resolved
    # regime (Pe^h < 2); without the load it would lose order (verified separately). This is
    # also the "different geometry" step: 1D line → 2D square, triangle-P1 (FEniCS) → quad-Q1.
    a = (1.0, 0.5); κ = 0.1                                 # global Péclet ≈ 11
    uex = x -> sinpi(x[1]) * sinpi(x[2])
    adg = x -> a[1] * π * cospi(x[1]) * sinpi(x[2]) + a[2] * π * sinpi(x[1]) * cospi(x[2])
    f = x -> adg(x) + 2κ * π^2 * uex(x)
    Ns = (16, 32, 64)
    errs = Float64[]
    for N in Ns
        sp = Q1Space(unit_grid(2, N)); u = Field(:u, sp)
        terms = (Diffusion(κ), Advection(a, SUPG(κ; source=(x, t) -> f(x)); implicit=true),
                 Source((x, t) -> f(x)))
        solve_steady!(MultiPhysicsProblem(FieldProblem(u, uniform_bcs(2, Dirichlet(0.0)), terms;
                                                       linsolver=GMRES(rtol=1e-12, restart=60))))
        push!(errs, error_norms(u, uex).L2)
    end
    report("Q1 SUPG 2D MMS (a=$a, κ=$κ)", Ns, errs)
    @test minimum(orders(errs)) > 1.9
end

@testset "Q1 operator symmetry and diagonal ($(D)D, mass=$mass)" for D in (2, 3), mass in (:consistent, :lumped)
    sp = Q1Space(unit_grid(D, D == 2 ? 6 : 4); mass=mass)
    bcs = BoundaryConditions(((d == 1 ? (Dirichlet(0.0), Neumann(0.0)) : (Neumann(0.0), Dirichlet(0.0))) for d in 1:D)...)
    terms = (Diffusion(x -> 1 + x[1] + 2x[D]^2, sp), LinearReaction(0.3))
    ctx = TermContext(sp, bcs, Dict{Symbol,Any}())
    A = DiffusionSolver.ImplicitOperator(terms, ctx, 1.0, 0.7, Field(:tmp, sp))
    v = Field(:v, sp); w = Field(:w, sp); Av = Field(:Av, sp); Aw = Field(:Aw, sp)
    interior(v) .= randn(size(interior(v))); interior(w) .= randn(size(interior(w)))
    DiffusionSolver.apply!(Av, A, v); DiffusionSolver.apply!(Aw, A, w)   # both restricted to free nodes
    @test dot_interior(w, Av) ≈ dot_interior(v, Aw) rtol = 1e-12
    @test dot_interior(v, Av) > 0
    dg = Field(:dg, sp); DiffusionSolver.diagonal!(dg, A)
    e = Field(:e, sp); Ae = Field(:Ae, sp)
    for I in interior_indices(sp)[1:5:end]
        fill!(e.data, 0); e.data[I] = 1
        DiffusionSolver.apply!(Ae, A, e)
        if e.data[I] == 0                   # Dirichlet node: apply! zeroed it; identity row in the preconditioner
            @test dg.data[I] == 1
        else
            @test Ae.data[I] ≈ dg.data[I]
        end
    end
end

@testset "Q1 arithmetic element entries match the reference tables" begin
    for D in (2, 3)
        h = D == 2 ? (0.3, 0.7) : (0.3, 0.7, 0.45)
        Ke, Me = DiffusionSolver.q1_reference(h)
        NC = 1 << D
        for a in 0:NC-1, b in 0:NC-1
            K, M = DiffusionSolver.q1_entries(a, b, h)
            @test K ≈ Ke[a*NC+b+1] rtol = 1e-14
            @test M ≈ Me[a*NC+b+1] rtol = 1e-14
        end
    end
end

@testset "Q1 GPU stencil kernel path (forced on CPU) matches CPU loop" begin
    for (D, N) in ((2, 9), (3, 6)), lumped in (false, true)
        sp = Q1Space(unit_grid(D, N); mass=lumped ? :lumped : :consistent)
        q = DiffusionSolver.q1_data(sp)
        v = set!(Field(:v, sp), x -> sin(3x[1]) + x[D]^2)
        a = Field(:a, sp); b = Field(:b, sp)
        interior(a) .= 0.5; interior(b) .= 0.5
        KA = DiffusionSolver.KernelAbstractions
        args = (a.data, v.data, 1.3, q, 0.7, 0.2, true)
        DiffusionSolver.q1_stencil_launch!(compute_backend(sp), args...)                     # CPU loop
        invoke(DiffusionSolver.q1_stencil_launch!, Tuple{KA.Backend,map(typeof, args)...},
               compute_backend(sp), b.data, args[2:end]...)                                    # KA kernel
        @test host_interior(a) ≈ host_interior(b) rtol = 1e-13
    end
end

@testset "Q1 steady MMS convergence" begin
    println("\nQ1 Galerkin, steady MMS (expect order 2):")
    u2(x) = sin(π * x[1]) * sin(π * x[2])
    Ns = (16, 32, 64, 128)
    e = q1_steady_errors(2, Ns, u2, x -> 2π² * u2(x), uniform_bcs(2, Dirichlet(0.0)))
    report("2D Dirichlet, κ = 1", Ns, e)
    @test all(o -> isapprox(o, 2; atol=0.1), orders(e))
    @test e[end] < 3e-5                       # same accuracy class as finite volume (2.5e-5)

    el = q1_steady_errors(2, Ns, u2, x -> 2π² * u2(x), uniform_bcs(2, Dirichlet(0.0)); mass=:lumped)
    report("2D Dirichlet, κ = 1, lumped load", Ns, el)
    @test all(o -> isapprox(o, 2; atol=0.1), orders(el))

    u3(x) = sin(π * x[1]) * sin(π * x[2]) * sin(π * x[3])
    Ns3 = (8, 16, 32)
    e = q1_steady_errors(3, Ns3, u3, x -> 3π² * u3(x), uniform_bcs(3, Dirichlet(0.0)))
    report("3D Dirichlet, κ = 1", Ns3, e)
    @test all(o -> isapprox(o, 2; atol=0.15), orders(e))

    κf(x) = 1 + x[1] / 2
    fκ(x) = 2κf(x) * π² * u2(x) - π / 2 * cos(π * x[1]) * sin(π * x[2])
    e = q1_steady_errors(2, Ns, u2, fκ, uniform_bcs(2, Dirichlet(0.0)); κ=κf)
    report("2D Dirichlet, κ = 1 + x/2 (element-wise)", Ns, e)
    @test all(o -> isapprox(o, 2; atol=0.1), orders(e))

    un(x) = exp(x[1]) * sin(π * x[2])
    bcsN = BoundaryConditions((Neumann((x, t) -> -sin(π * x[2])), Neumann((x, t) -> exp(1) * sin(π * x[2]))),
                              (Dirichlet(0.0), Dirichlet(0.0)))
    e = q1_steady_errors(2, Ns, un, x -> (π² - 1) * un(x), bcsN)
    report("2D inhomogeneous Neumann (natural BC)", Ns, e)
    @test all(o -> isapprox(o, 2; atol=0.15), orders(e))

    kr = 4.0
    ud(x) = cos(π * x[1]) * exp(x[2])
    e = q1_steady_errors(2, Ns, ud, x -> (π² - 1 + kr) * ud(x), uniform_bcs(2, Dirichlet((x, t) -> ud(x))); k=kr)
    report("2D inhomogeneous Dirichlet + reaction", Ns, e)
    @test all(o -> isapprox(o, 2; atol=0.1), orders(e))
end

q1_gaussian(D, κ, s0², t) = x -> (s0² / (s0² + 2κ * t))^(D / 2) * exp(-sum(abs2, x) / (2 * (s0² + 2κ * t)))

function q1_gaussian_run(D, N, nsteps, method; mass=:consistent, κ=0.1, s0²=0.05, tf=0.5)
    g = CartesianGrid(ntuple(_ -> N, D), ntuple(_ -> -1.0, D), ntuple(_ -> 1.0, D))
    sp = Q1Space(g; mass=mass)
    u = Field(:u, sp)
    set!(u, q1_gaussian(D, κ, s0², 0.0))
    bcs = uniform_bcs(D, Dirichlet((x, t) -> q1_gaussian(D, κ, s0², t)(x)))
    fp = FieldProblem(u, bcs, (Diffusion(κ),); linsolver=CG(rtol=1e-13))
    run!(MultiPhysicsProblem(fp; integrator=method), tf, tf / nsteps)
    return u, error_norms(u, q1_gaussian(D, κ, s0², tf)).L2, fp
end

@testset "Q1 transient: Gaussian heat kernel" begin
    println("\nQ1 Gaussian, Crank–Nicolson with Δt ∝ h (expect order 2):")
    Ns = (16, 32, 64, 128)
    for mass in (:consistent, :lumped)
        e = [q1_gaussian_run(2, N, N ÷ 2, CrankNicolson(); mass=mass)[2] for N in Ns]
        report("2D, $mass mass", Ns, e)
        @test all(o -> isapprox(o, 2; atol=0.15), orders(e))
    end
    Ns3 = (8, 16, 32)
    e = [q1_gaussian_run(3, N, N ÷ 2, CrankNicolson())[2] for N in Ns3]
    report("3D, consistent mass", Ns3, e)
    @test all(o -> isapprox(o, 2; atol=0.3), orders(e))

    # temporal order on a fixed grid
    for (method, expected) in ((BackwardEuler(), 1), (CrankNicolson(), 2))
        sols = [q1_gaussian_run(2, 64, n, method; tf=0.4)[1] for n in (10, 20, 40, 80)]
        diffs = [sqrt(sum(abs2, host_interior(sols[i]) .- host_interior(sols[i+1]))) for i in 1:3]
        @test all(x -> isapprox(x, expected; atol=0.1), orders(diffs))
    end
end

@testset "Q1 explicit forward Euler with lumped mass" begin
    N = 32; κ = 0.1; h = 2 / N
    dt = 0.2 * h^2 / κ
    nsteps = ceil(Int, 0.1 / dt)
    _, err_fe, fp = q1_gaussian_run(2, N, nsteps, ForwardEuler(); mass=:lumped, tf=0.1)
    _, err_cn, _ = q1_gaussian_run(2, N, nsteps, CrankNicolson(); mass=:lumped, tf=0.1)
    @test err_fe < 2err_cn
    @test fp.last_stats.iterations <= 1        # lumped M is diagonal: Jacobi-CG solves it in one step
end

@testset "Q1 conservation with zero-flux boundaries" begin
    for D in (2, 3), mass in (:consistent, :lumped)
        sp = Q1Space(unit_grid(D, 12); mass=mass)
        u = set!(Field(:u, sp), x -> exp(-20 * sum(abs2, x .- 0.3)))
        mass0 = integrate(u)
        mp = MultiPhysicsProblem(FieldProblem(u, uniform_bcs(D, Neumann(0.0)),
                                              (Diffusion(x -> 1 + x[1], sp),); linsolver=CG(rtol=1e-13));
                                 integrator=CrankNicolson())
        run!(mp, 0.1, 0.01)
        @test integrate(u) ≈ mass0 rtol = 1e-10
    end
end

@testset "Q1 partitioned coupling" begin
    c = 3.0
    uex(x) = sin(π * x[1]) * sin(π * x[2])
    vex(x) = sin(2π * x[1]) * sin(π * x[2])
    fv(x) = 5π² * vex(x) - c * uex(x)
    errs = Float64[]
    for N in (16, 32, 64)
        sp = Q1Space(unit_grid(2, N))
        u = Field(:u, sp); v = Field(:v, sp)
        bc = uniform_bcs(2, Dirichlet(0.0))
        pu = FieldProblem(u, bc, (Diffusion(1.0), Source((x, t) -> 2π² * uex(x))); linsolver=CG(rtol=1e-12))
        pv = FieldProblem(v, bc, (Diffusion(1.0), Source((x, t) -> fv(x)),
                                  FieldCoupling((x, t, uval) -> c * uval, :u)); linsolver=CG(rtol=1e-12))
        solve_steady!(MultiPhysicsProblem(pu, pv))
        push!(errs, error_norms(v, vex).L2)
    end
    @test all(o -> isapprox(o, 2; atol=0.1), orders(errs))
end

@testset "Q1 VTK point data" begin
    sp = Q1Space(unit_grid(2, 4))
    u = set!(Field(:u, sp), x -> x[1])
    lines = readlines(write_vtk(joinpath(mktempdir(), "q1.vtk"), u))
    @test lines[5] == "DIMENSIONS 5 5 1"
    @test lines[8] == "POINT_DATA 25"
    @test length(lines) == 10 + 25
end

@testset "CG atol: same meaning for FV and Q1, independent of the mesh" begin
    # Solve (M − βL) x = M u₀ to atol only (rtol = 0). Measured as an L2 density
    # (FV: √V |r|₂, Q1 weak form: |r|₂ / √V), the true final residual must be ≤ atol and
    # not far below it. Before atol was scaled, Q1 stopped at |r|₂ ≤ atol, i.e. an L2
    # residual of atol/√V (64× atol at N = 64).
    τ = 1e-6
    for disc in (:fv, :q1), N in (32, 64), prec in (nothing, Multigrid())
        disc === :q1 && prec !== nothing && continue       # multigrid: FV only so far
        g = unit_grid(2, N)
        dc = disc === :q1 ? Q1Space(g) : SerialDecomposition(g)
        ctx = TermContext(dc, uniform_bcs(2, Dirichlet(0.0)), Dict{Symbol,Any}())
        A = DiffusionSolver.ImplicitOperator((Diffusion(1.0),), ctx, 1.0, 0.01, Field(:tmp, dc))
        # not an eigenvector of the discrete operators (sin(πx)sin(πy) is: CG would solve it exactly in one step)
        u0 = set!(Field(:u0, dc), x -> exp(2x[1]) * x[2] * (1 - x[2]) + x[1]^3)
        b = Field(:b, dc)
        DiffusionSolver.apply_mass!(b, u0, 1.0, ctx)
        DiffusionSolver.constrain_residual!(b, ctx)
        x = Field(:x, dc)
        s = CG(rtol=0.0, atol=τ, check_every=1, preconditioner=prec)
        st = DiffusionSolver.solve!(x, A, b, s, DiffusionSolver.workspace(s, x))
        Ax = Field(:Ax, dc); DiffusionSolver.apply!(Ax, A, x)
        r = Field(:r, dc); interior(r) .= interior(b) .- interior(Ax)
        DiffusionSolver.constrain_residual!(r, ctx)
        V = cell_volume(g)
        rL2 = disc === :q1 ? norm_interior(r) / sqrt(V) : norm_interior(r) * sqrt(V)
        @test st.converged
        @test st.iterations > 0
        @test rL2 <= τ * (1 + 1e-6)
        @test rL2 >= τ / 1000                             # stopped at atol, not oversolved
    end
end

end

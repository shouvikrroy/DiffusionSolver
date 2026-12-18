using Test
using DiffusionSolver
using Printf

const π² = π^2

unit_grid(D, N) = CartesianGrid(ntuple(_ -> N, D), ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D))
orders(errs) = [log2(errs[i] / errs[i+1]) for i in 1:length(errs)-1]

function report(name, Ns, errs)
    o = orders(errs)
    println("  ", name)
    for (i, N) in enumerate(Ns)
        @printf("    N = %4d   L2 error = %.3e   %s\n", N, errs[i], i > 1 ? @sprintf("order = %.2f", o[i-1]) : "")
    end
end

"Steady MMS: -∇·(κ∇u) + k u = f with exact solution uex."
function steady_errors(D, Ns, uex, f, bcs; κ=1.0, k=0.0)
    errs = Float64[]
    for N in Ns
        dc = SerialDecomposition(unit_grid(D, N))
        u = Field(:u, dc)
        diff = κ isa Function ? Diffusion(κ, dc) : Diffusion(κ)
        terms = k == 0 ? (diff, Source((x, t) -> f(x))) : (diff, LinearReaction(k), Source((x, t) -> f(x)))
        mp = MultiPhysicsProblem(FieldProblem(u, bcs, terms; linsolver=CG(rtol=1e-12)))
        solve_steady!(mp)
        push!(errs, error_norms(u, uex).L2)
    end
    return errs
end

@testset "DiffusionSolver" begin

@testset "grid and decomposition contract" begin
    g = CartesianGrid((4, 8), (0, -1), (2, 1))
    dc = SerialDecomposition(g)
    @test g.h == (0.5, 0.25)
    @test DiffusionSolver.array_size(dc) == (6, 10)
    @test size(interior_indices(dc)) == (4, 8)
    @test cell_center(dc, first(interior_indices(dc))) == (0.25, -0.875)
    @test cell_center(dc, last(interior_indices(dc))) == (1.75, 0.875)
    @test all(is_physical_boundary(dc, d, s) for d in 1:2, s in 1:2)
    @test global_offset(dc) == (0, 0) && nranks(dc) == 1 && is_root(dc)
    @test_throws ArgumentError SerialDecomposition(g; ghost_width=0)
end

@testset "slab_partition covers the index box exactly (threaded CPU work split)" begin
    sp = DiffusionSolver.slab_partition
    # Offset ranges are the regression case: the threaded reduction and Q1 stencil used to
    # split axes(R), which Base renumbers to a 1-based OneTo. That shifted every piece off the
    # real cells and dropped the last node/cell per direction, but only once ntask > 1 — so the
    # serial tests stayed green while multithreaded runs returned wrong (non-finite) results.
    for rngs in ((3:41, 3:41), (2:10, 2:10, 2:7), (1:5,), (4:4, 2:9), (2:2, 2:2))
        full = vec(collect(CartesianIndices(rngs)))
        for ntask in 1:10
            pieces = collect(sp(rngs, ntask))
            idx = reduce(vcat, (vec(collect(p)) for p in pieces))
            @test sort(idx) == sort(full)          # exact coverage, no drops, no duplicates
            @test length(pieces) <= max(ntask, 1)  # at most one piece per task
        end
    end
end

@testset "operator symmetry (required by CG)" begin
    for D in (2, 3)
        dc = SerialDecomposition(unit_grid(D, 6))
        bcs = BoundaryConditions(((d == 1 ? (Dirichlet(0.0), Neumann(0.0)) : (Neumann(0.0), Dirichlet(0.0))) for d in 1:D)...)
        terms = (Diffusion(x -> 1 + x[1] + 2x[D]^2, dc), LinearReaction(0.3))
        ctx = TermContext(dc, bcs, Dict{Symbol,Any}())
        A = DiffusionSolver.ImplicitOperator(terms, ctx, 1.0, 0.7, Field(:tmp, dc))
        v = Field(:v, dc); w = Field(:w, dc); Av = Field(:Av, dc); Aw = Field(:Aw, dc)
        interior(v) .= randn(size(interior(v)))
        interior(w) .= randn(size(interior(w)))
        DiffusionSolver.apply!(Av, A, v)
        DiffusionSolver.apply!(Aw, A, w)
        @test dot_interior(w, Av) ≈ dot_interior(v, Aw) rtol = 1e-12
        @test dot_interior(v, Av) > 0
        # matrix-free diagonal agrees with probing the operator with unit vectors
        dg = Field(:dg, dc); DiffusionSolver.diagonal!(dg, A)
        e = Field(:e, dc); Ae = Field(:Ae, dc)
        for I in interior_indices(dc)[1:7:end]
            fill!(e.data, 0); e.data[I] = 1
            DiffusionSolver.apply!(Ae, A, e)
            @test Ae.data[I] ≈ dg.data[I]
        end
    end
end

@testset "steady MMS spatial convergence" begin
    println("\nSteady MMS (expect order 2):")

    u2(x) = sin(π * x[1]) * sin(π * x[2])
    Ns = (16, 32, 64, 128)
    e = steady_errors(2, Ns, u2, x -> 2π² * u2(x), uniform_bcs(2, Dirichlet(0.0)))
    report("2D Dirichlet, κ = 1", Ns, e)
    @test all(o -> isapprox(o, 2; atol=0.1), orders(e))

    u3(x) = sin(π * x[1]) * sin(π * x[2]) * sin(π * x[3])
    Ns3 = (8, 16, 32)
    e = steady_errors(3, Ns3, u3, x -> 3π² * u3(x), uniform_bcs(3, Dirichlet(0.0)))
    report("3D Dirichlet, κ = 1", Ns3, e)
    @test all(o -> isapprox(o, 2; atol=0.15), orders(e))

    # variable conductivity κ = 1 + x/2:  f = 2κπ² u - (π/2) cos(πx) sin(πy)
    κf(x) = 1 + x[1] / 2
    fκ(x) = 2κf(x) * π² * u2(x) - π / 2 * cos(π * x[1]) * sin(π * x[2])
    e = steady_errors(2, Ns, u2, fκ, uniform_bcs(2, Dirichlet(0.0)); κ=κf)
    report("2D Dirichlet, κ = 1 + x/2", Ns, e)
    @test all(o -> isapprox(o, 2; atol=0.1), orders(e))

    # inhomogeneous Neumann on x faces: u = e^x sin(πy), f = (π² - 1) u
    un(x) = exp(x[1]) * sin(π * x[2])
    bcsN = BoundaryConditions((Neumann((x, t) -> -sin(π * x[2])), Neumann((x, t) -> exp(1) * sin(π * x[2]))),
                              (Dirichlet(0.0), Dirichlet(0.0)))
    e = steady_errors(2, Ns, un, x -> (π² - 1) * un(x), bcsN)
    report("2D mixed Neumann/Dirichlet", Ns, e)
    @test all(o -> isapprox(o, 2; atol=0.1), orders(e))

    # inhomogeneous Dirichlet + reaction: u = cos(πx) e^y, -Δu + k u = (π² - 1 + k) u
    k = 4.0
    ud(x) = cos(π * x[1]) * exp(x[2])
    e = steady_errors(2, Ns, ud, x -> (π² - 1 + k) * ud(x), uniform_bcs(2, Dirichlet((x, t) -> ud(x))); k=k)
    report("2D inhomogeneous Dirichlet + reaction", Ns, e)
    @test all(o -> isapprox(o, 2; atol=0.1), orders(e))
end

# Free-space heat kernel: exact for u_t = κΔu in D dimensions
gaussian(D, κ, s0², t) = x -> (s0² / (s0² + 2κ * t))^(D / 2) * exp(-sum(abs2, x) / (2 * (s0² + 2κ * t)))

function gaussian_run(D, N, nsteps, method; κ=0.1, s0²=0.05, tf=0.5)
    g = CartesianGrid(ntuple(_ -> N, D), ntuple(_ -> -1.0, D), ntuple(_ -> 1.0, D))
    dc = SerialDecomposition(g)
    u = Field(:u, dc)
    set!(u, gaussian(D, κ, s0², 0.0))
    bcs = uniform_bcs(D, Dirichlet((x, t) -> gaussian(D, κ, s0², t)(x)))
    mp = MultiPhysicsProblem(FieldProblem(u, bcs, (Diffusion(κ),); linsolver=CG(rtol=1e-13));
                             integrator=method)
    run!(mp, tf, tf / nsteps)
    return u, error_norms(u, gaussian(D, κ, s0², tf)).L2
end

@testset "transient: Gaussian heat kernel vs exact" begin
    println("\nGaussian, Crank–Nicolson with Δt ∝ h (expect order 2):")
    Ns = (16, 32, 64, 128)
    e = [gaussian_run(2, N, N ÷ 2, CrankNicolson())[2] for N in Ns]
    report("2D", Ns, e)
    @test all(o -> isapprox(o, 2; atol=0.15), orders(e))

    Ns3 = (8, 16, 32)
    e = [gaussian_run(3, N, N ÷ 2, CrankNicolson())[2] for N in Ns3]
    report("3D", Ns3, e)
    @test all(o -> isapprox(o, 2; atol=0.25), orders(e))
end

@testset "temporal order of the θ-method" begin
    # self-convergence on a fixed grid isolates the time error:
    # |u_Δt - u_Δt/2| should drop by 2 (BE) or 4 (CN) per halving
    println("\nTemporal self-convergence on a fixed 64² grid:")
    for (method, expected) in ((BackwardEuler(), 1), (CrankNicolson(), 2))
        sols = [gaussian_run(2, 64, n, method; tf=0.4)[1] for n in (10, 20, 40, 80)]
        diffs = [sqrt(sum(abs2, interior(sols[i]) .- interior(sols[i+1]))) for i in 1:3]
        o = orders(diffs)
        @printf("  θ = %.1f   observed orders: %s\n", method.θ, join((@sprintf("%.2f", x) for x in o), ", "))
        @test all(x -> isapprox(x, expected; atol=0.1), o)
    end
end

@testset "forward Euler: stable below limit, warns above" begin
    N = 32
    h = 2 / N
    κ = 0.1
    dt_lim = 1 / (2κ * 2 / h^2)
    nsteps = ceil(Int, 0.1 / (0.9dt_lim))
    _, err_fe = gaussian_run(2, N, nsteps, ForwardEuler(); tf=0.1)
    _, err_cn = gaussian_run(2, N, nsteps, CrankNicolson(); tf=0.1)
    @test err_fe < 2err_cn   # both dominated by the same spatial error

    dc = SerialDecomposition(CartesianGrid((N, N), (-1, -1), (1, 1)))
    u = Field(:u, dc)
    mp = MultiPhysicsProblem(FieldProblem(u, uniform_bcs(2, Dirichlet(0.0)), (Diffusion(κ),));
                             integrator=ForwardEuler())
    @test_logs (:warn, r"stability limit") step!(mp, 2dt_lim)
end

@testset "conservation with zero-flux boundaries" begin
    for D in (2, 3)
        dc = SerialDecomposition(unit_grid(D, 16))
        u = Field(:u, dc)
        set!(u, x -> exp(-20 * sum(abs2, x .- 0.3)))
        mass0 = integrate(u)
        mp = MultiPhysicsProblem(FieldProblem(u, uniform_bcs(D, Neumann(0.0)),
                                              (Diffusion(x -> 1 + x[1], dc),); linsolver=CG(rtol=1e-13));
                                 integrator=CrankNicolson())
        run!(mp, 0.1, 0.01)
        @test integrate(u) ≈ mass0 rtol = 1e-10
    end
end

@testset "partitioned multiphysics coupling" begin
    # u: -Δu = 2π² u_ex,     v: -Δv = f_v + c u   (v driven by u through FieldCoupling)
    c = 3.0
    uex(x) = sin(π * x[1]) * sin(π * x[2])
    vex(x) = sin(2π * x[1]) * sin(π * x[2])
    fv(x) = 5π² * vex(x) - c * uex(x)
    println("\nCoupled steady MMS, error in v (expect order 2):")
    Ns = (16, 32, 64)
    errs = Float64[]
    for N in Ns
        dc = SerialDecomposition(unit_grid(2, N))
        u = Field(:u, dc); v = Field(:v, dc)
        bc = uniform_bcs(2, Dirichlet(0.0))
        pu = FieldProblem(u, bc, (Diffusion(1.0), Source((x, t) -> 2π² * uex(x))); linsolver=CG(rtol=1e-12))
        pv = FieldProblem(v, bc, (Diffusion(1.0), Source((x, t) -> fv(x)),
                                  FieldCoupling((x, t, uval) -> c * uval, :u)); linsolver=CG(rtol=1e-12))
        mp = MultiPhysicsProblem(pu, pv)
        solve_steady!(mp)
        push!(errs, error_norms(v, vex).L2)
    end
    report("2D", Ns, errs)
    @test all(o -> isapprox(o, 2; atol=0.1), orders(errs))

    # two-way transient coupling: sub-iterations converge and approach the monolithic answer
    function two_way(iters, Δt)
        dc = SerialDecomposition(unit_grid(2, 24))
        a = Field(:a, dc); b = Field(:b, dc)
        set!(a, x -> sin(π * x[1]) * sin(π * x[2])); set!(b, 0.0)
        bc = uniform_bcs(2, Dirichlet(0.0))
        pa = FieldProblem(a, bc, (Diffusion(1.0), LinearReaction(1.0), FieldCoupling((x, t, bv) -> bv, :b)))
        pb = FieldProblem(b, bc, (Diffusion(1.0), LinearReaction(1.0), FieldCoupling((x, t, av) -> av, :a)))
        mp = MultiPhysicsProblem(pa, pb; coupling_iterations=iters, coupling_rtol=1e-12)
        run!(mp, 0.1, Δt)
        return a, b, mp
    end
    a1, b1, _ = two_way(1, 0.01)
    a50, b50, mp50 = two_way(50, 0.01)
    @test mp50.last_coupling_iterations < 50          # sub-iterations converged
    # symmetric system: total a + b obeys a decoupled equation (reaction and exchange cancel)
    @test integrate(a50) > integrate(b50) > 0
    println(@sprintf("  two-way coupling: lagged vs converged sub-iterations differ by %.2e (relative)",
                     DiffusionSolver.relative_change(b1, b50)))
end

@testset "device reductions" begin
    # cell counts that are not multiples of the workgroup size, 2D and 3D
    for (D, N) in ((2, 37), (3, 11), (2, 16))
        dc = SerialDecomposition(unit_grid(D, N))
        a = set!(Field(:a, dc), x -> sin(3x[1]) + x[D]^2)
        b = set!(Field(:b, dc), x -> cos(x[1] * x[D]))
        A = host_interior(a); B = host_interior(b)
        @test dot_interior(a, b) ≈ sum(A .* B) rtol = 1e-13
        @test integrate(a) ≈ sum(A) * cell_volume(global_grid(dc)) rtol = 1e-13
        @test DiffusionSolver.relative_change(a, b) ≈ sqrt(sum(abs2, A .- B) / sum(abs2, A)) rtol = 1e-12
        # force the GPU code path (grid-stride kernel + shared-memory tree) on the CPU backend
        KA = DiffusionSolver.KernelAbstractions
        s = invoke(DiffusionSolver.local_reduce2,
                   Tuple{KA.Backend,typeof(DiffusionSolver._dot_cell),typeof(dc),Type{Float64},
                         typeof(a.data),typeof(b.data)},
                   compute_backend(dc), DiffusionSolver._dot_cell, dc, Float64, a.data, b.data)
        @test s[1] ≈ sum(A .* B) rtol = 1e-13
    end
end

@testset "fused CG matches textbook PCG" begin
    # reference: unfused Jacobi-PCG on host vectors, operator applied through the same apply!
    dc = SerialDecomposition(unit_grid(2, 24))
    bcs = BoundaryConditions((Dirichlet(0.0), Neumann(0.0)), (Dirichlet(0.0), Dirichlet(0.0)))
    terms = (Diffusion(x -> 1 + x[1], dc), LinearReaction(0.5))
    ctx = TermContext(dc, bcs, Dict{Symbol,Any}())
    A = DiffusionSolver.ImplicitOperator(terms, ctx, 1.0, 0.01, Field(:tmp, dc))
    b = set!(Field(:b, dc), x -> exp(x[1]) * sin(π * x[2]))
    x = Field(:x, dc)
    stats = DiffusionSolver.solve!(x, A, b, CG(rtol=1e-12), DiffusionSolver.workspace(CG(), x))

    Ii = interior_indices(dc)
    tmpin = Field(:in, dc); tmpout = Field(:out, dc)
    function Aop(v)
        fill!(tmpin.data, 0); tmpin.data[Ii] .= v
        DiffusionSolver.apply!(tmpout, A, tmpin)
        return tmpout.data[Ii]
    end
    dg = Field(:dg, dc); DiffusionSolver.diagonal!(dg, A); Minv = 1 ./ dg.data[Ii]
    xr = zero(Minv); r = b.data[Ii] .- Aop(xr); z = Minv .* r; p = copy(z); rz = sum(r .* z)
    iters = 0
    for k in 1:1000
        Ap = Aop(p); α = rz / sum(p .* Ap)
        xr .+= α .* p; r .-= α .* Ap; iters = k
        sqrt(sum(abs2, r)) <= 1e-12 * sqrt(sum(abs2, b.data[Ii])) && break
        z = Minv .* r; rzn = sum(r .* z); p = z .+ (rzn / rz) .* p; rz = rzn
    end
    @test stats.converged
    @test stats.iterations == iters
    @test host_interior(x) ≈ xr rtol = 1e-10

    # periodic convergence checks (the GPU default): same reported iteration count,
    # a few extra iterations performed, solution at least as accurate
    for k in (3, 7, 10)
        xk = Field(:xk, dc)
        sk = CG(rtol=1e-12, check_every=k)
        st = DiffusionSolver.solve!(xk, A, b, sk, DiffusionSolver.workspace(sk, xk))
        @test st.converged
        @test st.iterations == iters
        @test st.iterations <= st.performed < st.iterations + k
        @test host_interior(xk) ≈ xr rtol = 1e-10
    end
end

@testset "device-resident reductions (GPU code path on CPU)" begin
    KA = DiffusionSolver.KernelAbstractions
    for (D, N) in ((2, 37), (3, 13))
        dc = SerialDecomposition(unit_grid(D, N))
        a = set!(Field(:a, dc), x -> sin(3x[1]) + x[D]^2)
        b = set!(Field(:b, dc), x -> cos(x[1] * x[D]))
        A = host_interior(a); B = host_interior(b)
        sc = zeros(Float64, DiffusionSolver.SC_NFIXED + 2)
        sc[DiffusionSolver.SC_RZ] = 3.0
        partials = DiffusionSolver.reduction_buffer(dc)
        args = (sc, DiffusionSolver.SC_PAP, DiffusionSolver.SC_SCRATCH, DiffusionSolver.AlphaPost(),
                DiffusionSolver._dot_cell, dc, partials, a.data, b.data)
        # force the kernel path (grid-stride reduction + on-device finalize + post step)
        invoke(DiffusionSolver._reduce2_into!, Tuple{KA.Backend,map(typeof, args)...},
               compute_backend(dc), args...)
        @test sc[DiffusionSolver.SC_PAP] ≈ sum(A .* B) rtol = 1e-13
        @test sc[DiffusionSolver.SC_ALPHA] ≈ 3.0 / sum(A .* B) rtol = 1e-13
    end
end

@testset "single precision" begin
    u2(x) = sin(π * x[1]) * sin(π * x[2])
    errs = Float64[]
    for N in (16, 32, 64)
        g = CartesianGrid((N, N), (0, 0), (1, 1); T=Float32)
        dc = SerialDecomposition(g)
        u = Field(:u, dc)
        @test eltype(u) == Float32
        mp = MultiPhysicsProblem(FieldProblem(u, uniform_bcs(2, Dirichlet(0.0)),
                                              (Diffusion(1.0f0), Source((x, t) -> 2π^2 * sin(π * x[1]) * sin(π * x[2])));
                                              linsolver=CG(rtol=1e-6)))
        solve_steady!(mp)
        push!(errs, error_norms(u, u2).L2)
    end
    @test all(o -> isapprox(o, 2; atol=0.15), orders(errs))
end

@testset "VTK output" begin
    dc = SerialDecomposition(unit_grid(2, 4))
    u = set!(Field(:u, dc), x -> x[1])
    file = write_vtk(joinpath(mktempdir(), "u.vtk"), u)
    lines = readlines(file)
    @test lines[5] == "DIMENSIONS 5 5 1"
    @test length(lines) == 10 + 16
end

include("advection_tests.jl")
include("gmres_tests.jl")
include("q1_tests.jl")
include("multigrid_tests.jl")

end

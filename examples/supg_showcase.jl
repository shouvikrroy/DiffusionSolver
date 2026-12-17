# Phase C presentation data: Galerkin vs SUPG for advection-dominated transport.
# Writes CSVs under results/phase_c/ for tools/plot_supg.py (figures).
# Run: julia --project=. examples/supg_showcase.jl
using DiffusionSolver

const OUT = joinpath(@__DIR__, "..", "results", "phase_c")

writecsv(path, header, cols) = open(path, "w") do io
    println(io, header)
    for r in 1:length(cols[1])
        println(io, join((string(c[r]) for c in cols), ","))
    end
end

# ---------------------------------------------------------------------------
# 1D "money plot": steady advection-diffusion at Pe = 20 (MECE E6106 HW2 P2).
#   a u_x = κ u_xx,  a=1, κ=0.05, u(0)=0, u(1)=10. Coarse mesh, cell Pe^h = 4 > 2.
# ---------------------------------------------------------------------------
function money_1d(N=8)
    a = 1.0; κ = 0.05
    uex(x) = 10 * (exp(20x) - 1) / (exp(20) - 1)
    solve(scheme) = begin
        sp = Q1Space(CartesianGrid((N,), (0.0,), (1.0,))); u = Field(:u, sp)
        bcs = BoundaryConditions((Dirichlet(0.0), Dirichlet(10.0)))
        terms = (Diffusion(κ), Advection((a,), scheme; implicit=true))
        solve_steady!(MultiPhysicsProblem(FieldProblem(u, bcs, terms;
                                          linsolver=GMRES(rtol=1e-13, restart=60))))
        host_interior(u)
    end
    xs = collect(range(0, 1; length=N + 1))
    writecsv(joinpath(OUT, "money1d.csv"), "x,galerkin,supg,exact",
             (xs, solve(Galerkin()), solve(SUPG(κ)), uex.(xs)))
    println("wrote money1d.csv (N=$N, Pe^h=$(a*(1/N)/κ))")
end

"Solve the 2D steady advection-diffusion field for a scheme and write a node CSV."
function field_2d(name, N, κ, a, bcs)
    solve(scheme) = begin
        sp = Q1Space(CartesianGrid((N, N), (0.0, 0.0), (1.0, 1.0))); u = Field(:u, sp)
        terms = (Diffusion(κ), Advection(a, scheme; implicit=true))
        solve_steady!(MultiPhysicsProblem(FieldProblem(u, bcs, terms;
                                          linsolver=GMRES(rtol=1e-9, restart=120, maxiter=80_000))))
        host_interior(u)
    end
    g = solve(Galerkin()); s = solve(SUPG(κ))
    xs = Float64[]; ys = Float64[]; gv = Float64[]; sv = Float64[]
    for j in 0:N, i in 0:N
        push!(xs, i / N); push!(ys, j / N); push!(gv, g[i+1, j+1]); push!(sv, s[i+1, j+1])
    end
    writecsv(joinpath(OUT, "$name.csv"), "x,y,galerkin,supg", (xs, ys, gv, sv))
    println("wrote $name.csv (N=$N, κ=$κ)  Galerkin [$(round(minimum(g),digits=3)),$(round(maximum(g),digits=3))]  ",
            "SUPG [$(round(minimum(s),digits=3)),$(round(maximum(s),digits=3))]")
end

# SUPG STRENGTH: streamwise boundary layer. Hot inflow (left+bottom = 1), cold Dirichlet
# outflow walls (right+top = 0) -> sharp layers at the outflow. Galerkin overshoots wildly
# (streamwise oscillation); SUPG controls it. a=(1,0.5), Pe^h ≈ 7.
boundary_layer_2d() = field_2d("boundary_layer2d", 40, 0.002, (1.0, 0.5),
    BoundaryConditions((Dirichlet(1.0), Dirichlet(0.0)), (Dirichlet(1.0), Dirichlet(0.0))))

# SUPG LIMITATION: crosswind internal layer. u=1 from the bottom, u=0 from the left; the
# jump at (0,0) advects along y=0.5x. SUPG (streamline-only) does NOT remove the crosswind
# wiggles here — motivating discontinuity-capturing. a=(1,0.5), small κ.
skew_2d() = field_2d("skew2d", 64, 0.0005, (1.0, 0.5),
    BoundaryConditions((Dirichlet(0.0), Neumann(0.0)), (Dirichlet(1.0), Neumann(0.0))))

# ---------------------------------------------------------------------------
# 2D MMS convergence: Galerkin vs SUPG, L2 error vs h.
# ---------------------------------------------------------------------------
function convergence_2d()
    a = (1.0, 0.5); κ = 0.1
    uex = x -> sinpi(x[1]) * sinpi(x[2])
    adg = x -> a[1] * π * cospi(x[1]) * sinpi(x[2]) + a[2] * π * sinpi(x[1]) * cospi(x[2])
    f = x -> adg(x) + 2κ * π^2 * uex(x)
    err(N, scheme) = begin
        sp = Q1Space(CartesianGrid((N, N), (0.0, 0.0), (1.0, 1.0))); u = Field(:u, sp)
        terms = (Diffusion(κ), Advection(a, scheme; implicit=true), Source((x, t) -> f(x)))
        solve_steady!(MultiPhysicsProblem(FieldProblem(u, uniform_bcs(2, Dirichlet(0.0)), terms;
                                          linsolver=GMRES(rtol=1e-12, restart=60))))
        error_norms(u, uex).L2
    end
    Ns = (8, 16, 32, 64, 128)
    eg = [err(N, Galerkin()) for N in Ns]
    es = [err(N, SUPG(κ; source=(x, t) -> f(x))) for N in Ns]
    writecsv(joinpath(OUT, "convergence.csv"), "N,h,galerkin,supg",
             (collect(Ns), [1 / N for N in Ns], eg, es))
    println("wrote convergence.csv")
end

mkpath(OUT)
money_1d()
boundary_layer_2d()
skew_2d()
convergence_2d()
println("done -> $OUT")

# Same coupled problem as benchmark/gpu_check.jl solve_case, CPU only, logging every CG solve of v.
using DiffusionSolver, Printf
function run(disc, D, N; atol=1e-14)
    g = CartesianGrid(ntuple(_ -> N, D), ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D))
    dc = disc === :q1 ? Q1Space(g) : SerialDecomposition(g)
    u = Field(:u, dc); v = Field(:v, dc)
    set!(u, x -> sin(π * x[1]) * sin(π * x[2]))
    bc_u = BoundaryConditions(((Dirichlet(0.0), Neumann((x, t) -> x[2])),
                               ntuple(_ -> (Dirichlet(0.0), Dirichlet(0.0)), D - 1)...)...)
    pu = FieldProblem(u, bc_u, (Diffusion(x -> 1 + x[1], dc), LinearReaction(0.5),
                                Source((x, t) -> exp(-t) * x[1])); linsolver=CG(rtol=1e-10, atol=atol, check_every=10))
    pv = FieldProblem(v, uniform_bcs(D, Dirichlet(0.0)), (Diffusion(0.5), FieldCoupling((x, t, uu) -> 2uu, :u));
                      linsolver=CG(rtol=1e-10, atol=atol, check_every=10))
    mp = MultiPhysicsProblem(pu, pv; integrator=CrankNicolson(), coupling_iterations=2)
    # step manually so we see the v solve of each coupling iteration
    log = String[]
    for n in 1:5
        DiffusionSolver.step!(mp, 0.01)
        s = pv.last_stats
        push!(log, @sprintf("step %d: v its %d  residual %.2e", n, s.iterations, s.residual))
    end
    vmax = maximum(abs, host_interior(v))
    println(disc, " ", D, "D N=", N, " atol=", atol, "  max|v| = ", @sprintf("%.3e", vmax))
    foreach(l -> println("   ", l), log)
    return host_interior(v)
end
run(:fv, 2, 128)
v1 = run(:q1, 2, 128)
v2 = run(:q1, 2, 128; atol=0.0)
@printf("Q1 v difference atol=1e-14 vs atol=0: %.2e (relative to max|v|)\n", maximum(abs, v1 .- v2) / maximum(abs, v2))

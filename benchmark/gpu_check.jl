# Correctness check of the GPU backend against the CPU backend, then a benchmark.
#
# One-time setup (WSL, from the repo root):
#   julia --project=@gpu -e 'using Pkg; Pkg.develop(path="."); Pkg.add("CUDA")'
# Run:
#   julia --project=@gpu benchmark/gpu_check.jl
#
# The same problems are solved on CPU and GPU; results must agree to round-off and
# CG iteration counts must match (or differ by at most one, since reductions sum in a
# different order). Both sides use the same `check_every`: with periodic convergence
# checks the solver runs a few extra iterations, which slightly changes the state that
# later solves start from, so different check intervals legitimately give different
# iteration counts in later solves.

using DiffusionSolver
import CUDA   # `import`, not `using`: CUDA exports its own `CG`, which would clash with ours
using Printf

CUDA.functional() || error("CUDA is not functional on this machine")
println("GPU: ", CUDA.name(CUDA.device()))

function solve_case(backend, D, N; T=Float64, k=10, disc=:fv)
    g = CartesianGrid(ntuple(_ -> N, D), ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D); T=T)
    dc = disc === :q1 ? Q1Space(g; backend=backend) : SerialDecomposition(g; backend=backend)
    u = Field(:u, dc)
    v = Field(:v, dc)
    set!(u, x -> sin(π * x[1]) * sin(π * x[2]))
    bc_u = BoundaryConditions(((Dirichlet(0.0), Neumann((x, t) -> x[2])),
                               ntuple(_ -> (Dirichlet(0.0), Dirichlet(0.0)), D - 1)...)...)
    bc_v = uniform_bcs(D, Dirichlet(0.0))
    pu = FieldProblem(u, bc_u, (Diffusion(x -> 1 + x[1], dc), LinearReaction(0.5),
                                Source((x, t) -> exp(-t) * x[1]));
                      linsolver=CG(rtol=1e-10, check_every=k))
    pv = FieldProblem(v, bc_v, (Diffusion(0.5), FieldCoupling((x, t, uu) -> 2uu, :u));
                      linsolver=CG(rtol=1e-10, check_every=k))
    mp = MultiPhysicsProblem(pu, pv; integrator=CrankNicolson(), coupling_iterations=2)
    run!(mp, 0.05, 0.01)
    return host_interior(u), host_interior(v), pu.last_stats.iterations, pv.last_stats.iterations
end

println("\nCPU vs GPU agreement (coupled 2-field problem, variable κ, mixed BCs, CN):")
for disc in (:fv, :q1), (D, N) in ((2, 128), (3, 32))
    uc, vc, iuc, ivc = solve_case(DiffusionSolver.default_backend(), D, N; disc=disc)
    ug, vg, iug, ivg = solve_case(CUDA.CUDABackend(), D, N; disc=disc)
    du = maximum(abs, uc .- ug) / maximum(abs, uc)
    dv = maximum(abs, vc .- vg) / maximum(abs, vc)
    ok = du < 1e-9 && dv < 1e-9 && abs(iuc - iug) <= 1 && abs(ivc - ivg) <= 1
    @printf("  %s %dD N=%-4d  rel. diff u = %.1e, v = %.1e   CG its CPU (%d,%d) GPU (%d,%d)   %s\n",
            uppercase(string(disc)), D, N, du, dv, iuc, ivc, iug, ivg, ok ? "OK" : "MISMATCH")
end

println("\nMultigrid-preconditioned CG vs Jacobi-CG on the GPU (steady solve, κ = 1 + x, rtol 1e-8):")
function steady_solve(backend, D, N, prec)
    g = CartesianGrid(ntuple(_ -> N, D), ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D))
    dc = SerialDecomposition(g; backend=backend)
    ctx = TermContext(dc, uniform_bcs(D, Dirichlet(0.0)), Dict{Symbol,Any}())
    A = DiffusionSolver.ImplicitOperator((Diffusion(x -> 1 + x[1], dc),), ctx, 0.0, 1.0, Field(:t, dc))
    b = set!(Field(:b, dc), x -> sin(7x[1]) * cos(5x[D]) + x[2])
    x = Field(:x, dc)
    s = CG(rtol=1e-8, preconditioner=prec, maxiter=20_000)
    ws = DiffusionSolver.workspace(s, x)
    DiffusionSolver.solve!(x, A, b, s, ws)                    # warm-up (compile, build hierarchy)
    fill!(x.data, 0)
    DiffusionSolver.synchronize_backend(dc)
    t = @elapsed begin
        st = DiffusionSolver.solve!(x, A, b, s, ws)
        DiffusionSolver.synchronize_backend(dc)
    end
    return host_interior(x), st.iterations, t
end
for (D, N) in ((2, 1024), (3, 128))
    xj, ij, tj = steady_solve(CUDA.CUDABackend(), D, N, nothing)
    xm, im, tm = steady_solve(CUDA.CUDABackend(), D, N, Multigrid())
    _, imc, _ = steady_solve(DiffusionSolver.default_backend(), D, N ÷ 4, Multigrid())
    diff = maximum(abs, xj .- xm) / maximum(abs, xj)
    @printf("  %dD N=%-5d Jacobi-CG %5d its %8.3f s | MG-CG %3d its %8.3f s | speed-up %5.1fx | rel. diff %.1e | MG its at N/4 on CPU: %d\n",
            D, N, ij, tj, im, tm, tj / tm, diff, imc)
end

println("\nThroughput (compare T_eff with your measured copy bandwidth, ~401 GB/s on the RTX 3070):")
for disc in ("fv", "q1"), (D, N, prec) in ((3, 256, "f64"), (3, 256, "f32"), (2, 4096, "f64"))
    run(`$(Base.julia_cmd()) --project=$(Base.active_project()) $(joinpath(@__DIR__, "bench_kernels.jl")) $D $N cuda $prec $disc`)
end

# CPU time-to-solution sweep for the steady Q1 finite-element advection–diffusion solve
# (Galerkin and SUPG), the Julia-CPU baseline for the FEniCSx / Julia-CPU / Julia-GPU
# speed comparison. The PHYSICAL problem is fixed — the 2D boundary-layer case from
# examples/supg_showcase.jl: a = (1, 0.5), κ = 0.002, hot inflow (left+bottom = 1) and
# cold Dirichlet outflow walls (right+top = 0) — and only the mesh is refined, so each row
# is "how long to a converged solution at this DOF count" for the same problem.
#
#   julia --project=. benchmark/fe_sweep.jl                                   # defaults
#   julia --project=. benchmark/fe_sweep.jl results/fe_cpu.csv "40,80,160,320" 5
#
# Fair single-core baseline: run with JULIA_NUM_THREADS=1 (default), and BLAS is pinned to
# one thread here so the dense GMRES least-squares solve cannot spill onto other cores. The
# matching FEniCSx run must likewise be one MPI rank with OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1.
# Desktop timings are noisy: we report the best and the median of NREP solves (warm-up excluded).

using DiffusionSolver
using Printf, Dates
using LinearAlgebra: BLAS

const OUTFILE = length(ARGS) >= 1 ? ARGS[1] : "fe_cpu_sweep.csv"
const NS      = length(ARGS) >= 2 ? parse.(Int, split(ARGS[2], ",")) : [40, 80, 160, 320]
const NREP    = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 5
const T       = Float64

BLAS.set_num_threads(1)                       # no hidden BLAS threading in the baseline

# Fixed physics: the 2D boundary layer (examples/supg_showcase.jl, boundary_layer_2d).
const AVEL = (1.0, 0.5)
const KAPPA = 0.002
layer_bcs() = BoundaryConditions((Dirichlet(T(1)), Dirichlet(T(0))),
                                 (Dirichlet(T(1)), Dirichlet(T(0))))

function best_median(f, nrep)
    ts = Float64[]
    for _ in 1:nrep
        t0 = time_ns(); f(); push!(ts, (time_ns() - t0) / 1e9)
    end
    sort!(ts)
    return ts[1], ts[(nrep + 1) ÷ 2]
end

scheme_for(name) = name == "supg" ? SUPG(T(KAPPA)) : Galerkin()

"Fresh problem on an N×N mesh; returns (field problem, a closure that solves it from u = 0)."
function build(name, N)
    sp = Q1Space(CartesianGrid((N, N), (0.0, 0.0), (1.0, 1.0); T=T))
    u = Field(:u, sp)
    terms = (Diffusion(T(KAPPA)), Advection(T.(AVEL), scheme_for(name); implicit=true))
    fp = FieldProblem(u, layer_bcs(), terms;
                      linsolver=GMRES(rtol=1e-9, restart=120, maxiter=200_000))
    mp = MultiPhysicsProblem(fp)
    solve!() = (fill!(u.data, 0); solve_steady!(mp))   # same u = 0 start each time
    return fp, solve!
end

header = "timestamp,scheme,N,dofs,gmres_iters,residual,converged," *
         "solve_best_ms,solve_median_ms,dofs_per_sec_median,julia_threads,blas_threads"
mkpath(dirname(abspath(OUTFILE)))
open(io -> println(io, header), OUTFILE, "w")

@printf("Q1 FE advection–diffusion steady solve — CPU, %s, julia_threads=%d, blas_threads=%d\n",
        T, Threads.nthreads(), BLAS.get_num_threads())
@printf("fixed physics: a=%s κ=%.3g (2D boundary layer); refining the mesh\n\n", AVEL, KAPPA)
@printf("%-9s %5s %9s %8s %11s %5s %11s %11s %12s\n",
        "scheme", "N", "dofs", "iters", "residual", "conv", "best(ms)", "med(ms)", "dofs/s")

for name in ("galerkin", "supg"), N in NS
    fp, solve! = build(name, N)
    solve!()                                              # warm-up (JIT + first solve), not timed
    st = fp.last_stats
    best, med = best_median(solve!, NREP)
    dofs = (N + 1)^2
    dps = dofs / med
    st.converged || @warn "GMRES did not converge" scheme=name N iters=st.iterations residual=st.residual
    open(OUTFILE, "a") do io
        println(io, join((now(), name, N, dofs, st.iterations, @sprintf("%.3e", st.residual),
                          st.converged, @sprintf("%.3f", 1e3best), @sprintf("%.3f", 1e3med),
                          @sprintf("%.3e", dps), Threads.nthreads(), BLAS.get_num_threads()), ","))
    end
    @printf("%-9s %5d %9d %8d %11.2e %5s %11.3f %11.3f %12.3e\n",
            name, N, dofs, st.iterations, st.residual, string(st.converged), 1e3best, 1e3med, dps)
    flush(stdout)
end
println("\nwrote ", OUTFILE)

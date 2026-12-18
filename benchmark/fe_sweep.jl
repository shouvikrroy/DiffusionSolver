# Time-to-solution sweep for the steady Q1 FE advection–diffusion solve (Galerkin + SUPG),
# the Julia leg(s) of the FEniCSx-CPU / Julia-CPU / Julia-GPU comparison. Fixed physics: the
# 2D boundary layer a=(1,0.5), κ=0.05 (HW2), hot inflow / cold Dirichlet outflow; only the mesh
# is refined. One invocation = one device+precision; rows are APPENDED, so several runs build one
# combined CSV with a shared schema (also written by tools/fenicsx_sweep.py for the FEniCSx leg).
#
#   julia --project=.                 benchmark/fe_sweep.jl results/phase_c/three_way.csv "40,80,160" 5 cpu  f64
#   LD_LIBRARY_PATH= julia --project=@gpu benchmark/fe_sweep.jl results/phase_c/three_way.csv "40,80,160" 5 cuda f64
#   LD_LIBRARY_PATH= julia --project=@gpu benchmark/fe_sweep.jl results/phase_c/three_way.csv "40,80,160" 5 cuda f32
#
# Single-core CPU baseline: JULIA_NUM_THREADS=1 and BLAS pinned to 1 thread (reported). Warm-up
# solve excluded; best and median of NREP timed solves reported (desktop timings are noisy).
using DiffusionSolver
using Printf, Dates
using LinearAlgebra: BLAS

const OUTFILE = length(ARGS) >= 1 ? ARGS[1] : "fe_sweep.csv"
const NS      = length(ARGS) >= 2 ? parse.(Int, split(ARGS[2], ",")) : [40, 80, 160]
const NREP    = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 5
const DEVICE  = length(ARGS) >= 4 ? ARGS[4] : "cpu"        # cpu | cuda
const PREC    = length(ARGS) >= 5 ? ARGS[5] : "f64"        # f64 | f32
const PRECOND = length(ARGS) >= 6 ? ARGS[6] : "jacobi"     # jacobi | mg (Q1 geometric multigrid)
const T       = PREC == "f32" ? Float32 : Float64
const RTOL    = T == Float32 ? 1e-5 : 1e-9                 # f32 cannot reach 1e-9 relative
const TOOL    = PRECOND == "mg" ? "julia-mg" : "julia"     # label rows by preconditioner

DEVICE == "cuda" && @eval import CUDA                      # import: CUDA exports its own CG
backend() = DEVICE == "cuda" ? getfield(Main, :CUDA).CUDABackend() : DiffusionSolver.default_backend()
BLAS.set_num_threads(1)

const AVEL = (1.0, 0.5)
const KAPPA = 0.05
layer_bcs() = BoundaryConditions((Dirichlet(T(1)), Dirichlet(T(0))),
                                 (Dirichlet(T(1)), Dirichlet(T(0))))
scheme_for(name) = name == "supg" ? SUPG(T(KAPPA)) : Galerkin()

function best_median(solve!, sync, nrep)
    solve!(); sync()                                       # warm-up (JIT / first kernels), untimed
    ts = Float64[]
    for _ in 1:nrep
        t0 = time_ns(); solve!(); sync(); push!(ts, (time_ns() - t0) / 1e9)
    end
    sort!(ts)
    return ts[1], ts[(nrep + 1) ÷ 2]
end

function build(name, N)
    grid = CartesianGrid((N, N), (0.0, 0.0), (1.0, 1.0); T=T)
    sp = Q1Space(grid; backend=backend())
    u = Field(:u, sp)
    terms = (Diffusion(T(KAPPA)), Advection(T.(AVEL), scheme_for(name); implicit=true))
    prec = PRECOND == "mg" ? Multigrid() : nothing
    fp = FieldProblem(u, layer_bcs(), terms;
                      linsolver=GMRES(rtol=RTOL, restart=120, maxiter=200_000, preconditioner=prec))
    mp = MultiPhysicsProblem(fp)
    sync() = DiffusionSolver.synchronize_backend(sp)
    solve!() = (fill!(u.data, 0); solve_steady!(mp))
    return fp, solve!, sync
end

const HEADER = "tool,device,precision,scheme,N,dofs,gmres_iters,residual,converged," *
               "rtol,solve_best_ms,solve_median_ms"
mkpath(dirname(abspath(OUTFILE)))
isfile(OUTFILE) || open(io -> println(io, HEADER), OUTFILE, "w")

@printf("%s  device=%s  precision=%s  precond=%s  rtol=%.0e  threads=%d  blas=%d\n",
        TOOL, DEVICE, PREC, PRECOND, RTOL, Threads.nthreads(), BLAS.get_num_threads())
@printf("%-9s %5s %9s %8s %11s %5s %11s %11s\n",
        "scheme", "N", "dofs", "iters", "residual", "conv", "best(ms)", "med(ms)")
for name in ("galerkin", "supg"), N in NS
    try
        fp, solve!, sync = build(name, N)
        best, med = best_median(solve!, sync, NREP)
        st = fp.last_stats; dofs = (N + 1)^2
        st.converged || @warn "GMRES not converged" scheme=name N iters=st.iterations
        open(OUTFILE, "a") do io
            println(io, join((TOOL, DEVICE, PREC, name, N, dofs, st.iterations,
                              @sprintf("%.3e", st.residual), st.converged, @sprintf("%.0e", RTOL),
                              @sprintf("%.3f", 1e3best), @sprintf("%.3f", 1e3med)), ","))
        end
        @printf("%-9s %5d %9d %8d %11.2e %5s %11.3f %11.3f\n",
                name, N, dofs, st.iterations, st.residual, string(st.converged), 1e3best, 1e3med)
        flush(stdout)
    catch err
        @warn "configuration failed" scheme=name N device=DEVICE precision=PREC err
    end
end
println("appended -> ", OUTFILE)

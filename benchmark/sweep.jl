# Benchmark sweep: operator and CG-iteration throughput over discretisations, dimensions,
# precisions and grid sizes, written to a CSV for later analysis.
#
#   julia --project=@gpu benchmark/sweep.jl cuda results/sweep.csv [passes]
#   julia --project=.    benchmark/sweep.jl cpu  results/sweep.csv 1 small    # quick CPU check
#
# Each row is one configuration in one pass; repeated passes show run-to-run variation.
# T_eff uses the memory-traffic model of the implementation (2 array passes per operator,
# CG_PASSES_PER_ITERATION per CG iteration) and is reported for best and median times.

using DiffusionSolver
using Printf
using Dates

const DEVICE = length(ARGS) >= 1 ? ARGS[1] : "cpu"
const OUTFILE = length(ARGS) >= 2 ? ARGS[2] : "sweep.csv"
const PASSES = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
const SMALL = length(ARGS) >= 4 && ARGS[4] == "small"

DEVICE == "cuda" && @eval import CUDA          # `import`: CUDA exports its own `CG`
backend() = DEVICE == "cuda" ? getfield(Main, :CUDA).CUDABackend() : DiffusionSolver.default_backend()

function gpu_state()
    DEVICE == "cuda" || return ""
    try
        strip(read(`nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader`, String))
    catch
        ""
    end
end

sizes(D) = SMALL ? (D == 2 ? (64, 128) : (16, 32)) :
           (D == 2 ? (256, 512, 1024, 2048, 4096) : (32, 64, 128, 192, 256))

function measure(f, sync, nrep)
    f(); sync()
    ts = Float64[]
    for _ in 1:nrep
        t0 = time_ns(); f(); sync()
        push!(ts, (time_ns() - t0) / 1e9)
    end
    sort!(ts)
    return ts[1], ts[(nrep+1)÷2]
end

function run_config(disc, D, N, T)
    grid = CartesianGrid(ntuple(_ -> N, D), ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D); T=T)
    dc = disc == "q1" ? Q1Space(grid; backend=backend()) : SerialDecomposition(grid; backend=backend())
    sync() = DiffusionSolver.synchronize_backend(dc)
    ctx = TermContext(dc, uniform_bcs(D, Dirichlet(0.0)), Dict{Symbol,Any}())
    h = grid.h[1]
    A = DiffusionSolver.ImplicitOperator((Diffusion(1.0),), ctx, one(T), T(10 * h^2), Field(:tmp, dc))
    v = set!(Field(:v, dc), x -> sin(π * x[1]) * sin(π * x[2]))
    out = Field(:out, dc)
    nunk = prod(local_size(dc))
    bytes = nunk * sizeof(T)

    op_min, op_med = measure(() -> DiffusionSolver.apply!(out, A, v), sync, 30)

    niter = 20
    x = Field(:x, dc)
    b = set!(Field(:b, dc), x -> sin(π * x[1]) * sin(2π * x[2]))
    solver = CG(rtol=0.0, atol=0.0, maxiter=niter)
    ws = DiffusionSolver.workspace(solver, x)
    cg_min, cg_med = measure(() -> (fill!(x.data, 0); DiffusionSolver.solve!(x, A, b, solver, ws)), sync, 9)
    cg_min /= niter; cg_med /= niter

    passes = DiffusionSolver.CG_PASSES_PER_ITERATION
    return (; unknowns=nunk, op_min, op_med, cg_min, cg_med,
            teff_op_med=2bytes / op_med / 1e9, teff_cg_med=passes * bytes / cg_med / 1e9)
end

header = "pass,timestamp,device,disc,dim,N,precision,unknowns,op_min_ms,op_median_ms,cg_iter_min_ms,cg_iter_median_ms,teff_op_median_GBs,teff_cg_median_GBs,gpu_state"
mkpath(dirname(abspath(OUTFILE)))
open(OUTFILE, "w") do io
    println(io, header)
end

for pass in 1:PASSES, disc in ("fv", "q1"), D in (2, 3), T in (Float32, Float64), N in sizes(D)
    r = try
        run_config(disc, D, N, T)
    catch err
        @warn "configuration failed" disc D N T err
        nothing
    end
    r === nothing && continue
    state = replace(gpu_state(), "," => ";")
    line = join((pass, now(), DEVICE, disc, D, N, T, r.unknowns,
                 @sprintf("%.4f", 1e3r.op_min), @sprintf("%.4f", 1e3r.op_med),
                 @sprintf("%.4f", 1e3r.cg_min), @sprintf("%.4f", 1e3r.cg_med),
                 @sprintf("%.2f", r.teff_op_med), @sprintf("%.2f", r.teff_cg_med), state), ",")
    open(io -> println(io, line), OUTFILE, "a")
    @printf("pass %d  %-2s %dD N=%-5d %-7s  op %8.3f ms  CG it %8.3f ms  T_eff op %6.1f  CG %6.1f GB/s  %s\n",
            pass, disc, D, N, T, 1e3r.op_med, 1e3r.cg_med, r.teff_op_med, r.teff_cg_med, state)
    flush(stdout)
end
println("wrote ", OUTFILE)

# Kernel and CG-iteration throughput benchmark.
#
#   julia --project=. benchmark/bench_kernels.jl                 # CPU, default sizes
#   julia --project=. benchmark/bench_kernels.jl 3 128           # 3D, 128^3
#   julia --project=. benchmark/bench_kernels.jl 3 128 cpu f64 q1   # Q1 finite elements
#
# GPU (from an environment that has CUDA and DiffusionSolver):
#   julia --project=@gpu benchmark/bench_kernels.jl 3 256 cuda
#
# Reports time per operator application and per CG iteration, and the effective
# memory throughput T_eff = (bytes the implementation must move) / time. Both the best
# and the median of repeated runs are shown: the best run shows what the code can do,
# the gap to the median shows interference (on a desktop GPU: the display, clock
# changes). Report medians, and quote best times only alongside them.
# Compare T_eff with the measured copy bandwidth of the device (bandwidth.jl).

using DiffusionSolver
using Printf

const D = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3
const N = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : (D == 2 ? 1024 : 96)
const DEVICE = length(ARGS) >= 3 ? ARGS[3] : "cpu"
const T = length(ARGS) >= 4 ? (ARGS[4] == "f32" ? Float32 : Float64) : Float64
const DISC = length(ARGS) >= 5 ? ARGS[5] : "fv"          # "fv" or "q1"

# backend selection: load CUDA in its own top-level statement (world-age rules)
DEVICE == "cuda" && @eval import CUDA   # not `using`: CUDA exports its own `CG`
backend_kw = DEVICE == "cuda" ? (; backend=getfield(Main, :CUDA).CUDABackend()) :
             isdefined(DiffusionSolver, :default_backend) ? (; backend=DiffusionSolver.default_backend()) : (;)

sync() = isdefined(DiffusionSolver, :synchronize_backend) ? DiffusionSolver.synchronize_backend(decomp) : nothing

grid = CartesianGrid(ntuple(_ -> N, D), ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D); T=T)
decomp = DISC == "q1" ? Q1Space(grid; backend_kw...) : SerialDecomposition(grid; backend_kw...)
bcs = uniform_bcs(D, Dirichlet(0.0))
terms = (Diffusion(1.0),)
ctx = TermContext(decomp, bcs, Dict{Symbol,Any}())
h = grid.h[1]
Δt = 10 * h^2                                # diffusion number μ = 10
A = DiffusionSolver.ImplicitOperator(terms, ctx, one(T), T(Δt), Field(:tmp, decomp))

v = Field(:v, decomp); out = Field(:out, decomp)
set!(v, x -> sin(π * x[1]) * sin(π * x[2]))
ncell = prod(grid.N)
bytes_per_array = ncell * sizeof(T)

"Run f repeatedly; return (minimum, median) wall time in seconds."
function timeit(f, nrep)
    f(); sync()                               # warm-up / compile
    ts = Float64[]
    for _ in 1:nrep
        t0 = time_ns(); f(); sync()
        push!(ts, (time_ns() - t0) / 1e9)
    end
    sort!(ts)
    return ts[1], ts[(nrep + 1) ÷ 2]
end

# 1) operator application J v = v - Δt L v  (minimum traffic: read v, write out)
t_op, t_op_med = timeit(() -> DiffusionSolver.apply!(out, A, v), 50)

# 2) CG iterations with a fixed iteration count
niter = 50
x = Field(:x, decomp); b = Field(:b, decomp)
set!(b, x -> sin(π * x[1]) * sin(2π * x[2]))
solver = CG(rtol=0.0, atol=0.0, maxiter=niter)
ws = DiffusionSolver.workspace(solver, x)
t_cg, t_cg_med = timeit(() -> (fill!(x.data, 0); DiffusionSolver.solve!(x, A, b, solver, ws)), 11) ./ niter

# memory traffic model (array passes over the grid per call)
passes_op = 2
passes_cg = isdefined(DiffusionSolver, :CG_PASSES_PER_ITERATION) ? DiffusionSolver.CG_PASSES_PER_ITERATION : 24

ncell = prod(local_size(decomp))       # unknowns: cells (FV) or nodes (Q1)
bytes_per_array = ncell * sizeof(T)
@printf("%dD  N=%d  %s  (%d unknowns, %s, %s, threads=%d)\n", D, N, uppercase(DISC), ncell, T, DEVICE, Threads.nthreads())
@printf("  operator apply : best %8.3f ms (T_eff %7.2f GB/s)   median %8.3f ms (T_eff %7.2f GB/s)   [%d passes]\n",
        1e3t_op, passes_op * bytes_per_array / t_op / 1e9, 1e3t_op_med, passes_op * bytes_per_array / t_op_med / 1e9, passes_op)
@printf("  CG iteration   : best %8.3f ms (T_eff %7.2f GB/s)   median %8.3f ms (T_eff %7.2f GB/s)   [%d passes]\n",
        1e3t_cg, passes_cg * bytes_per_array / t_cg / 1e9, 1e3t_cg_med, passes_cg * bytes_per_array / t_cg_med / 1e9, passes_cg)
@printf("  CG iteration = %.2f operator applications (best times)\n", t_cg / t_op)

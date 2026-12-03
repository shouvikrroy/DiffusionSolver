# Per-kernel GPU time breakdown of the CG solver.
#
#   julia --project=@gpu benchmark/profile_cg.jl            # 3D 256^3, Float32
#   julia --project=@gpu benchmark/profile_cg.jl 3 256 f64
#
# Prints CUDA.jl's integrated profiler summary: for every kernel, how many times it ran
# and its total / average device time, plus host-side API time (launches, memcopies,
# allocations, synchronisation). Kernel names map to the solver like this:
#   diffusion_kernel        operator application (stencil)
#   bc_face_kernel          ghost-layer fills (6 per operator application in 3D)
#   reduce2_kernel          fused reductions: p·Ap and the CG update with r·r, r·M⁻¹r
#   finalize2_kernel        sums reduction partials on the device and forms α or β
#   cg_direction_kernel     p = M⁻¹r + βp
#   [copy device to ...]    host reads of the CG scalars (once per `check_every` iterations)

using DiffusionSolver
import CUDA

const D = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 3
const N = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 256
const T = length(ARGS) >= 3 && ARGS[3] == "f64" ? Float64 : Float32
const NITER = 20

grid = CartesianGrid(ntuple(_ -> N, D), ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D); T=T)
decomp = SerialDecomposition(grid; backend=CUDA.CUDABackend())
ctx = TermContext(decomp, uniform_bcs(D, Dirichlet(0.0)), Dict{Symbol,Any}())
h = grid.h[1]
A = DiffusionSolver.ImplicitOperator((Diffusion(1.0),), ctx, one(T), T(10 * h^2), Field(:tmp, decomp))

x = Field(:x, decomp)
b = set!(Field(:b, decomp), x -> sin(π * x[1]) * sin(2π * x[2]))
solver = CG(rtol=0.0, atol=0.0, maxiter=NITER)
ws = DiffusionSolver.workspace(solver, x)

run_solve() = (fill!(x.data, 0); DiffusionSolver.solve!(x, A, b, solver, ws); CUDA.synchronize())
run_solve()   # compile everything first

println("Profile of one CG solve with $NITER iterations, $(D)D N=$N, $T:\n")
display(CUDA.@profile run_solve())
println()

t = minimum(CUDA.@elapsed(run_solve()) for _ in 1:5)
println("\nwall time per CG iteration: ", round(1e3 * t / NITER; digits=3), " ms")

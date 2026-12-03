# Diffusing Gaussian in 2D, compared with the exact heat kernel, written to VTK.
#   julia --project=. examples/gaussian_2d.jl
using DiffusionSolver
using Printf

# `const`: these are read inside the boundary-condition function, which runs in a
# device kernel. Kernels cannot read non-constant globals (true on GPUs and on the
# KernelAbstractions CPU backend alike).
const κ, s0², tf, N = 0.1, 0.05, 0.5, 128
exact(t) = x -> (s0² / (s0² + 2κ * t)) * exp(-sum(abs2, x) / (2 * (s0² + 2κ * t)))

grid = CartesianGrid((N, N), (-1, -1), (1, 1))
decomp = SerialDecomposition(grid)            # later: MPIDecomposition(grid, comm; ...)

u = Field(:u, decomp)
set!(u, exact(0.0))
bcs = uniform_bcs(2, Dirichlet((x, t) -> exact(t)(x)))

problem = FieldProblem(u, bcs, (Diffusion(κ),); linsolver=CG(rtol=1e-10))
mp = MultiPhysicsProblem(problem; integrator=CrankNicolson())

outdir = mkpath(joinpath(@__DIR__, "output"))
write_vtk(joinpath(outdir, "gaussian_0000.vtk"), u)
Δt = 0.01
t_elapsed = @elapsed run!(mp, tf, Δt; callback=(mp, n) -> begin
    n % 10 == 0 && write_vtk(joinpath(outdir, @sprintf("gaussian_%04d.vtk", n)), u)
end)

err = error_norms(u, exact(tf))
@printf("N = %d, %d steps in %.2f s, last CG iterations = %d\n", N, round(Int, tf / Δt), t_elapsed,
        problem.last_stats.iterations)
@printf("L2 error = %.3e, max error = %.3e\n", err.L2, err.Linf)
println("VTK files in ", outdir)

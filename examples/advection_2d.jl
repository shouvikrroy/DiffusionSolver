# Convection-dominated transport of a top-hat in 2D, comparing the three face-flux
# schemes. Explicit advection + implicit (backward-Euler) diffusion = an IMEX step:
# unconditionally stable in diffusion, limited only by the advective CFL.
#   julia --project=. examples/advection_2d.jl
#
# What to look for (printed below, and in the VTK files):
#   Upwind1  — monotone (0 ≤ u ≤ 1) but the hat's edges are heavily smeared.
#   Central2 — sharp edges but oscillatory: under/overshoots well outside [0, 1].
#   Limited  — van Leer MUSCL: sharp edges AND monotone (TVD), staying within [0, 1].
using DiffusionSolver
using Printf

const a = (1.0, 0.6)          # constant (hence divergence-free) velocity
const κ = 1e-3                # weak diffusion: cell Péclet > 1, so central oscillates
const N, tf = 192, 0.4
const R, c0 = 0.14, (0.22, 0.18)   # top-hat radius and starting centre

tophat(x) = (x[1] - c0[1])^2 + (x[2] - c0[2])^2 <= R^2 ? 1.0 : 0.0

grid = CartesianGrid((N, N), (0, 0), (1, 1))
outdir = mkpath(joinpath(@__DIR__, "output"))

@printf("%-9s %8s %8s %8s   (exact: min 0, max 1)\n", "scheme", "min", "max", "CFL Δt")
for (name, scheme) in (("Upwind1", Upwind1()), ("Central2", Central2()), ("Limited", Limited()))
    ng = required_ghost_width(Advection(a, scheme))
    decomp = SerialDecomposition(grid; ghost_width=ng)
    u = Field(:u, decomp)
    set!(u, tophat)
    bcs = uniform_bcs(2, Dirichlet(0.0))          # hat stays interior; zero inflow
    term = Advection(a, scheme)
    prob = FieldProblem(u, bcs, (Diffusion(κ), term); linsolver=CG(preconditioner=Multigrid()))
    mp = MultiPhysicsProblem(prob; integrator=BackwardEuler())

    dt_cfl = stable_dt(term, decomp)
    Δt = 0.5 * dt_cfl
    nsteps = ceil(Int, tf / Δt)
    run!(mp, tf, tf / nsteps)

    lo, hi = extrema(host_interior(u))
    @printf("%-9s %8.4f %8.4f %8.1e\n", name, lo, hi, dt_cfl)
    write_vtk(joinpath(outdir, "advection_$(name).vtk"), u)
end
println("VTK files in ", outdir)

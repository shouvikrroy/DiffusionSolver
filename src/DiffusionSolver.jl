"""
    DiffusionSolver

Modular, dimension-generic (2D/3D) cell-centred finite-volume diffusion solver.

Layers (each one swappable without touching the others):

    grid.jl                 global Cartesian grid geometry
    decomposition.jl        who owns which cells + ALL communication (serial now, MPI later)
                            + the compute backend (CPU threads, CUDA, ...)
    kernels.jl              kernel launch helpers and fused device reductions
    fields.jl               a scalar field stored with ghost layers, interior-only reductions
    boundary_conditions.jl  physical BCs imposed through ghost cells
    terms.jl                physics as a sum of terms: Diffusion, Source, LinearReaction, FieldCoupling
    operators.jl            matrix-free evaluation of du/dt = F(u) and its linearisation
    multigrid.jl            geometric multigrid V-cycle (CG preconditioner)
    linear_solvers.jl       matrix-free preconditioned CG (SPD) and GMRES(m) (non-symmetric)
    time_integration.jl     theta method in residual (Newton-ready) form
    problem.jl              single-field problems + partitioned multiphysics driver
    q1.jl                   Q1 Galerkin finite elements (Q1Space), sharing everything above
    io.jl                   VTK output
"""
module DiffusionSolver

using LinearAlgebra
using Printf
using KernelAbstractions

include("grid.jl")
include("decomposition.jl")
include("kernels.jl")
include("fields.jl")
include("boundary_conditions.jl")
include("terms.jl")
include("operators.jl")
include("multigrid.jl")
include("linear_solvers.jl")
include("time_integration.jl")
include("problem.jl")
include("q1.jl")
include("io.jl")

# geometry and parallel layout
export CartesianGrid, cell_volume, ncells
export AbstractDecomposition, SerialDecomposition, Q1Space
export global_grid, ghost_width, local_size, global_offset, is_physical_boundary,
       exchange_halo!, global_sum, global_max, rank, nranks, is_root, compute_backend,
       default_backend, synchronize_backend, interior_indices, cell_center
# fields
export Field, interior, to_host, host_interior, set!, dot_interior, norm_interior,
       integrate, error_norms
# boundary conditions
export AbstractBC, Dirichlet, Neumann, BoundaryConditions, uniform_bcs, fill_ghosts!
# physics
export AbstractTerm, Diffusion, Source, LinearReaction, FieldCoupling, TermContext
export Advection, AdvectionScheme, Upwind1, Central2, Limited, Galerkin, SUPG
export rhs!, jvp!, add_diagonal!, is_implicit, is_symmetric, required_ghost_width, stable_dt
# solvers and time integration
export AbstractLinearSolver, CG, GMRES, SolveStats, Multigrid
export ThetaMethod, BackwardEuler, CrankNicolson, ForwardEuler
export FieldProblem, MultiPhysicsProblem, step!, run!, solve_steady!, field
# io
export write_vtk

end # module

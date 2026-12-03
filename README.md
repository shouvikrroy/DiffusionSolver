# DiffusionSolver.jl

A modular, dimension-generic (2D/3D) diffusion solver in Julia, built to be compared against
an existing lab solver. The current version is cell-centred finite volume on a Cartesian grid,
matrix-free, with θ-method time integration and partitioned multiphysics coupling. A finite
element version is planned as a second discretisation behind the same interfaces.

```julia
using DiffusionSolver
grid   = CartesianGrid((64, 64), (0, 0), (1, 1))
decomp = SerialDecomposition(grid)
u      = Field(:u, decomp)
bcs    = BoundaryConditions((Dirichlet(0.0), Dirichlet(1.0)),   # x-faces
                            (Neumann(0.0),   Neumann(0.0)))     # y-faces
prob   = FieldProblem(u, bcs, (Diffusion(x -> 1 + x[1], decomp), Source(1.0)))
mp     = MultiPhysicsProblem(prob; integrator=CrankNicolson())
run!(mp, 1.0, 0.01)
write_vtk("u.vtk", u)
```

Run the tests with `julia --project=. -e 'using Pkg; Pkg.test()'` and the example with
`julia --project=. examples/gaussian_2d.jl`.

## Architecture

| File | Responsibility | Knows about parallelism? |
|---|---|---|
| `grid.jl` | global geometry (`N`, `lo`, `hi`, `h`) | no |
| `decomposition.jl` | which cells this process owns; **all communication** | **yes, and only here** |
| `fields.jl` | scalar field with ghost layers; reductions over owned cells | through `global_sum` only |
| `boundary_conditions.jl` | Dirichlet/Neumann through ghost cells | asks `is_physical_boundary` |
| `terms.jl` | physics: `Diffusion`, `Source`, `LinearReaction`, `FieldCoupling` | no |
| `operators.jl` | matrix-free `F(u)`, linearisation `F'(v)`, `J = αI − βF'` | no |
| `linear_solvers.jl` | Jacobi-preconditioned CG | through `dot_interior` only |
| `time_integration.jl` | θ-method (forward Euler / CN / backward Euler) | no |
| `problem.jl` | `FieldProblem`, `MultiPhysicsProblem` (partitioned) | no |
| `io.jl` | legacy VTK output (serial) | yes (needs a parallel writer later) |

**Physics = a tuple of terms.** `du/dt = Σ terms`. A term implements `rhs!` (its contribution),
`jvp!` (its linearised action, if it is implicit), `add_diagonal!` (for Jacobi), and
`is_symmetric`, `required_ghost_width`, `stable_dt`. New physics never touches the
integrator or the solver.

**The time step is in residual (Newton) form.** `R(w) = w − θΔt F(w) − b0`, solved with
`J δ = −R`. For linear problems one Newton step is exact (`nonlinear_maxiter = 1`). When
nonlinear terms such as κ(u) arrive, you raise `nonlinear_maxiter`; nothing else changes.

**Partitioned multiphysics.** Each field has its own BCs, terms and solver. Fields see each
other through `TermContext.fields`, for example via `FieldCoupling(f, :other_field)`.
`coupling_iterations > 1` adds block Gauss–Seidel sub-iterations within each step.

### Where advection goes later

Advection gets a new `Advection` term (upwind or TVD face fluxes). A plan is in the comment
at the top of `terms.jl`. Two things will need attention when it is added:
- **The operator becomes non-symmetric**, so CG no longer applies. `FieldProblem` already
  rejects that combination, so a BiCGStab or GMRES solver needs to be added.
- **Higher-order schemes need two ghost layers** (`SerialDecomposition(grid; ghost_width=2)`).
  `fill_face!` currently fills only the first ghost layer, so it must be extended too.

In the FE version, this is where SUPG gets attached.

## Verification (all passing)

| Test | Expected | Observed |
|---|---|---|
| Steady MMS, 2D Dirichlet | 2 | 2.00 |
| Steady MMS, 3D Dirichlet | 2 | 2.00 |
| Variable κ (harmonic face average) | 2 | 2.00 |
| Inhomogeneous Neumann | 2 | 2.00 |
| Inhomogeneous Dirichlet + reaction | 2 | 2.00 |
| Gaussian heat kernel, CN, Δt ∝ h, 2D / 3D | 2 | 2.00 / 2.02 |
| Temporal self-convergence, backward Euler | 1 | 0.98 |
| Temporal self-convergence, Crank–Nicolson | 2 | 2.00 |
| Mass conservation, zero-flux boundaries | round-off | rel. err < 1e-10 |
| Operator symmetry and matrix-free diagonal | exact | pass |
| Coupled two-field MMS | 2 | 2.00 |

## Roadmap to distributed memory (MPI)

The serial code already routes every communication point through `AbstractDecomposition`.
The MPI version is **one new type**, `MPIDecomposition`, implementing the same interface.
Put it in a package extension (`ext/DiffusionSolverMPIExt.jl`, with `MPI` as a weak
dependency) so serial users don't need MPI. Work in Linux/WSL; MPI.jl ships its own MPICH.

1. **Process grid.** `dims = MPI.Dims_create(nranks, zeros(Int, D))`, then
   `cart = MPI.Cart_create(comm, dims)` and `coords = MPI.Cart_coords(cart)`. Split `N[d]`
   cells over `dims[d]` ranks (the first `N[d] % dims[d]` ranks get one extra cell). That
   gives `local_size` and `global_offset`.
2. **Neighbours.** `MPI.Cart_shift(cart, d-1, 1)` returns the low and high neighbour in
   direction `d`. `MPI.PROC_NULL` means that face is a physical boundary, which is exactly
   `is_physical_boundary`.
3. **Halo exchange.** For each dimension in turn:
   - pack the `ng`-wide owned slab next to each face into a preallocated send buffer;
   - post `Irecv!` and `Isend` for both sides, then `Waitall`;
   - unpack into the ghost slabs.

   Faces with `PROC_NULL` neighbours are skipped; the BCs fill them afterwards in
   `fill_ghosts!`.
4. **Reductions.** `global_sum(d, x) = MPI.Allreduce(x, +, comm)`, and `global_max` uses `max`.
5. **Verification.** Rerun the existing MMS and Gaussian cases with
   `mpiexec -n 1, 2, 4, 8` and require results to match the serial run to ~1e-12. They
   will not match bit-for-bit, because the summation order in the reductions changes.
   Add a test that gathers the field to rank 0 and compares it with the serial solution.
6. **Output.** Each rank writes its own piece (`.vti`), and rank 0 writes a `.pvti` index
   with the piece extents from `global_offset` and `local_size`.
7. **Performance.**
   - Measure strong scaling (fixed global problem) and weak scaling (fixed cells per rank).
   - Overlap communication with computation: update the cells that don't touch ghosts while
     messages are in flight, then do the boundary rim.
   - Each CG iteration costs one halo exchange plus three `Allreduce`s. The reductions are
     what eventually limit scaling, and pipelined CG can reduce them.
8. **Later.**
   - Threads and GPU: every kernel loops over `interior_indices`, so swapping those loops
     for KernelAbstractions.jl kernels is a local change. WaterLily.jl takes this approach.
   - Multigrid preconditioning: needed to keep CG iteration counts flat as the mesh is
     refined. Jacobi-CG iterations grow like O(N).

## Comparing against the lab solver: things to find out

- What discretisation does it use (FD, FV or FE), and is it cell- or node-centred?
- How does it impose boundary conditions?
- What time integrator does it use, and with what Δt?
- What linear solver, preconditioner and tolerance does it use?
- Which error norm does it report?
- Is it parallel, and how (threads, MPI, GPU)?

To make the comparison fair, both solvers need the same mesh, the same tolerance, the same
hardware, and the same exact solution.

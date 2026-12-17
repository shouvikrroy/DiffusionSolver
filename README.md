# DiffusionSolver.jl

A modular, dimension-generic (2D/3D) diffusion solver in Julia, built to be compared against
an existing lab solver. Two discretisations share one solver stack: cell-centred finite
volume and Q1 Galerkin finite elements, both on a structured Cartesian mesh, both
matrix-free, with θ-method time integration and partitioned multiphysics coupling. Every cell
loop is a [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) kernel,
so the same code runs on CPU and on GPUs (CUDA, AMD, ...). 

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

## Multigrid preconditioning

`CG(preconditioner=Multigrid())` preconditions CG with a geometric multigrid V-cycle,
like the pressure solvers in WaterLily (geometric multigrid) and OpenFOAM (GAMG). Plain
CG needs about √κ iterations, and κ ∝ 1/h², so iterations double with every refinement.
Multigrid makes the iteration count independent of the mesh:

| Steady solve, random b, rtol 1e-8 | Jacobi-CG | MG-CG |
|---|---|---|
| 2D 32² → 512² | 98 → 1446 | 8 at every size |
| 3D 16³ → 96³ | 60 → 338 | 9 at every size |
| 2D 256², κ = 1 + 10x, mixed BCs | 1153 | 9 |

How it works:

- **Smoother:** damped Jacobi (ω = 2D/(2D+1)) removes high-frequency error.
- **Coarse-grid correction:** halved grids handle the smooth error that's left.
- **Transfers:** trilinear prolongation for cell-centred grids, with restriction as its
  scaled transpose (R = Pᵀ/2^D), and boundary ghosts folded in.
- **Coarse operators** are rediscretised: the same terms (κ averaged), BCs, α and β.
- **CG requires a symmetric preconditioner.** Equal pre- and post-smoothing plus
  R ∝ Pᵀ make the V-cycle symmetric positive definite, and a test checks this.
- **The hierarchy is cached** and rebuilt only if α, β or the terms change.
- **Scope:** finite volume only for now. Q1 needs nodal transfers.

## Finite elements (Q1 Galerkin)

Swap the decomposition for a `Q1Space`; terms, boundary conditions, integrators and
solvers are unchanged:

```julia
space = Q1Space(grid; mass=:consistent)       # or mass=:lumped
u     = Field(:u, space)                      # unknowns at the (N+1)^D nodes
prob  = FieldProblem(u, bcs, (Diffusion(x -> 1 + x[1], space), Source(1.0)))
```

- **Weak form:** M du/dt = −K u + ∫ f φ + ∮_Neumann κ g φ, with
  - M_ij = ∫ φ_i φ_j (mass matrix)
  - K_ij = ∫ κ ∇φ_i·∇φ_j (stiffness matrix)
  
  The θ-method solves J δ = −R with J = αM + βK, using the same CG solver as the FV code.
- **Boundary conditions:**
  - Dirichlet is *essential*: nodal values are set directly, and those rows of J are identity.
  - Neumann is *natural*: it appears as a boundary integral in F.
  - There are no ghost cells.
- **Mass matrix:** `:consistent` (exact M) or `:lumped` (row sums, diagonal). Lumped is
  cheaper and makes forward Euler fully explicit.
- **Loads:** f is interpolated at the nodes and integrated with the space's mass matrix.
- **Matrix-free, node-centric:**
  - Each work-item computes one node's row by gathering from the 2^D elements around it.
    That avoids the race condition of element loops, where elements share nodes.
  - Interior nodes with constant κ use the pre-assembled 3^D-point stencil (9 points in
    2D, 27 in 3D).
  - Boundary nodes and element-wise κ use the general element gather.

**The mesh is implicit.** Elements are the grid cells and nodes are their corners, so the
nodes of element E are simply E + {0,1}^D. No connectivity table or mesh file is
stored, and kernels need no mesh arrays. Unstructured meshes (e.g. from Gmsh) would add
explicit node coordinates, element-to-node connectivity, boundary tags, per-element
Jacobians, and graph colouring or atomics for GPU assembly. That's a larger step, worth
taking only if the lab's geometry needs it.

**Accuracy vs FV on the same grid** (2D MMS, L2 error):

| N | FV | Q1 |
|---|---|---|
| 32 | 4.018e-4 | 4.014e-4 |
| 64 | 1.004e-4 | 1.004e-4 |
| 128 | 2.510e-5 | 2.510e-5 |

Both are second order. The accuracy gain comes with higher order (Q2: third order); see
the study in the project notes.

**Cost vs FV on CPU** (Float64, 2 cores, about 260k unknowns):

| Case | Operator, Q1/FV | CG iteration, Q1/FV |
|---|---|---|
| 2D | 4.0× | 1.5× |
| 3D | 7.4× | 2.1× |

That's the extra arithmetic of a 9/27-point stencil with mass and stiffness, against
FV's 5/7-point stencil.

## Running on a GPU

Pick the backend when building the decomposition; nothing else changes:

```julia
using DiffusionSolver
import CUDA          # `import`, not `using`: CUDA.jl exports its own `CG`, which clashes with ours
decomp = SerialDecomposition(grid; backend=CUDA.CUDABackend())
```

One-time setup and a CPU-vs-GPU correctness check plus benchmark (in WSL, repo root):

```bash
julia --project=@gpu -e 'using Pkg; Pkg.develop(path="."); Pkg.add("CUDA")'
julia --project=@gpu benchmark/gpu_check.jl
```

**Rule for user functions.** Boundary data `g(x, t)`, sources `f(x, t)` and coupling
functions run *inside* kernels. They may use plain math and capture numbers, tuples, or
`const` globals. They may not read non-`const` globals, arrays on the host, or `Dict`s. The
CPU backend compiles kernels the same way, so violations show up as an `InvalidIRError` on
CPU too, before you ever reach the GPU. (`set!` initial conditions and `κ(x)` are evaluated
on the host and have no restriction.)

## Architecture

| File | Responsibility | Knows about parallelism? |
|---|---|---|
| `grid.jl` | global geometry (`N`, `lo`, `hi`, `h`) | no |
| `decomposition.jl` | which cells this process owns; **all communication**; compute backend | **yes, and only here** |
| `kernels.jl` | kernel launch helper; fused device reductions | backend-specific reduction (CPU loop vs GPU tree) |
| `fields.jl` | scalar field with ghost layers; reductions over owned cells | through `global_sum` only |
| `boundary_conditions.jl` | Dirichlet/Neumann through ghost cells | asks `is_physical_boundary` |
| `terms.jl` | physics: `Diffusion`, `Source`, `LinearReaction`, `FieldCoupling` | no |
| `operators.jl` | matrix-free `F(u)`, linearisation `F'(v)`, `J = αI − βF'` | no |
| `linear_solvers.jl` | fused Jacobi-preconditioned CG | through `interior_reduce2` only |
| `time_integration.jl` | θ-method (forward Euler / CN / backward Euler) | no |
| `problem.jl` | `FieldProblem`, `MultiPhysicsProblem` (partitioned) | no |
| `q1.jl` | Q1 Galerkin FE: `Q1Space`, element matrices, node-centric gather, essential/natural BCs | MPI: halo of ghost nodes and element data |
| `io.jl` | legacy VTK output (serial; cell data for FV, point data for Q1) | yes (needs a parallel writer later) |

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

## Advection

The `Advection` term adds transport by a given divergence-free (incompressible) velocity
`a`, as the conservative flux `-∇·(a u)`. It is built in three phases; **Phases A and B are done**.

```julia
a    = (1.0, 0.5)                              # constant tuple, or a(x,t) -> NTuple{D}

# explicit advection (IMEX with implicit diffusion), CFL-limited — uses CG
prob = FieldProblem(u, bcs, (Diffusion(0.1), Advection(a, Limited()), Source(f)))
mp   = MultiPhysicsProblem(prob; integrator=BackwardEuler())

# implicit advection (unconditionally stable), non-symmetric — uses GMRES
prob = FieldProblem(u, bcs, (Diffusion(0.1), Advection(a, Central2(); implicit=true), Source(f));
                    linsolver=GMRES())
```

**Phase A — explicit advection (done).** Face-flux finite-volume schemes, treated
explicitly. With implicit diffusion a θ-step is then IMEX (**im**plicit diffusion,
**ex**plicit advection): unconditionally stable in diffusion and limited only by the
advective CFL `Δt · Σ_d |a_d|/h_d ≤ 1`, not by the diffusive `h²` limit. The operator `J`
stays symmetric, so the existing CG is untouched.

| scheme | order | property | ghost layers |
|---|---|---|---|
| `Upwind1()` | 1 | monotone, diffusive | 1 |
| `Central2()` | 2 | oscillatory for cell Péclet > 2 | 1 |
| `Limited()` | 2 | van Leer MUSCL, TVD (monotone) | 2 |

Higher-order schemes need two ghost layers: build the decomposition with
`SerialDecomposition(grid; ghost_width=2)` (the `FieldProblem` constructor checks this).
`fill_face!` fills every ghost layer by extrapolating the BC's linear profile outward.

**Phase B — implicit advection (done).** With `implicit=true` the term enters the implicit
operator `J = αM − βL` through `jvp!`/`add_diagonal!`, removing the advective CFL (and
letting a steady solve reach the right fixed point, where an explicit term would be absent
from `J`). The linearisation is non-symmetric, so a **GMRES(m)** solver (restarted, right
Jacobi preconditioning, CGS2 orthogonalisation) is added; `FieldProblem` refuses CG for such
a problem and directs it to `GMRES()`. GMRES is chosen over BiCGStab for robustness across
the Péclet range — it minimises the true residual and cannot break down (verified converging
from cell Péclet ≈ 0 to ≈ 220). `Upwind1`/`Central2` are linear, so one Newton step is exact;
the nonlinear `Limited` flux uses the upwind Jacobian as a deferred correction (set
`nonlinear_maxiter > 1`), converging to the same TVD solution. The velocity is taken steady
(evaluated at `t=0`) in the Jacobian; a time-dependent velocity is corrected by Newton.

**Phase C — finite elements (steady, done).** The Q1 Galerkin advection operator
`C_ij = ∫ φ_i (a·∇φ_j)` for a constant divergence-free velocity, plus **SUPG** stabilisation
`S_ij = ∫ τ (a·∇φ_i)(a·∇φ_j)` with the optimal `τ = (h/2|a|)(coth Pe^h − 1/Pe^h)`
(Brooks & Hughes, 1982). Written as FE schemes for the existing `Advection` term —
`Advection(a, Galerkin())` and `Advection(a, SUPG(κ))` — built node-centrically like K and M,
non-symmetric so solved with GMRES. Unstabilised Galerkin oscillates for cell Péclet > 2 (it
reproduces the MECE E6106 HW2 Pe = 20 reference, `min u = −3.2787`); SUPG is nodally exact in
1D at any mesh, and second order in a 2D MMS (`Advection(a, SUPG(κ; source=f))` includes the
consistency load `∫τ(a·∇φ)f`). Steady and constant-velocity, 1D/2D (3D untested); the
transient SUPG mass is the remaining Phase C work. See `docs/phase_c_supg_spec.md`.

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
| Fused CG vs textbook PCG | identical iterations | same iterations, solution to 1e-10 |
| Device reductions (incl. GPU kernel path on CPU) | exact sums | pass |
| Single precision (Float32) MMS | 2 | 2.00 |
| Q1 operator vs independently assembled sparse M, K | exact | agree to 1e-12 |
| Q1 steady MMS: 2D, 3D, element-wise κ, natural Neumann, reaction | 2 | 2.00 |
| Q1 Gaussian, CN, consistent / lumped mass | 2 | 2.00 / 2.00 |
| Q1 temporal order BE / CN | 1 / 2 | pass |
| Q1 conservation (zero flux), coupling, forward Euler with lumped mass | – | pass |
| Multigrid: R = Pᵀ/2^D, symmetric positive definite V-cycle | exact | pass |
| MG-CG iterations independent of N (2D, 3D) | constant | 8 / 9 |
| MG-CG vs Jacobi-CG solution; MMS order; transient conservation | – | pass |
| Advection operator order, upwind / central (2D, 3D) | 1 / 2 | 1.00 / 2.00 |
| Advection operator order, van Leer MUSCL (interior) | 2 | 2.00 |
| Multi-layer ghost fill (2 layers, Dirichlet & Neumann) | exact | pass |
| Upwind translation of a smooth bump (end-to-end) | 1 | ~1.0 |
| Upwind / limited monotonicity (no new extrema, TVD) | – | pass |
| IMEX CFL limit applied under implicit (BE) diffusion | – | warns |
| Advection–diffusion steady state by IMEX marching | – | pass |
| GMRES vs CG on an SPD operator | identical | agree to 1e-9 |
| GMRES on −κΔ+a·∇, cell Péclet 0 → 220 (upwind, central) | converge | pass |
| Steady convection–diffusion MMS, implicit central + GMRES | 2 | 2.00 |
| Implicit-GMRES steady = explicit-IMEX-marched steady | – | agree to 1e-6 |
| Implicit advection removes the advective CFL (50× CFL step) | – | stable, no warning |
| Implicit Limited deferred correction = explicit Limited steady | – | agree to 1e-5 |
| FieldProblem refuses CG for implicit advection, accepts GMRES | – | pass |
| Q1 Galerkin advection operator vs independent assembly (1D, 2D) | exact | agree to 1e-16 |
| Q1 Galerkin HW2 Pe=20: reproduces the Galerkin oscillation (min u) | −3.2787 (FEniCSx) | −3.2787 |
| Q1 SUPG stabilised operator (C+S) vs independent assembly (1D, 2D) | exact | agree to 1e-12 |
| Q1 SUPG nodal exactness, 1D Pe=20, every mesh (cures oscillation) | machine precision | < 1e-10 |
| Q1 SUPG steady 2D MMS (with consistency source load) | 2 | 1.97 → 2.00 |

## Performance work (steps 1–2: GPU port and CG fusion)

Stencil solvers are memory-bound, so time ≈ bytes moved. Two changes target that:

- **One pass for the implicit operator.** The first implicit term writes
  `out = αv − βLv` directly (read `v`, write `out`); earlier versions used three passes.
- **Fused PCG.** The update `x += αp`, `r −= αAp` computes `r·r` and `r·M⁻¹r` in the same
  pass, `z = M⁻¹r` is never stored, and the direction update is one kernel. That makes
  15 array passes per iteration instead of 24. The two sums per update also mean one
  `Allreduce` instead of two once MPI is in.
- **Reductions.** GPUs use a grid-stride loop followed by a shared-memory tree. On CPU the
  same kernel is slow, because barriers between emulated work-items are expensive, so CPU
  reductions use a threaded Julia loop instead.
- **No host round-trips in CG.** A per-kernel profile on an RTX 3070
  (`benchmark/profile_cg.jl`) showed every kernel within about 5% of its bandwidth limit
  at best, but the GPU idle 16% of the time. Each iteration copied two dot products to the
  CPU to form α and β, which stalled the GPU. Now:
  - the dot products, α and β stay in a small device array, and the reduction kernels form
    α and β on the GPU;
  - the host checks convergence only every `check_every` iterations (default 10 on GPUs,
    1 on CPU);
  - every iteration's residual is recorded on the device, so the reported iteration count
    is unchanged (`SolveStats.iterations`), while `SolveStats.performed` counts the few
    extra iterations actually run.

`benchmark/bench_kernels.jl D N [cpu|cuda] [f64|f32]` reports time and effective
throughput T_eff for the operator and for one CG iteration.

Development container, 2 CPU cores, Float64:

| Case | Version | Operator apply | CG iteration |
|---|---|---|---|
| 2D 1024² | v0.1 serial loops | 2.20 ms | 8.73 ms |
| 2D 1024² | v0.2 KernelAbstractions + fused CG | 0.83 ms | 4.67 ms |
| 3D 96³ | v0.1 serial loops | 2.13 ms | 8.35 ms |
| 3D 96³ | v0.2 KernelAbstractions + fused CG | 0.89 ms | 4.40 ms |

That is about 2.5× faster for the operator and 1.9× for CG on CPU. GPU numbers come from
`benchmark/gpu_check.jl`.

**Next fusion steps:**
- Compute `p·Ap` inside the stencil kernel, bringing CG to 13 passes per iteration.
- Use pipelined (Chronopoulos–Gear) CG to get one reduction per iteration.
- Multigrid preconditioning, if the iteration counts at the target Δt call for it.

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
8. **GPUs across ranks.** Kernels already run on GPUs. For multi-GPU, the halo slabs live in
   device memory: with CUDA-aware MPI, pass device buffers to MPI directly; otherwise,
   stage them through host buffers. Pick one GPU per rank with `CUDA.device!(local_rank)`.
   ImplicitGlobalGrid.jl is a good reference for doing this efficiently.

## Comparing against the lab solver: things to find out

- What discretisation does it use (FD, FV or FE), and is it cell- or node-centred?
- How does it impose boundary conditions?
- What time integrator does it use, and with what Δt?
- What linear solver, preconditioner and tolerance does it use?
- Which error norm does it report?
- Is it parallel, and how (threads, MPI, GPU)?

To make the comparison fair, both solvers need the same mesh, the same tolerance, the same
hardware, and the same exact solution.

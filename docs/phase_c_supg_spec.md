# Phase C — Q1 Galerkin advection + SUPG (specification)

Status: **planned**. This document specifies the work for the course project
(MECE E6106, "FEA on Fluids") and for the `Advection` roadmap's Phase C. It is the
contract the implementation and tests must meet. Written 2026-12-17.

## 0. Scope (decided)

- **Steady only.** Galerkin and SUPG-stabilised steady advection–diffusion. The transient
  SUPG mass matrix is explicitly **out of scope** for this deliverable (it remains the
  second half of Phase C on the roadmap, to be done later).
- **Dimensions: 1D and 2D only.** 3D is **out of scope** here. The kernels are written
  dimension-generically (as the rest of the solver is), so 3D is a later verification-time
  addition with no new mathematics, but it is **not** built, tested, or claimed in this
  phase. Any 3D advection+SUPG result is deferred.
- The velocity `a` is assumed **divergence-free** (incompressible), consistent with the
  existing `Advection` term.

## 1. Why this satisfies the project requirements

| Project requirement | How Phase C meets it |
|---|---|
| Finite elements | Q1 Galerkin FE (`q1.jl`), already verified 2nd order for diffusion. |
| Advection-dominated / advection–diffusion | HW2 Problem 2: steady advection–diffusion, global Péclet = 20. |
| **Stabilized finite elements (preferred)** | **SUPG** — the rubric's preferred formulation. |
| Literature review | SUPG lineage (see §6). |
| Open-source FE library from homework | **FEniCSx** HW2 P2 is the validated reference oracle; DiffusionSolver.jl is the custom solver (accepted by the instructor as the programming component). |

The reference case (HW2 P2) is 1D on the interval `[0,1]`, `a·u_x = κ·u_xx`, `a=1`,
`κ=0.05` (Pe = 20), Dirichlet `u(0)=0`, `u(1)=10`. The homework *demonstrates* that plain
Galerkin oscillates when the cell Péclet `Pe^h = a h / κ > 2`; it never implements the cure.
Phase C implements the cure (SUPG) and shows it on that case and on a 2D generalisation.

## 2. Mathematical specification

Strong form (convective, as in the course notes, Lectures 4–5):

    a·∇u − ∇·(κ∇u) = f

**Galerkin weak form** (convective form; no boundary flux term appears because `a` is
divergence-free and we weight `a·∇u` directly):

    ∫ w (a·∇u) dΩ  +  ∫ κ ∇w·∇u dΩ  =  ∫ w f dΩ   (+ existing Neumann/Diffusion terms)

New operator — the **advection matrix**

    C_ij = ∫ φ_i (a·∇φ_j) dΩ = Σ_d a_d C_ij^(d),   C_ij^(d) = ∫ φ_i ∂_d φ_j dΩ.

`C` is **non-symmetric** ⇒ `is_symmetric = false` ⇒ solved with the existing **GMRES**.

Each `C^(d)` is a tensor product of 1D factors, exactly as `q1_reference` builds K and M:
the 1D gradient–mass matrix (note: **independent of h**)

    G = (1/2) [ -1  1 ; -1  1 ]            (G_ab = ∫ N_a N_b' dξ·(dx/dξ)·(dξ/dx) = ∫ N_a dN_b)

tensored with the 1D consistent mass `Mm = (h/6)[2 1; 1 2]` in the other directions:

    C^(d) = G_d ⊗ ( ⊗_{e≠d} Mm_e ).

**SUPG stabilisation.** Replace the test function w → w + τ (a·∇w). The added terms are

    S_ij  = Σ_E ∫_E τ (a·∇φ_i)(a·∇φ_j) dΩ           (into the operator)
    b_i  += Σ_E ∫_E τ (a·∇φ_i) f dΩ                 (into the load)

Key simplification for Q1/linear elements with constant κ: linear and bilinear shape
functions have **zero pure second derivatives**, so the strong-form diffusion residual
`−∇·(κ∇u_h)` vanishes element-wise and the SUPG residual reduces to
`τ (a·∇w)(a·∇u − f)`. In 1D this is exactly a streamline artificial diffusion of amount
`κ̄ = τ a²`. (If variable κ or Q2 are ever added, the full residual must be restored.)

`S` expands via the same tensor-product factors:

    S_ij = τ Σ_d Σ_e a_d a_e ∫ ∂_d φ_i ∂_e φ_j dΩ.

Diagonal (d=e) parts are stiffness-like; cross (d≠e) parts use ∫ ∂_d N_i ∂_e N_j, also
tensor-product constructible. `S` is **symmetric**, but it is added to the non-symmetric
`C`, so the assembled operator is non-symmetric overall.

**Stabilisation parameter** (optimal / "doubly asymptotic", Hughes):

    τ = (h / (2|a|)) · ( coth(Pe^h) − 1/Pe^h ),   Pe^h = |a| h / (2κ).

This τ makes the 1D linear-element SUPG solution **nodally exact**. In 2D on a structured
grid, use the element length along the streamline (or a per-direction Pe^h); document the
exact choice in code. τ is a function of κ, |a|, h → computed on the **host** (like κ),
never inside a kernel from host data.

## 3. Implementation specification (exact touchpoints)

1. **FE advection schemes.** Add `Galerkin()` and `SUPG()` scheme types (FE analogues of the
   FV `Upwind1`/`Central2`/`Limited`). Reuse the existing `Advection` struct by giving it
   `Q1Context` methods, so usage mirrors FV:

       Advection(a, Galerkin())      # plain Galerkin (will oscillate at Pe^h > 2)
       Advection(a, SUPG())          # stabilised

2. **Reference entries in `q1.jl`.** Add `q1_advection_entries(a, b, h, avel)` returning
   `C_ab + S_ab`, computed **arithmetically from the 1D factors** — do NOT build a
   run-time-indexed table. (CLAUDE.md: run-time tuple indexing spills to local memory and
   made the Q1 operator ~100× slower on GPU. See `q1_entries` for the pattern.)
   For a **constant** `a`, assemble a non-symmetric 3^D nodal stencil (like `SK`/`SM`) for an
   interior-node fast path.

3. **Kernels.** Mirror `q1_kernel!` (general node-centric gather, any node, element-wise
   coefficient) and a constant-`a` stencil fast path. Provide the **threaded CPU-loop**
   method too (CLAUDE.md: KA's CPU backend is slow on tuple-heavy kernels; the GPU kernel
   path is exercised on CPU via `invoke` in the tests). Hoist branches out of hot loops.

4. **τ and velocity as kernel coefficients.** Compute τ on the host; pass τ and the velocity
   components **converted to the field eltype** — a Float64 τ or `a` in a Float32 kernel
   silently promotes everything to slow FP64 (CLAUDE.md). A functional `a(x,t)` runs inside
   kernels: no host arrays / Dicts / non-const globals; must be isbits-friendly.

5. **Term interface.** Implement `rhs!`, `jvp!` (Galerkin + SUPG are linear in u ⇒ exact in
   one Newton step), `add_diagonal!`, `is_implicit = true`, `is_symmetric = false`,
   `required_ghost_width` (1 is enough for the nodal gather). The SUPG load `b_i` goes into
   `rhs!`.

6. **Reuse, no new machinery:**
   - **Solver:** GMRES already handles the non-symmetric operator; `FieldProblem` already
     refuses CG for `is_symmetric = false` and directs to `GMRES()`.
   - **BCs:** Dirichlet (essential) and Neumann (natural) already implemented in `q1.jl`.
   - **atol:** `atol_scale(::Q1Space) = √V` is already correct for the weak-form residual.
   - **Mass hooks / integrator:** unchanged (steady solve uses α=0, β=1).

## 4. Verification / acceptance specification

All of the following must pass and ship **with** the feature. `Pkg.test()` must stay green
(currently 479 tests). Add the passing rows to the README verification table.

| # | Test | Expected |
|---|---|---|
| 1 | Assembled C (and C+S) vs an independently built sparse matrix | agree to ~1e-12 |
| 2 | **Plain Galerkin reproduces HW2 oscillations** for Pe^h > 2 (nodal wiggles) | matches HW2 `part_a`/`part_b` qualitatively |
| 3 | **SUPG nodal exactness, 1D, optimal τ, Pe = 20** | nodal error → machine precision |
| 4 | **Steady MMS, 2D advection–diffusion, Q1 + SUPG** | 2nd-order L2 (SUPG is consistent) |
| 5 | SUPG monotone at Pe = 20 (no new extrema) vs oscillatory Galerkin | no overshoot |
| 6 | Cross-check vs **FEniCSx HW2 P2** nodal values and vs the **FV** steady state | agree to tolerance |

3D is NOT tested in this phase (out of scope, §0).

## 5. Deliverables

- Code: the FE `Advection` schemes + tests above, green `Pkg.test()`, README table updated.
- Figures: Galerkin vs SUPG vs exact at Pe = 20 (1D); 2D MMS convergence; FEniCSx-vs-solver
  overlay. Place run outputs under `results/`.
- Literature review (§6).

## 6. Literature review anchors

- Brooks & Hughes (1982), *Streamline upwind/Petrov–Galerkin formulations for convection
  dominated flows* — the origin of SUPG.
- Hughes et al. — the optimal / doubly-asymptotic τ and nodal exactness in 1D.
- Donea & Huerta, *Finite Element Methods for Flow Problems* — textbook treatment.
- Course Lectures 4–5 — the Pe^h > 2 oscillation theory already worked out in HW2.

## 7. Explicit non-goals (this phase)

- Transient / time-dependent SUPG and the SUPG mass matrix.
- 3D advection + SUPG.
- Variable κ or Q2 elements in the SUPG residual (the §2 element-residual simplification
  assumes constant κ and Q1).
- Non-rectangular / unstructured geometry (the solver is Cartesian by design; the HW2
  reference is a box, so this does not arise). **Planned as future work — see §8.**

## 8. Future work: non-rectangular / "odd" geometry

Recorded intent (2026-12-17): extend the solver to handle non-rectangular / complex domains
(L-shapes, channels with obstacles, curved boundaries — anything beyond an axis-aligned box),
so that the FE and SUPG machinery can run on the kind of meshes a FEniCS/Gmsh workflow
produces. This is a deliberate, sizeable future effort, **not** part of the current steady
Phase C, and it does not block the course project (whose reference cases are all boxes).

Why it is a real step (today the mesh is *implicit*: elements are grid cells, nodes are their
corners, no connectivity stored — see README "The mesh is implicit"). Odd geometry needs,
roughly:

- **An explicit mesh**: node coordinates, element→node connectivity, boundary-facet tags,
  read from a mesh file (e.g. Gmsh `.msh`) or generated. A new decomposition/space type
  (say `UnstructuredQ1Space`) implementing the same `AbstractDecomposition` interface as
  `Q1Space`, so terms, BCs, integrators and solvers stay unchanged.
- **Per-element geometry**: an isoparametric map with a per-element Jacobian and quadrature,
  replacing the single analytic reference element. Element matrices (K, M, C, S) become
  quadrature loops over mapped gradients instead of the closed-form tensor-product entries.
- **Assembly without the node-centric shortcut**: with an unstructured connectivity the
  "gather 2^D surrounding elements" trick no longer applies; use element loops with graph
  colouring or atomics for a race-free GPU scatter.
- **Boundary conditions on tagged facets** rather than the six faces of a box; SUPG τ from a
  real per-element length (e.g. streamwise element size from the mapped geometry).
- **Verification**: re-run MMS on a non-trivial domain and compare against FEniCS on the same
  mesh.

Design principle to preserve: keep all of this behind the existing decomposition/space
interface so the physics terms (including the Phase C advection + SUPG) are reused verbatim.

# DiffusionSolver.jl: notes for Claude Code

Research code for Shouvik Roy (Columbia CBRL): a modular, matrix-free 2D/3D diffusion solver
in Julia, built to be compared against an existing lab solver. Goals: multiphysics, modular,
parallel (GPU now, MPI next, lab cluster later). README.md has the full architecture,
verification table and roadmap.

## Environment (this machine)
- WSL2 Ubuntu, Julia 1.13 via juliaup, repo at `~/projects/DiffusionSolver`
- GPU: RTX 3070 8 GB. FP64 runs at 1/64 rate, so Float64 stencils are compute-limited here;
  Float32 shows memory efficiency. Measured copy bandwidth ≈ 401 GB/s (the T_eff ceiling).
- `julia --project=.` is the package env (CPU only). `julia --project=@gpu` has CUDA,
  KernelAbstractions and this repo `Pkg.develop`ed: use it for anything GPU.
- Load CUDA with `import CUDA`, never `using CUDA`: CUDA exports its own `CG`, which clashes.
- A system CUDA 12.5 toolkit exists; run GPU Julia with `LD_LIBRARY_PATH=` cleared, or CUDA.jl
  may load mismatched libraries.

## Commands
- Tests (CPU, ~1 min, must stay green): `julia --project=. -e 'using Pkg; Pkg.test()'` (479 tests)
- CPU vs GPU check + throughput: `julia --project=@gpu benchmark/gpu_check.jl`
- Throughput sweep to CSV: `julia --project=@gpu benchmark/sweep.jl cuda results/<name>.csv 3`
- Per-kernel GPU profile of CG: `julia --project=@gpu benchmark/profile_cg.jl [D N f64]`
- Long runs: start them inside `tmux` so they survive disconnects.

## Code map (src/)
grid → decomposition (ALL parallelism + compute backend) → kernels (launch + fused reductions)
→ fields → boundary_conditions → terms (physics as a tuple of terms) → operators (matrix-free
J = αM − βL, mass-matrix hooks) → linear_solvers (fused device-resident PCG; GMRES(m) for
non-symmetric operators) →
time_integration (θ-method) → problem (Newton residual form, partitioned multiphysics) →
q1.jl (Q1 Galerkin FE via Q1Space) → io (VTK).
FV uses SerialDecomposition; FE uses Q1Space. Same terms, BCs, solver.

## Conventions and lessons (follow these)
- Every change keeps `Pkg.test()` green; new features come with MMS/convergence tests.
- User functions in BCs/sources/couplings run inside kernels: no non-const globals, no
  host arrays/Dicts. The KA CPU backend compiles like a GPU and catches this as InvalidIRError.
- Kernel arguments must be isbits (no allocation, no `collect` inside kernels).
- Scalars passed to kernels are converted to the field eltype (a Float64 κ in a Float32
  kernel silently promotes everything to slow FP64).
- CPU backend: barriers and tuple-heavy kernels are slow under KA's CPU (POCL) backend, so
  reductions and the Q1 27-point stencil have plain threaded-loop CPU methods; the GPU kernel
  path is tested on CPU via `invoke` (see tests). Hoist branches out of hot loops.
- CG keeps α, β and dot products on the device; the host checks convergence every
  `check_every` iterations (auto: 10 GPU, 1 CPU). Compare iteration counts only with equal
  `check_every`.
- CG `atol` bounds the L2 norm of the residual as a density (`atol_scale(decomp)`: 1/√V for
  FV, √V for Q1's weak-form residuals), so it is mesh- and discretisation-independent. A new
  discretisation must define `atol_scale`, or its solves stop at the wrong level.
- Benchmarks on this desktop are noisy (display, browser, clocks): report medians, quote
  best times alongside, and run with GPU-heavy apps closed.

## Status
Done: FV solver; KernelAbstractions GPU port (CPU/GPU agree to ~1e-15); fused CG (15 array
passes/iteration) with device-resident scalars; Q1 Galerkin FE (matches independently
assembled M, K to 1e-12; second order; same accuracy as FV on the same grid); Q1 GPU
slowdown fixed by computing element-matrix entries arithmetically (no run-time tuple
indexing in kernels: it spills to local memory on GPUs); geometric multigrid
preconditioner for FV (`CG(preconditioner=Multigrid())`, 8–9 iterations at any mesh size)
and for Q1 (nodal bilinear transfers, R=Pᵀ full-weighting; `CG(preconditioner=Multigrid())`
for symmetric diffusion and `GMRES(preconditioner=Multigrid())` for the non-symmetric SUPG
operator; flat ~10 iterations at any mesh — Q1 SUPG N=160 drops 2.76 s → 0.12 s, ~4× faster
than FEniCSx; `coarsen_term(::Advection)` rediscretises per level, SUPG τ follows the grid h);
finite-volume advection (`Advection` term, `Upwind1`/`Central2`/`Limited` van Leer MUSCL;
multi-layer ghost fill): explicitly (`implicit=false`, IMEX with implicit diffusion,
CFL-limited, CG stays valid — Phase A) or implicitly (`implicit=true`, unconditionally
stable — Phase B); restarted GMRES(m) for the resulting non-symmetric operator (right
Jacobi precond, CGS2 orthogonalisation, true-residual stopping; verified cell Péclet
0 → 220). Linear schemes have an exact `jvp!`; `Limited` uses the upwind Jacobian as a
deferred correction (needs `nonlinear_maxiter>1`). The implicit Jacobian evaluates the
velocity at t=0 (exact for a steady velocity; Newton corrects a time-dependent one).
Not yet: Q1 GPU results; GPU timing of multigrid (Q1 multigrid should suit the GPU — flat,
bandwidth-bound V-cycle + Float32 — but untested there); variable-κ Q1 coarsening; red-black
Gauss–Seidel smoother; MPI backend (`MPIDecomposition`, which Shouvik wants to write himself
with guidance); Q2 elements; comparison with the lab solver.
Advection roadmap: Phase A (explicit FV) and Phase B (implicit FV + GMRES) done.
Phase C (Q1 FE advection): steady Galerkin + SUPG done — `Advection(a, Galerkin())` and
`Advection(a, SUPG(κ))` FE schemes (constant velocity, 1D/2D, 3D untested); C and C+S match
independent assembly to 1e-12/1e-16; Galerkin reproduces the HW2 Pe=20 oscillation
(min u = −3.2787 vs the course's FEniCSx reference), SUPG is nodally exact in 1D at any mesh
with optimal τ; solved with GMRES. SUPG source load done (`SUPG(κ; source=f)` adds the
consistency term `∫τ(a·∇φ)f`), 2D steady MMS is 2nd order. Still to do in Phase C: the
transient SUPG mass (and 3D). Spec: `docs/phase_c_supg_spec.md`. The project (course MECE E6106) is
this FE advection-diffusion with SUPG, validated against the FEniCSx HW2 case; the custom
solver is the accepted programming component.
Velocity is assumed divergence-free (incompressible). Phase A is intended for a project
presentation.

## Git
Remote: github.com/shouvikrroy/DiffusionSolver (private). Commit with clear messages and push
when a change is complete and tested. Results of runs go under `results/`.

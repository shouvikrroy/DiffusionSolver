# Multicore CPU: the Q1 SUPG solver does not scale with Julia threads

Steady Q1 advection–diffusion (a=(1,0.5), κ=0.05, hot-inflow/cold-outflow walls), GMRES
+ right-Jacobi, rtol 1e-9, Float64, BLAS pinned to 1 thread. Median of 3 warm solves on
the RTX-3070 desktop (16 physical cores). Data: `three_way.csv` (1 thread),
`fe_cpu_mt4.csv`, `fe_cpu_mt8.csv`.

| JULIA_NUM_THREADS | Galerkin N=160 (ms) | SUPG N=160 (ms) |
|---:|---:|---:|
| 1 (baseline) | **1998** | **2761** |
| 4 | 3253 | 3270 |
| 8 | 3143 | 3292 |

Iteration counts are identical across thread counts (Galerkin 86/194/609 at N=40/80/160,
SUPG 85/194/605) and the 8-thread solution matches the single-thread one to 1.7e-15 — so
this is purely a timing result, not a correctness one.

**More cores make it slower, and flat from 4→8.** Why:

1. **Fine-grained spawn overhead.** Only the Q1 interior stencil and the fused reductions
   are threaded, and each spawns a task set and joins on *every* operator apply and *every*
   dot/norm. A single N=160 solve does ~600 GMRES iterations, each with several applies and
   reductions — tens of thousands of `@spawn`/`fetch` cycles whose overhead dwarfs the
   memory-bound work they split.
2. **Amdahl.** The bulk of GMRES — the vector updates and Gram–Schmidt (`interior(V) .= …`)
   — are plain single-threaded broadcasts. Threading only part of the loop caps any speedup.
3. **Memory-bound.** The stencil apply is bandwidth-limited; 8 cores on one memory controller
   contend rather than scale.

**Conclusion:** multithreading is not the lever for this iterative matrix-free solver. The
lever is algorithmic — a **Q1 geometric multigrid preconditioner** to cut the ~600 GMRES
iterations (which multiply the expensive per-apply cost) down to O(10), as the FV multigrid
already does. GPU-at-scale in Float32 is the second lever.

(Prerequisite fixed first: the threaded CPU paths had an index-shift bug that returned
garbage at >1 thread — commit `3f57bf2`. These numbers are post-fix.)

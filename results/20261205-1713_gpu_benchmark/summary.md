# GPU benchmark, 2026-12-05 17:13 (RTX 3070)

Commit `c25b830` (tree `9650b10a`): `ea99622` + the two patches from `q1fix-and-multigrid.mbox`
(Q1 arithmetic element-matrix fix, geometric multigrid). Julia 1.13.4, driver 610.88.
GPU ran at 1995–2025 MHz boost, 51–66 °C during the large runs (no throttling seen).
Files: `env.txt`, `tests.txt`, `gpu_check.txt`, `sweep.csv`, `sweep_log.txt`, `progress.log`, `run.sh` (runner).
Wall time: tests 64 s, gpu_check 164 s, sweep 89 s. No configuration failed or ran out of memory.

## 1. Tests and CPU vs GPU agreement

- `Pkg.test()`: **404 / 404 passed** (55 s). MG-CG iterations: 2D [8, 8, 8, 8], 3D [9, 9, 9].
- CPU vs GPU (coupled 2-field problem, variable κ, mixed BCs, CN), all **OK**:

| case | rel. diff u | rel. diff v | CG its CPU (u,v) | GPU (u,v) |
|---|---|---|---|---|
| FV 2D N=128 | 4.4e-16 | 1.9e-15 | (182, 63) | (182, 63) |
| FV 3D N=32  | 9.4e-16 | 5.9e-16 | (53, 20)  | (53, 20)  |
| Q1 2D N=128 | 1.7e-15 | 2.1e-14 | (36, 0)   | (36, 0)   |
| Q1 3D N=32  | 1.3e-15 | 1.2e-15 | (10, 0)   | (10, 0)   |

The Q1 `v` count of 0 is explained in §5.1. It is not a CPU/GPU disagreement.

## 2. Q1 operator vs FV

Operator apply, median of the 3 sweep passes (gpu_check best in brackets):

| | FV | Q1 | Q1 / FV |
|---|---|---|---|
| 3D 256³ Float32 | 0.445 ms | **1.70 ms** (1.84) | 3.8× |
| 3D 256³ Float64 | 1.49 ms  | 8.13 ms (7.73) | 5.5× |
| 2D 4096² Float32 | 0.41 ms | 0.56 ms | 1.4× |
| 2D 4096² Float64 | 1.06 ms | 2.58 ms (2.57) | 2.4× |

**Yes, the fix worked.** Q1 3D 256³ Float32 went from ~66 ms to **1.7 ms** (~39× faster). It is now
3.8× FV, which is reasonable for a 27-point stencil against a 7-point one. A full Q1 CG iteration
(3D 256³ F32) takes 4.2 ms against 2.9 ms for FV, only 1.5×, because vector updates dominate CG.

## 3. Multigrid (FV, steady solve, κ = 1 + x, rtol 1e-8, GPU)

| | Jacobi-CG | MG-CG | speed-up | rel. diff |
|---|---|---|---|---|
| 2D N=1024 | 3546 its, 2.529 s | 8 its, 0.074 s | **34.2×** | 1.1e-10 |
| 3D N=128  | 520 its, 0.884 s  | 9 its, 0.128 s | **6.9×**  | 5.6e-10 |

MG-CG iteration counts do not depend on mesh size (8 in 2D, 9 in 3D, at N and N/4, matching the tests).
Each iteration is expensive, though: one MG-CG iteration costs **13× (2D) and 8.4× (3D)** a Jacobi-CG
iteration (9.3 ms vs 0.71 ms; 14.2 ms vs 1.70 ms). That is why the 3D speed-up is much smaller
(see §5.3).

## 4. Sweep: T_eff at the largest size (median of 3 passes, % of 401 GB/s)

| disc | dim, N | precision | operator T_eff | CG-iteration T_eff | spread over 3 passes (op / CG) |
|---|---|---|---|---|---|
| FV | 2D 4096 | Float32 | 327 GB/s (81%) | 358 GB/s (89%) | 18% / 3% |
| FV | 2D 4096 | Float64 | 254 GB/s (63%) | 352 GB/s (88%) | 1% / 6% |
| FV | 3D 256  | Float32 | 301 GB/s (75%) | 341 GB/s (85%) | 4% / 6% |
| FV | 3D 256  | Float64 | 181 GB/s (45%) | 314 GB/s (78%) | 5% / 5% |
| Q1 | 2D 4096 | Float32 | 240 GB/s (60%) | 332 GB/s (83%) | 13% / 5% |
| Q1 | 2D 4096 | Float64 | 104 GB/s (26%) | 273 GB/s (68%) | 6% / 4% |
| Q1 | 3D 256  | Float32 |  80 GB/s (20%) | 239 GB/s (60%) | 9% / 8% |
| Q1 | 3D 256  | Float64 |  33 GB/s (8%)  | 154 GB/s (38%) | 6% / 8% |

Spread = (max − min) / median of the per-pass medians. At the largest sizes it is 1–8%, apart from
the shortest kernel (FV 2D F32 operator, 0.38–0.46 ms) at 18% and Q1 2D F32 at 13%. FV CG reaches
78–89% of copy bandwidth. FV Float64 operators are FP64-compute-limited, as expected on this card.

## 5. Things that surprised me

1. **Q1 `v` solves take 0 CG iterations because the absolute `atol` doesn't scale.** CG stops when
   `|r| <= max(rtol·|b|, atol)`, with `atol = 1e-14` by default. Q1 residuals are in weak form and
   carry a factor of hᴰ (≈ 6e-5 at 2D N=128), so on every step the `v` solve starts with
   |r| ≈ 1e-15–9e-15, already below `atol`, and CG exits without iterating. Reproduced on the CPU
   (`q1_zero_its.jl` in this folder: same problem as `gpu_check.jl`, 5 steps):
   - Q1, atol=1e-14: v its 0,0,0,0,0, initial residual 1.5e-15 … 6.2e-15
   - Q1, atol=0: v its 142,142,141,139,143, final residual ~1e-25
   - Difference in v between the two runs: **2.1e-11** relative, so harmless here.
   FV `v` solves also stop on `atol` rather than `rtol` (residual 9e-15 to 1e-14, 63–78 its).
   This isn't a correctness bug for these runs, but `atol` is not mesh- or discretisation-invariant,
   so FV and Q1 are not stopped by equivalent criteria and Q1's tolerance gets looser as h shrinks.
   One option would be a tolerance relative to an hᴰ-scaled norm, or a default `atol` of 0. I have
   not changed anything.
2. **The Q1 3D operator is far below the bandwidth limit even in Float32** (20%, 1.7 ms against
   0.45 ms for FV). Float64 at 8% can be put down to the 1/64-rate FP64 units: an estimated 27 × 2
   flops/node × 17 M nodes ≈ 0.9 GFLOP, about 2.9 ms at the ~0.3 TFLOP/s FP64 peak, against 8.1 ms
   measured. Float32 has no such excuse, so the 27-point kernel is probably limited by its memory
   access pattern or occupancy. `profile_cg.jl 3 256` on Q1 would be the next step.
3. **The MG V-cycle is costly on the GPU**: 8–13 Jacobi-CG iterations per MG iteration. The coarse
   levels are tiny grids where kernel-launch latency dominates, which hits 3D (only 6.9× overall)
   harder than 2D (34×). Worth profiling before adding red-black Gauss–Seidel.
4. **Pass 1 of the sweep ran its small sizes at idle clocks** (360–465 MHz SM, 5001 MHz memory,
   against 2010 / 6801 MHz later). Pass-1 CG times there are 2–3× the later passes (for example
   FV 3D N=64 F32: 0.356 vs 0.110 / 0.116 ms). The single warm-up call in `measure` does not ramp
   the clocks up. Small-size numbers from pass 1 should be ignored, and a ~1 s busy warm-up before
   timing would fix this. The largest sizes are unaffected (spreads above).
5. Cosmetic: in `gpu_check.txt` the throughput lines appear *before* the "GPU:" line and the
   "Throughput" heading comes last, because stdout to a file is buffered and the lines are flushed
   out of order. The numbers themselves are fine.

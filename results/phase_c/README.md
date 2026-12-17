# Phase C figures — Galerkin vs SUPG (MECE E6106 presentation)

Regenerate:

```bash
julia --project=. examples/supg_showcase.jl                       # writes the CSVs here
/home/aparn/miniforge3/envs/fenicsx/bin/python tools/plot_supg.py  # writes the PNGs here
```

(The figures use the course `fenicsx` conda env's matplotlib — the same toolchain as the
FEniCSx homework.)

| Figure | Case | Message |
|---|---|---|
| `fig_money1d.png` | 1D advection–diffusion, global Pe = 20, N = 8 (cell Pe^h = 2.5) — the HW2 P2 problem | Galerkin oscillates (dips to −1.1); SUPG is nodally exact. |
| `fig_boundary_layer2d.png` | 2D streamwise boundary layer, Pe^h ≈ 7 (hot inflow, cold Dirichlet outflow walls) | **SUPG's strength**: Galerkin overshoots to 2.6 with spurious stripes; SUPG stays ~bounded. |
| `fig_skew2d.png` | 2D skew inflow discontinuity (crosswind internal layer), small κ | **SUPG's limitation**: streamline-only SUPG does *not* remove the crosswind wiggles — motivates discontinuity-capturing (future work). |
| `fig_convergence.png` | 2D MMS, a=(1,0.5), κ=0.1 | Both Galerkin and SUPG are 2nd order; SUPG has a slightly larger constant (unneeded diffusion in this resolved regime). |

Data CSVs (`money1d.csv`, `boundary_layer2d.csv`, `skew2d.csv`, `convergence.csv`) are the raw
solver output, kept so the plots can be re-styled without re-solving.

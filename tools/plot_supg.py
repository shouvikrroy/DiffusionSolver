#!/usr/bin/env python3
"""Render Phase C (Galerkin vs SUPG) presentation figures from the CSVs that
examples/supg_showcase.jl writes. Run with a matplotlib-capable Python, e.g. the
course fenicsx env:

    /home/aparn/miniforge3/envs/fenicsx/bin/python tools/plot_supg.py

Figures are written next to the CSVs, in results/phase_c/.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "results", "phase_c")


def load(name):
    return np.genfromtxt(os.path.join(D, name), delimiter=",", names=True)


def grid(col):
    """Reshape a flat node column (written j-outer, i-inner) to Z[j, i] plus the 1D axes."""
    n = int(round(np.sqrt(col.size)))
    return col.reshape(n, n)


def field_axes(rec):
    n = int(round(np.sqrt(rec["x"].size)))
    x1d = rec["x"].reshape(n, n)[0, :]
    y1d = rec["y"].reshape(n, n)[:, 0]
    return x1d, y1d


# ---------------------------------------------------------------- 1D money plot
def money():
    r = load("money1d.csv")
    xf = np.linspace(0, 1, 400)
    uf = 10 * (np.exp(20 * xf) - 1) / (np.exp(20) - 1)
    fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
    ax.plot(xf, uf, "-", color="0.5", lw=2, label="exact")
    ax.plot(r["x"], r["galerkin"], "o--", color="#c1442e", lw=1.5, ms=7, label="Galerkin (oscillates)")
    ax.plot(r["x"], r["supg"], "s-", color="#2d6a9f", lw=1.5, ms=6, label="SUPG (nodally exact)")
    ax.axhline(0, color="k", lw=0.6, alpha=0.4)
    ax.set_xlabel("x"); ax.set_ylabel("u")
    ax.set_title("1D advection–diffusion, global Pe = 20, N = 8 (cell Pe$^h$ = 2.5)")
    ax.legend(frameon=False)
    save(fig, "fig_money1d.png")


# ----------------------------------------------------------- 2D two-panel field
def two_panel(name, title, note, cmap="viridis"):
    r = load(name + ".csv")
    x1d, y1d = field_axes(r)
    G, S = grid(r["galerkin"]), grid(r["supg"])
    vmin = min(G.min(), S.min()); vmax = max(G.max(), S.max())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True, sharey=True)
    for ax, Z, sub in ((axes[0], G, f"Galerkin  [{G.min():.3f}, {G.max():.3f}]"),
                       (axes[1], S, f"SUPG  [{S.min():.3f}, {S.max():.3f}]")):
        pc = ax.pcolormesh(x1d, y1d, Z, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        ax.set_title(sub); ax.set_xlabel("x"); ax.set_aspect("equal")
    axes[0].set_ylabel("y")
    fig.colorbar(pc, ax=axes, shrink=0.9, label="u")
    fig.suptitle(title, fontsize=12)
    if note:
        fig.text(0.5, -0.02, note, ha="center", fontsize=9, style="italic", color="0.3")
    save(fig, "fig_" + name + ".png")


# ------------------------------------------------------------- convergence plot
def convergence():
    r = load("convergence.csv")
    h = r["h"]
    fig, ax = plt.subplots(figsize=(6.2, 5), constrained_layout=True)
    ax.loglog(h, r["galerkin"], "o--", color="#c1442e", label="Galerkin")
    ax.loglog(h, r["supg"], "s-", color="#2d6a9f", label="SUPG")
    # slope-2 reference
    h0, e0 = h[0], r["supg"][0] * 1.6
    ax.loglog(h, e0 * (h / h0) ** 2, "k:", lw=1.2, label="slope 2 (ref)")
    ax.set_xlabel("h = 1/N"); ax.set_ylabel("L2 error")
    ax.set_title("2D MMS convergence (a=(1,0.5), κ=0.1): both 2nd order")
    ax.legend(frameon=False); ax.grid(True, which="both", alpha=0.25)
    save(fig, "fig_convergence.png")


def save(fig, name):
    p = os.path.join(D, name)
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(p, os.path.join(HERE, "..")))


if __name__ == "__main__":
    money()
    two_panel("boundary_layer2d",
              "SUPG strength — streamwise boundary layer (Pe$^h$≈7): Galerkin overshoots to 2.6, SUPG stays ~bounded",
              "Hot inflow (left+bottom=1), cold Dirichlet outflow walls (right+top=0).")
    two_panel("skew2d",
              "SUPG limitation — crosswind internal layer: streamline-only SUPG leaves crosswind wiggles",
              "u=1 from bottom, u=0 from left; jump at (0,0) advects along y=0.5x. Motivates discontinuity-capturing.")
    convergence()
    print("done")

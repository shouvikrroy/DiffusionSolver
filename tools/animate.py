#!/usr/bin/env python
"""Render the cell-Peclet animations from tools/anim_data.jl output.

    /home/aparn/miniforge3/envs/fenicsx/bin/python tools/animate.py

Writes results/phase_c/peclet1d.gif and layer2d.gif, plus a coarse/fine key-frame PNG for
each (for quick checking). GIFs are written with Pillow (no ffmpeg needed)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "phase_c")
ANIM = os.path.join(ROOT, "anim")


def load_meta(sub):
    m = np.genfromtxt(os.path.join(ANIM, sub, "meta.csv"), delimiter=",", names=True)
    return np.atleast_1d(m)


def frame_path(sub, idx):
    return os.path.join(ANIM, sub, f"frame_{int(idx):02d}.csv")


# ----------------------------------------------------------------------------- 1D
def render_1d():
    meta = load_meta("peclet1d")
    xf = np.linspace(0, 1, 400)
    uex = 10 * (np.exp(20 * xf) - 1) / (np.exp(20) - 1)   # analytic HW2 solution

    fig, ax = plt.subplots(figsize=(7, 4.4))

    def draw(k):
        ax.clear()
        row = meta[k]
        d = np.genfromtxt(frame_path("peclet1d", row["idx"]), delimiter=",", names=True)
        ax.plot(xf, uex, "k--", lw=1.3, label="exact", zorder=1)
        ax.plot(d["x"], d["galerkin"], "o-", color="#d1495b", lw=1.6, ms=5, label="Galerkin")
        ax.plot(d["x"], d["supg"], "s-", color="#2e6f95", lw=1.6, ms=4, label="SUPG")
        ax.axhspan(-4, 0, color="0.9", zorder=0)            # shade the forbidden u<0 band
        pe = row["pe_dx"]
        osc = pe > 2
        ax.set_title(f"1D advection–diffusion, global Pe=20   |   "
                     f"N={int(row['N'])},  cell $Pe_{{\\Delta x}}$={pe:.2f}")
        ax.text(0.03, 0.93, ("OSCILLATORY  ($Pe_{\\Delta x}>2$)" if osc
                             else "stable  ($Pe_{\\Delta x}<2$)"),
                transform=ax.transAxes, fontsize=11, fontweight="bold",
                color=("#c1121f" if osc else "#2a9d8f"),
                va="top", bbox=dict(boxstyle="round", fc="white", ec="0.7"))
        ax.set_xlim(0, 1); ax.set_ylim(-4, 11)
        ax.set_xlabel("x"); ax.set_ylabel("u")
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.80))
        ax.grid(alpha=0.25)
        fig.tight_layout()

    anim = FuncAnimation(fig, draw, frames=len(meta), interval=800)
    out = os.path.join(ROOT, "peclet1d.gif")
    anim.save(out, writer=PillowWriter(fps=1.4))
    print("wrote", out)
    for tag, k in (("coarse", 1), ("fine", 7)):        # N=5 (Pe=4) and N=20 (Pe=1)
        draw(k); fig.savefig(os.path.join(ROOT, f"fig_peclet1d_{tag}.png"), dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- 2D
def render_2d():
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    meta = load_meta("layer2d")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_under("magenta"); cmap.set_over("red")      # flag u<0 / u>1 (Galerkin overshoot)
    norm = Normalize(0, 1)

    # Fixed axis positions (no tight_layout, so the colorbar never overlaps the panels).
    fig = plt.figure(figsize=(10, 4.3))
    ax_g = fig.add_axes([0.055, 0.12, 0.37, 0.72])
    ax_s = fig.add_axes([0.470, 0.12, 0.37, 0.72])
    cax = fig.add_axes([0.880, 0.12, 0.020, 0.72])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both")
    cb.set_label("u   (magenta: u<0,  red: u>1)")

    def field(idx, col):
        d = np.genfromtxt(frame_path("layer2d", idx), delimiter=",", names=True)
        n = int(round(np.sqrt(d.size))) - 1
        return d[col].reshape(n + 1, n + 1)               # rows = y (j), cols = x (i)

    def draw(k):
        row = meta[k]
        for ax, col, name in ((ax_g, "galerkin", "Galerkin"), (ax_s, "supg", "SUPG")):
            F = field(row["idx"], col)
            ax.clear()
            ax.imshow(F, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, norm=norm, aspect="equal")
            ax.set_title(f"{name}   [{F.min():.2f}, {F.max():.2f}]")
            ax.set_xlabel("x")
        ax_g.set_ylabel("y"); ax_s.set_yticklabels([])
        fig.suptitle(f"2D boundary layer, a=(1,0.5), κ=0.05   |   "
                     f"N={int(row['N'])},  cell $Pe_{{\\Delta x}}$={row['pe_dx']:.2f}"
                     f"{'   (oscillatory)' if row['pe_dx'] > 2 else ''}",
                     fontsize=12, y=0.97)

    anim = FuncAnimation(fig, draw, frames=len(meta), interval=900)
    out = os.path.join(ROOT, "layer2d.gif")
    anim.save(out, writer=PillowWriter(fps=1.2))
    print("wrote", out)
    for tag, k in (("coarse", 0), ("fine", len(meta) - 1)):
        draw(k); fig.savefig(os.path.join(ROOT, f"fig_layer2d_{tag}.png"), dpi=110)
    plt.close(fig)


def _square(path, col="u"):
    d = np.genfromtxt(path, delimiter=",", names=True)
    n = int(round(np.sqrt(d.size))) - 1
    return d[col].reshape(n + 1, n + 1)


# --------------------------------------------- single mesh, transient to steady: comparison
def render_transient_cmp():
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    sub = os.path.join(ANIM, "transient_cmp")
    meta = np.atleast_1d(np.genfromtxt(os.path.join(sub, "meta.csv"), delimiter=",", names=True))
    cmap = plt.get_cmap("viridis").copy(); cmap.set_under("magenta"); cmap.set_over("red")
    norm = Normalize(0, 1)
    fig = plt.figure(figsize=(10, 4.3))
    ax_g = fig.add_axes([0.055, 0.12, 0.37, 0.72])
    ax_s = fig.add_axes([0.470, 0.12, 0.37, 0.72])
    cax = fig.add_axes([0.880, 0.12, 0.020, 0.72])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both")
    cb.set_label("u   (magenta: u<0,  red: u>1)")

    def draw(k):
        i = int(meta[k]["idx"]); t = float(meta[k]["t"])
        for ax, label, name in ((ax_g, "galerkin", "Galerkin"), (ax_s, "supg", "SUPG")):
            F = _square(os.path.join(sub, f"{label}_{i:02d}.csv"))
            ax.clear()
            ax.imshow(F, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, norm=norm, aspect="equal")
            ax.set_title(f"{name}   [{F.min():.2f}, {F.max():.2f}]")
            ax.set_xlabel("x")
        ax_g.set_ylabel("y"); ax_s.set_yticklabels([])
        fig.suptitle(f"Single N=8 mesh ($Pe_{{\\Delta x}}$=2.8), transient to steady   |   t = {t:.2f} s",
                     fontsize=12, y=0.97)

    FuncAnimation(fig, draw, frames=len(meta), interval=120).save(
        os.path.join(ROOT, "transient_cmp.gif"), writer=PillowWriter(fps=12))
    print("wrote", os.path.join(ROOT, "transient_cmp.gif"))
    for tag, k in (("early", 3), ("mid", len(meta) // 2), ("steady", len(meta) - 1)):
        draw(k); fig.savefig(os.path.join(ROOT, f"fig_transient_cmp_{tag}.png"), dpi=110)
    plt.close(fig)


# --------------------------------------------- single mesh, transient to steady: SUPG hero
def render_transient_supg():
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    sub = os.path.join(ANIM, "transient_supg")
    meta = np.atleast_1d(np.genfromtxt(os.path.join(sub, "meta.csv"), delimiter=",", names=True))
    norm = Normalize(0, 1); cmap = plt.get_cmap("viridis")
    fig = plt.figure(figsize=(5.8, 4.8))
    ax = fig.add_axes([0.11, 0.11, 0.70, 0.78])
    cax = fig.add_axes([0.85, 0.11, 0.03, 0.78])
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax).set_label("u")
    xs = np.linspace(0, 1, 33)

    def draw(k):
        i = int(meta[k]["idx"]); t = float(meta[k]["t"])
        F = _square(os.path.join(sub, f"supg_{i:02d}.csv"))
        ax.clear()
        ax.imshow(F, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, norm=norm, aspect="equal")
        ax.contour(xs, xs, F, levels=np.linspace(0.1, 0.9, 9), colors="w", linewidths=0.6, alpha=0.6)
        ax.set_title(f"SUPG on a single N=32 mesh — t = {t:.2f} s   [{F.min():.2f}, {F.max():.2f}]",
                     fontsize=10)
        ax.set_xlabel("x"); ax.set_ylabel("y")

    FuncAnimation(fig, draw, frames=len(meta), interval=120).save(
        os.path.join(ROOT, "transient_supg.gif"), writer=PillowWriter(fps=12))
    print("wrote", os.path.join(ROOT, "transient_supg.gif"))
    for tag, k in (("early", 3), ("mid", len(meta) // 2), ("steady", len(meta) - 1)):
        draw(k); fig.savefig(os.path.join(ROOT, f"fig_transient_supg_{tag}.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    only = sys.argv[1:]                       # optional: names of renderers to run
    all_renderers = {"1d": render_1d, "2d": render_2d,
                     "tcmp": render_transient_cmp, "tsupg": render_transient_supg}
    for name, fn in all_renderers.items():
        if not only or name in only:
            fn()
    print("done ->", ROOT)

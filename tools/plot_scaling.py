#!/usr/bin/env python
# Scaling figure for the Phase C speed comparison: time-to-solution vs DOFs for the steady
# Q1 SUPG advection-diffusion solve, log-log. Shows that Q1 multigrid turns the ~1/h GMRES
# growth into near-optimal (CPU) / nearly constant (GPU) scaling.
#
#   /home/aparn/miniforge3/envs/fenicsx/bin/python tools/plot_scaling.py
#
# Reads results/phase_c/{three_way,fe_cpu_mg,fe_gpu_mg}.csv; writes results/phase_c/scaling.png
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PH = os.path.join(HERE, "results", "phase_c")
SCHEME = "supg"

# (label, color, linestyle, marker) keyed by (tool, device, precision)
SERIES = {
    ("julia",    "cpu",  "f64"): ("Julia CPU — Jacobi-GMRES",   "#c1272d", "-",  "o"),
    ("fenicsx",  "cpu",  "f64"): ("FEniCSx CPU (assembled)",     "#e69f00", "-",  "s"),
    ("julia-mg", "cpu",  "f64"): ("Julia CPU — multigrid",       "#0072b2", "-",  "o"),
    ("julia-mg", "cuda", "f64"): ("Julia GPU — multigrid (f64)", "#009e73", "--", "^"),
    ("julia-mg", "cuda", "f32"): ("Julia GPU — multigrid (f32)", "#009e73", "-",  "D"),
}
ORDER = [("julia", "cpu", "f64"), ("fenicsx", "cpu", "f64"), ("julia-mg", "cpu", "f64"),
         ("julia-mg", "cuda", "f64"), ("julia-mg", "cuda", "f32")]

data = {k: {} for k in SERIES}       # key -> {dofs: median_ms}
for fn in ("three_way.csv", "fe_cpu_mg.csv", "fe_gpu_mg.csv"):
    path = os.path.join(PH, fn)
    if not os.path.exists(path):
        continue
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["scheme"] != SCHEME:
                continue
            key = (row["tool"], row["device"], row["precision"])
            if key in data:
                data[key][int(row["dofs"])] = float(row["solve_median_ms"])

plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3})
fig, ax = plt.subplots(figsize=(8.2, 5.4))
for key in ORDER:
    pts = sorted(data[key].items())
    if not pts:
        continue
    label, color, ls, mk = SERIES[key]
    xs = [d for d, _ in pts]
    ys = [t for _, t in pts]
    ax.plot(xs, ys, ls, color=color, marker=mk, markersize=7, linewidth=2, label=label)

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("degrees of freedom  (N+1)²")
ax.set_ylabel("median solve time  (ms)")
ax.set_title("Steady Q1 SUPG advection–diffusion: time to solution\n"
             "(single core; GPU = RTX 3070)", fontsize=12.5)
ax.legend(frameon=False, fontsize=10.5, loc="upper left")
ax.annotate("multigrid: ~60× faster\nthan Jacobi at N=160",
            xy=(25921, 123), xytext=(2600, 300),
            arrowprops=dict(arrowstyle="->", color="#555"), color="#555", fontsize=9.5)
ax.annotate("GPU ≈ flat (latency-bound)\n→ 58× vs CPU at 411k DOF",
            xy=(410881, 28), xytext=(30000, 10),
            arrowprops=dict(arrowstyle="->", color="#009e73"), color="#009e73", fontsize=9.5)
fig.tight_layout()
out = os.path.join(PH, "scaling.png")
fig.savefig(out, dpi=160)
print("wrote", out)

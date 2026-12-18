#!/usr/bin/env python
"""FEniCSx (dolfinx) leg of the FE advection-diffusion speed comparison — the second CPU in the
FEniCSx-CPU / Julia-CPU / Julia-GPU test. Same fixed physics as benchmark/fe_sweep.jl: the 2D
boundary layer a=(1,0.5), κ=0.05, hot inflow (left+bottom=1) / cold Dirichlet outflow (right+top=0),
Q1 (Lagrange-1) on a quadrilateral mesh; only the mesh is refined. Galerkin and SUPG, PETSc GMRES
with the same rtol as the Julia iterative solver, so the comparison is like-for-like (matrix-free
Julia GMRES vs assembled PETSc GMRES). Times the full assemble+solve to steady, best/median of NREP,
warm-up (FFCx form compilation) excluded. Appends rows to the shared CSV.

Fair single core: run as one MPI rank with OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1, e.g.
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      /home/aparn/miniforge3/envs/fenicsx/bin/python tools/fenicsx_sweep.py results/phase_c/three_way.csv "40,80,160" 3
"""
import os, sys, time
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dolfinx import mesh, fem
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, set_bc

OUTFILE = sys.argv[1] if len(sys.argv) > 1 else "fe_sweep.csv"
NS = [int(s) for s in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["40", "80", "160"])]
NREP = int(sys.argv[3]) if len(sys.argv) > 3 else 3

AVEL = (1.0, 0.5)
KAPPA = 0.05
RTOL = 1e-9
AMAG = (AVEL[0] ** 2 + AVEL[1] ** 2) ** 0.5
HEADER = ("tool,device,precision,scheme,N,dofs,gmres_iters,residual,converged,"
          "rtol,solve_best_ms,solve_median_ms")


def supg_tau(N):
    h = 1.0 / N
    hs = (abs(AVEL[0]) * h + abs(AVEL[1]) * h) / AMAG      # streamline length, matches the Julia τ
    pe = AMAG * hs / (2.0 * KAPPA)
    return 0.0 if pe == 0 else (hs / (2.0 * AMAG)) * (1.0 / np.tanh(pe) - 1.0 / pe)


def make_solver(scheme, N):
    msh = mesh.create_unit_square(MPI.COMM_WORLD, N, N, mesh.CellType.quadrilateral)
    V = fem.functionspace(msh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.as_vector(AVEL)
    adv = ufl.dot(a, ufl.grad(u))
    form = (adv * v + KAPPA * ufl.dot(ufl.grad(u), ufl.grad(v))) * ufl.dx
    if scheme == "supg":                                  # Δ(Q1)=0, so only the streamline term
        form += supg_tau(N) * ufl.dot(a, ufl.grad(v)) * adv * ufl.dx
    a_c = fem.form(form)
    L_c = fem.form(fem.Constant(msh, PETSc.ScalarType(0.0)) * v * ufl.dx)

    def on(val, pred):                                    # Dirichlet value on an edge
        return fem.dirichletbc(PETSc.ScalarType(val), fem.locate_dofs_geometrical(V, pred), V)
    bcs = [on(1.0, lambda x: np.isclose(x[0], 0.0)),      # left  (inflow, hot)
           on(1.0, lambda x: np.isclose(x[1], 0.0)),      # bottom(inflow, hot)
           on(0.0, lambda x: np.isclose(x[0], 1.0)),      # right (outflow, cold)
           on(0.0, lambda x: np.isclose(x[1], 1.0))]      # top   (outflow, cold)
    uh = fem.Function(V)

    def solve_once():
        A = assemble_matrix(a_c, bcs=bcs); A.assemble()
        b = assemble_vector(L_c)
        apply_lifting(b, [a_c], bcs=[bcs])
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        set_bc(b, bcs)
        ksp = PETSc.KSP().create(msh.comm)
        ksp.setOperators(A)
        ksp.setType("gmres"); ksp.setGMRESRestart(120)
        ksp.getPC().setType("jacobi")
        ksp.setTolerances(rtol=RTOL, max_it=200000)
        with uh.x.petsc_vec.localForm() as loc:
            loc.set(0.0)
        ksp.solve(b, uh.x.petsc_vec)
        its, rnorm = ksp.getIterationNumber(), ksp.getResidualNorm()
        A.destroy(); b.destroy(); ksp.destroy()
        return its, rnorm

    dofs = V.dofmap.index_map.size_global
    return solve_once, dofs


def best_median(f):
    f()                                                   # warm-up: FFCx form compile, untimed
    ts = []
    its = rn = 0
    for _ in range(NREP):
        t0 = time.perf_counter(); its, rn = f(); ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[0], ts[len(ts) // 2], its, rn


def main():
    if not os.path.exists(OUTFILE):
        os.makedirs(os.path.dirname(os.path.abspath(OUTFILE)), exist_ok=True)
        open(OUTFILE, "w").write(HEADER + "\n")
    print(f"fenicsx  device=cpu  precision=f64  rtol={RTOL:.0e}  "
          f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS','?')}")
    print(f"{'scheme':9s} {'N':>5s} {'dofs':>9s} {'iters':>8s} {'residual':>11s} {'best(ms)':>11s} {'med(ms)':>11s}")
    with open(OUTFILE, "a") as io:
        for scheme in ("galerkin", "supg"):
            for N in NS:
                solve_once, dofs = make_solver(scheme, N)
                best, med, its, rn = best_median(solve_once)
                io.write(",".join(str(x) for x in
                         ["fenicsx", "cpu", "f64", scheme, N, dofs, its, f"{rn:.3e}", True,
                          f"{RTOL:.0e}", f"{1e3*best:.3f}", f"{1e3*med:.3f}"]) + "\n")
                io.flush()
                print(f"{scheme:9s} {N:5d} {dofs:9d} {its:8d} {rn:11.2e} {1e3*best:11.3f} {1e3*med:11.3f}")
    print("appended ->", OUTFILE)


if __name__ == "__main__":
    main()

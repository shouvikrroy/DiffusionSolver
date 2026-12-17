# Phase A/B GPU correctness check: the advection kernels (advection_kernel!,
# advection_jvp_kernel!, advection_diag_kernel!) and a GMRES solve must agree CPU vs GPU.
#   julia --project=@gpu benchmark/gpu_check_advection.jl
using DiffusionSolver
import CUDA   # import, not using (CUDA exports its own CG)
using Printf

CUDA.functional() || error("CUDA is not functional on this machine")
println("GPU: ", CUDA.name(CUDA.device()))
unit_grid(D, N) = CartesianGrid(ntuple(_ -> N, D), ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D))
sname(s) = string(nameof(typeof(s)))

# ---- 1. implicit operator J = αM − βL (rhs via jvp!) CPU vs GPU ----------------------
function op_apply(backend, D, N, scheme, a, κ)
    ng = DiffusionSolver.required_ghost_width(Advection(a, scheme))
    dc = SerialDecomposition(unit_grid(D, N); backend=backend, ghost_width=ng)
    terms = (Diffusion(κ), Advection(a, scheme; implicit=true))
    ctx = TermContext(dc, uniform_bcs(D, Dirichlet(0.0)), Dict{Symbol,Any}())
    A = DiffusionSolver.ImplicitOperator(terms, ctx, 1.0, 0.5, Field(:t, dc))
    v = set!(Field(:v, dc), x -> sin(3x[1]) * cos(2x[2]) + x[1])
    out = Field(:out, dc)
    DiffusionSolver.apply!(out, A, v)
    dg = Field(:dg, dc)
    DiffusionSolver.diagonal!(dg, A)
    return host_interior(out), host_interior(dg)
end

println("\nImplicit advection operator + diagonal, CPU vs GPU (2D N=64, κ=0.1, a=(1,0.3)):")
for scheme in (Upwind1(), Central2(), Limited())
    oc, dc_ = op_apply(DiffusionSolver.default_backend(), 2, 64, scheme, (1.0, 0.3), 0.1)
    og, dg_ = op_apply(CUDA.CUDABackend(), 2, 64, scheme, (1.0, 0.3), 0.1)
    do_ = maximum(abs, oc .- og) / maximum(abs, oc)
    dd_ = maximum(abs, dc_ .- dg_) / maximum(abs, dc_)
    @printf("  %-9s  apply rel.diff = %.1e   diagonal rel.diff = %.1e   %s\n",
            sname(scheme), do_, dd_, (do_ < 1e-12 && dd_ < 1e-12) ? "OK" : "MISMATCH")
end

# ---- 2. explicit advection rhs (advection_kernel!) CPU vs GPU ------------------------
function rhs_apply(backend, D, N, scheme, a)
    ng = DiffusionSolver.required_ghost_width(Advection(a, scheme))
    dc = SerialDecomposition(unit_grid(D, N); backend=backend, ghost_width=ng)
    ctx = TermContext(dc, uniform_bcs(D, Dirichlet(0.0)), Dict{Symbol,Any}())
    u = set!(Field(:u, dc), x -> sin(3x[1]) * cos(2x[2]))
    out = Field(:out, dc)
    DiffusionSolver.evaluate_rhs!(out, u, (Advection(a, scheme),), ctx, 0.0)
    return host_interior(out)
end

println("\nExplicit advection rhs, CPU vs GPU (2D N=64):")
for scheme in (Upwind1(), Central2(), Limited())
    rc = rhs_apply(DiffusionSolver.default_backend(), 2, 64, scheme, (1.0, 0.3))
    rg = rhs_apply(CUDA.CUDABackend(), 2, 64, scheme, (1.0, 0.3))
    d = maximum(abs, rc .- rg) / maximum(abs, rc)
    @printf("  %-9s  rel.diff = %.1e   %s\n", sname(scheme), d, d < 1e-12 ? "OK" : "MISMATCH")
end

# ---- 3. GMRES steady convection-diffusion solve CPU vs GPU ---------------------------
function gmres_solve(backend, D, N, scheme)
    κ, a = 0.1, (1.0, 0.5)
    uex = x -> sinpi(x[1]) * sinpi(x[2])
    adg = x -> a[1] * π * cospi(x[1]) * sinpi(x[2]) + a[2] * π * sinpi(x[1]) * cospi(x[2])
    f = x -> adg(x) + 2κ * π^2 * uex(x)
    ng = DiffusionSolver.required_ghost_width(Advection(a, scheme))
    dc = SerialDecomposition(unit_grid(D, N); backend=backend, ghost_width=ng)
    u = Field(:u, dc)
    terms = (Diffusion(κ), Advection(a, scheme; implicit=true), Source((x, t) -> f(x)))
    mp = MultiPhysicsProblem(FieldProblem(u, uniform_bcs(D, Dirichlet(0.0)), terms;
                                          linsolver=GMRES(rtol=1e-10, restart=40)))
    solve_steady!(mp)
    return host_interior(u), mp.problems[1].last_stats.iterations, error_norms(u, uex).L2
end

println("\nGMRES steady convection-diffusion, CPU vs GPU (2D N=64):")
for scheme in (Upwind1(), Central2())
    uc, ic, ec = gmres_solve(DiffusionSolver.default_backend(), 2, 64, scheme)
    ug, ig, eg = gmres_solve(CUDA.CUDABackend(), 2, 64, scheme)
    d = maximum(abs, uc .- ug) / maximum(abs, uc)
    @printf("  %-9s  rel.diff = %.1e   iters CPU=%d GPU=%d   L2 CPU=%.2e GPU=%.2e   %s\n",
            sname(scheme), d, ic, ig, ec, eg, (d < 1e-8 && abs(ic - ig) <= 2) ? "OK" : "MISMATCH")
end
println("\ndone")

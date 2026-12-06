#=
Matrix-free Krylov solvers. They only need:
  apply!(out, A, v)   operator action
  diagonal!(d, A)     for Jacobi preconditioning
  interior_reduce2    fused device reductions (one Allreduce per call in parallel)

Fused preconditioned CG
-----------------------
Textbook PCG touches memory in many separate passes per iteration
(Ap = A p; p·Ap; x += αp; r −= αAp; |r|; z = M⁻¹r; r·z; p = z + βp). Since stencil codes
are memory-bound, time ≈ bytes moved, so we fuse passes:

  pass 1  Ap = A p                                  read p,               write Ap     (2)
  pass 2  p·Ap                                      read p, Ap                         (2)
  pass 3  x += αp; r −= αAp; return (r·r, r·M⁻¹r)   read x, p, r, Ap, M⁻¹, write x, r  (7)
  pass 4  p = M⁻¹r + βp                             read M⁻¹, r, p,       write p      (4)
                                                                          total: 15 array passes

versus 24 for the unfused version (see CG_PASSES_PER_ITERATION_UNFUSED). z = M⁻¹r is
never stored. The two sums from pass 3 come back together, so in MPI they will share one
Allreduce.

Further fusion is possible (p·Ap inside the stencil kernel: 13 passes; pipelined or
Chronopoulos–Gear CG to merge all reductions into one per iteration).

No host round-trips
-------------------
A profile on an RTX 3070 showed every kernel within ~5% of its bandwidth limit, but the
GPU idle 16% of the time: each iteration copied two dot products to the host to form α
and β, so the GPU drained its queue and waited for the CPU. Now:

  - the dot products, α and β live in a small device array `sc` (CG scalars); the
    reduction kernels write into it and a one-thread "post" step forms α or β on the GPU;
  - the update and direction kernels read α and β from `sc`;
  - the host looks at the residual only every `check_every` iterations. Each iteration's
    r·r is recorded in `sc`, so the reported iteration count is still the first iteration
    that met the tolerance (identical to checking every iteration); the solver may simply
    have run up to `check_every − 1` more iterations, which only reduces the error.
=#

"Array passes over the grid per fused CG iteration (memory-traffic model for T_eff)."
const CG_PASSES_PER_ITERATION = 15
"Array passes per iteration of the textbook (unfused) implementation, for comparison."
const CG_PASSES_PER_ITERATION_UNFUSED = 24

abstract type AbstractLinearSolver end

"""
    CG(; rtol=1e-10, atol=1e-14, maxiter=10_000, jacobi=true, check_every=0, preconditioner=nothing)

Preconditioned conjugate gradient for symmetric positive definite operators.
Converges when `|r|₂ <= max(rtol*|b|₂, atol*atol_scale(decomp))`: `atol` bounds the
discrete L2 norm of the residual expressed as a density, so it means the same for finite
volume and Q1 (whose weak-form residuals carry a factor of the cell volume) and does not
depend on the mesh size.

Preconditioner: Jacobi (`jacobi=true`, default), none (`jacobi=false`), or geometric
multigrid (`preconditioner=Multigrid()`), whose iteration count does not grow with mesh
refinement.

`check_every`: how often (in iterations) the host checks convergence. `0` = automatic:
every iteration on the CPU backend (checking is free there), every 10 on GPUs (each check
is a device-to-host synchronisation).
"""
Base.@kwdef struct CG{T<:Real} <: AbstractLinearSolver
    rtol::T = 1e-10
    atol::T = 1e-14
    maxiter::Int = 10_000
    jacobi::Bool = true
    check_every::Int = 0
    preconditioner::Any = nothing
end

check_interval(s::CG, ::KernelAbstractions.CPU) = s.check_every > 0 ? s.check_every : 1
check_interval(s::CG, ::KernelAbstractions.Backend) = s.check_every > 0 ? s.check_every : 10

"""
    SolveStats(iterations, residual, converged, performed)

`iterations`: first iteration at which the tolerance was met (or `maxiter`).
`performed`: iterations actually executed (≥ `iterations` when convergence is checked
periodically).
"""
struct SolveStats
    iterations::Int
    residual::Float64
    converged::Bool
    performed::Int
end
SolveStats(iterations, residual, converged) = SolveStats(iterations, residual, converged, iterations)

# slots of the device-resident scalar array `sc`
const SC_RZ = 1        # r·M⁻¹r of the current residual
const SC_PAP = 2       # p·Ap
const SC_ALPHA = 3
const SC_RR = 4        # r·r after the latest update
const SC_RZNEW = 5
const SC_BETA = 6
const SC_SCRATCH = 7
const SC_NFIXED = 7    # r·r of iteration j since the last check is stored at SC_NFIXED + j

struct CGWorkspace{F<:Field,S,P}
    r::F
    p::F
    Ap::F
    Minv::F
    sc::S          # device scalars (+ residual history)
    partials::P    # preallocated reduction buffer
    check_every::Int
    z::F           # preconditioned residual (general preconditioners only)
    mg::Base.RefValue{Any}   # cached multigrid hierarchy (rebuilt if α, β or terms change)
end

function workspace(s::CG, f::Field)
    d = f.decomp
    k = check_interval(s, compute_backend(d))
    sc = KernelAbstractions.zeros(compute_backend(d), eltype(f), SC_NFIXED + k)
    return CGWorkspace(similar(f, :cg_r), similar(f, :cg_p), similar(f, :cg_Ap), similar(f, :cg_Minv),
                       sc, reduction_buffer(d, eltype(f)), k, similar(f, :cg_z), Ref{Any}(nothing))
end

# ---- post steps: run on the device right after a reduction is finalised ----

"α = (r·M⁻¹r) / (p·Ap)"
struct AlphaPost end
@inline function (::AlphaPost)(sc)
    @inbounds pAp = sc[SC_PAP]
    @inbounds sc[SC_ALPHA] = pAp != 0 ? sc[SC_RZ] / pAp : zero(eltype(sc))
    return nothing
end

"β = rz_new / rz;  rz ← rz_new;  record r·r of iteration j for the periodic check"
struct BetaPost
    j::Int
end
@inline function (b::BetaPost)(sc)
    @inbounds rz = sc[SC_RZ]
    @inbounds rzn = sc[SC_RZNEW]
    @inbounds sc[SC_BETA] = rz != 0 ? rzn / rz : zero(eltype(sc))
    @inbounds sc[SC_RZ] = rzn
    @inbounds sc[SC_NFIXED+b.j] = sc[SC_RR]
    return nothing
end

# ---- fused per-cell kernels (called inside reductions / map kernels) ----

"r = b − Ap;  p = M⁻¹r;  returns (r·r, r·p)"
@inline function _cg_init_cell(I, r, p, b, Ap, Minv)
    @inbounds ri = b[I] - Ap[I]
    @inbounds zi = Minv[I] * ri
    @inbounds r[I] = ri
    @inbounds p[I] = zi
    return (ri * ri, ri * zi)
end

"x += αp;  r −= αAp;  returns (r·r, r·M⁻¹r).  α is read from the device scalars."
@inline function _cg_update_cell(I, x, r, p, Ap, Minv, sc)
    @inbounds α = sc[SC_ALPHA]
    @inbounds x[I] += α * p[I]
    @inbounds ri = r[I] - α * Ap[I]
    @inbounds r[I] = ri
    @inbounds return (ri * ri, ri * Minv[I] * ri)
end

"p = M⁻¹r + βp, β read from the device scalars."
@kernel function cg_direction_kernel!(p, @Const(r), @Const(Minv), @Const(sc), offset)
    I = @index(Global, Cartesian) + offset
    @inbounds β = sc[SC_BETA]
    @inbounds p[I] = Minv[I] * r[I] + β * p[I]
end

"""
    solve!(x, A, b, solver, workspace) -> SolveStats

Solve `A x = b` starting from the current `x`.
"""
function solve!(x::Field, A, b::Field, s::CG, ws::CGWorkspace)
    s.preconditioner isa Multigrid && return solve_mgcg!(x, A, b, s, ws)
    r, p, Ap, Minv, sc, partials = ws.r, ws.p, ws.Ap, ws.Minv, ws.sc, ws.partials
    d = x.decomp
    k_check = ws.check_every

    if s.jacobi
        diagonal!(Minv, A)
        interior(Minv) .= inv.(interior(Minv))
    else
        fill!(Minv.data, 0)
        interior(Minv) .= 1
    end

    # setup: two host syncs per solve (|b| and the initial residual), none per iteration
    tol = max(s.rtol * norm_interior(b), s.atol * atol_scale(d))
    apply!(Ap, A, x)
    reduce2_into!(sc, SC_RR, SC_RZ, NoPost(), _cg_init_cell, d, partials,
                  r.data, p.data, b.data, Ap.data, Minv.data)
    rnorm = sqrt(Array(sc)[SC_RR])
    rnorm <= tol && return SolveStats(0, rnorm, true, 0)

    last_check = 0
    for k in 1:s.maxiter
        apply!(Ap, A, p)
        reduce2_into!(sc, SC_PAP, SC_SCRATCH, AlphaPost(), _dot_cell, d, partials, p.data, Ap.data)
        j = k - last_check
        reduce2_into!(sc, SC_RR, SC_RZNEW, BetaPost(j), _cg_update_cell, d, partials,
                      x.data, r.data, p.data, Ap.data, Minv.data, sc)
        launch_interior!(cg_direction_kernel!, d, p.data, r.data, Minv.data, sc)

        if j == k_check || k == s.maxiter
            h = Array(sc)                       # the only per-iteration-block host sync
            for jj in 1:j
                rj = sqrt(max(h[SC_NFIXED+jj], zero(eltype(h))))
                rj <= tol && return SolveStats(last_check + jj, rj, true, k)
            end
            rnorm = sqrt(max(h[SC_NFIXED+j], zero(eltype(h))))
            last_check = k
        end
    end
    return SolveStats(s.maxiter, rnorm, false, s.maxiter)
end

# ----------------------------------------------------------------------------
# PCG with a general preconditioner z = B r (multigrid). Same device-resident scalars and
# periodic convergence check as above; z is stored because B is not a diagonal.
# ----------------------------------------------------------------------------

"r = b − Ap;  returns (r·r, 0)"
@inline function _cg_init_r_cell(I, r, b, Ap)
    @inbounds ri = b[I] - Ap[I]
    @inbounds r[I] = ri
    return (ri * ri, zero(ri))
end

"x += αp;  r −= αAp;  returns (r·r, 0).  α from the device scalars."
@inline function _cg_update_r_cell(I, x, r, p, Ap, sc)
    @inbounds α = sc[SC_ALPHA]
    @inbounds x[I] += α * p[I]
    @inbounds ri = r[I] - α * Ap[I]
    @inbounds r[I] = ri
    return (ri * ri, zero(ri))
end

"p = z + βp"
@kernel function cg_direction_z_kernel!(p, @Const(z), @Const(sc), offset)
    I = @index(Global, Cartesian) + offset
    @inbounds β = sc[SC_BETA]
    @inbounds p[I] = z[I] + β * p[I]
end

"p = z (start of PCG)"
@kernel function copy_interior_kernel!(dst, @Const(src), offset)
    I = @index(Global, Cartesian) + offset
    @inbounds dst[I] = src[I]
end

function solve_mgcg!(x::Field, A, b::Field, s::CG, ws::CGWorkspace)
    r, p, Ap, z, sc, partials = ws.r, ws.p, ws.Ap, ws.z, ws.sc, ws.partials
    d = x.decomp
    k_check = ws.check_every
    h = ws.mg[]
    if h === nothing || !matches(h, A)
        h = build_hierarchy(A, x, s.preconditioner)
        ws.mg[] = h
    end

    tol = max(s.rtol * norm_interior(b), s.atol * atol_scale(d))
    apply!(Ap, A, x)
    reduce2_into!(sc, SC_RR, SC_SCRATCH, NoPost(), _cg_init_r_cell, d, partials, r.data, b.data, Ap.data)
    rnorm = sqrt(Array(sc)[SC_RR])
    rnorm <= tol && return SolveStats(0, rnorm, true, 0)
    vcycle!(z, r, h)
    launch_interior!(copy_interior_kernel!, d, p.data, z.data)
    reduce2_into!(sc, SC_RZ, SC_SCRATCH, NoPost(), _dot_cell, d, partials, r.data, z.data)

    last_check = 0
    for k in 1:s.maxiter
        apply!(Ap, A, p)
        reduce2_into!(sc, SC_PAP, SC_SCRATCH, AlphaPost(), _dot_cell, d, partials, p.data, Ap.data)
        reduce2_into!(sc, SC_RR, SC_SCRATCH, NoPost(), _cg_update_r_cell, d, partials,
                      x.data, r.data, p.data, Ap.data, sc)
        vcycle!(z, r, h)
        j = k - last_check
        reduce2_into!(sc, SC_RZNEW, SC_SCRATCH, BetaPost(j), _dot_cell, d, partials, r.data, z.data)
        launch_interior!(cg_direction_z_kernel!, d, p.data, z.data, sc)

        if j == k_check || k == s.maxiter
            hs = Array(sc)
            for jj in 1:j
                rj = sqrt(max(hs[SC_NFIXED+jj], zero(eltype(hs))))
                rj <= tol && return SolveStats(last_check + jj, rj, true, k)
            end
            rnorm = sqrt(max(hs[SC_NFIXED+j], zero(eltype(hs))))
            last_check = k
        end
    end
    return SolveStats(s.maxiter, rnorm, false, s.maxiter)
end

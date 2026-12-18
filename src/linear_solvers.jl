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

# ============================================================================
# Restarted GMRES(m) for non-symmetric operators (implicit advection)
# ============================================================================
#=
CG assumes a symmetric operator; advection's linearisation is not symmetric, so an implicit
treatment needs a Krylov method for general matrices. GMRES(m) builds an orthonormal Krylov
basis by Arnoldi, minimises the true residual over it, and restarts every m steps to cap
memory at m+1 vectors. Unlike BiCGStab it cannot break down — it stagnates at worst — which
matters at high Péclet, where the operator is strongly non-symmetric.

Orthogonalisation — CGS2 (classical Gram–Schmidt, twice). CGS does all its inner products in
one batch (one Allreduce in MPI, versus modified GS's j sequential reductions); repeating it
restores orthogonality to machine precision, which matters for the Hessenberg conditioning.

Preconditioning — right Jacobi. Arnoldi runs on A·D⁻¹, and the correction is D⁻¹·(V y), so the
quantity minimised stays the TRUE residual ‖b − Ax‖. Hence the Arnoldi estimate |g_{k+1}| is
the real residual norm and the stopping test is identical to CG's: `|r|₂ ≤ max(rtol·|b|₂,
atol·atol_scale(decomp))`, mesh- and discretisation-independent.

The small (m+1)×m Hessenberg system, its Givens rotations and the back-substitution run on
the host (a few hundred flops); only the Krylov vectors and the operator applies touch the
device. The inner products still synchronise once per Arnoldi step — a device-resident
batched Arnoldi, like the fused CG, is a future optimisation.
=#

"""
    GMRES(; rtol=1e-10, atol=1e-14, maxiter=10_000, restart=30, jacobi=true, preconditioner=nothing)

Restarted GMRES(`restart`) for general (non-symmetric) operators, e.g. implicit advection.
Same convergence test and `atol` meaning as [`CG`](@ref). `maxiter` counts Arnoldi steps
across all restarts; `restart` (= m) is the basis size, trading memory (m+1 vectors) for the
convergence that a longer basis gives.

Right preconditioning (so the minimised quantity stays the true residual): Jacobi by default
(`jacobi=true`), or geometric multigrid (`preconditioner=Multigrid()`), one V-cycle per Arnoldi
step, whose iteration count does not grow with the mesh.
"""
Base.@kwdef struct GMRES{T<:Real} <: AbstractLinearSolver
    rtol::T = 1e-10
    atol::T = 1e-14
    maxiter::Int = 10_000
    restart::Int = 30
    jacobi::Bool = true
    preconditioner::Any = nothing
end

struct GMRESWorkspace{F<:Field,T}
    V::Vector{F}        # Krylov basis, length restart+1
    z::F                # right-preconditioned vector / correction accumulator
    w::F                # scratch for the preconditioned correction (multigrid)
    Minv::F             # Jacobi preconditioner D⁻¹ (ones if jacobi=false)
    H::Matrix{T}        # (restart+1) × restart Hessenberg
    g::Vector{T}        # rotated right-hand side; |g[k+1]| is the residual estimate
    cs::Vector{T}       # Givens cosines
    sn::Vector{T}       # Givens sines
    y::Vector{T}        # least-squares solution
    mg::Base.RefValue{Any}   # cached multigrid hierarchy (rebuilt if α, β or terms change)
end

function workspace(s::GMRES, f::Field)
    m = s.restart
    m >= 1 || throw(ArgumentError("GMRES restart must be >= 1"))
    T = eltype(f)
    V = [similar(f, Symbol(:gmres_v, i)) for i in 1:m+1]
    return GMRESWorkspace(V, similar(f, :gmres_z), similar(f, :gmres_w), similar(f, :gmres_Minv),
                          zeros(T, m + 1, m), zeros(T, m + 1), zeros(T, m), zeros(T, m), zeros(T, m),
                          Ref{Any}(nothing))
end

"Givens rotation (c, s, r) with [c s; −s c]·[a; b] = [r; 0]; hypot guards over/underflow."
@inline function givens(a::T, b::T) where {T}
    r = hypot(a, b)
    return r == 0 ? (one(T), zero(T), zero(T)) : (a / r, b / r, r)
end

function solve!(x::Field, A, b::Field, s::GMRES, ws::GMRESWorkspace)
    d = x.decomp
    T = eltype(x)
    V, z, w, Minv = ws.V, ws.z, ws.w, ws.Minv
    H, g, cs, sn, y = ws.H, ws.g, ws.cs, ws.sn, ws.y
    m = s.restart

    mg = nothing
    if s.preconditioner isa Multigrid
        mg = ws.mg[]
        if mg === nothing || !matches(mg, A)
            mg = build_hierarchy(A, x, s.preconditioner); ws.mg[] = mg
        end
    elseif s.jacobi
        diagonal!(Minv, A)
        interior(Minv) .= inv.(interior(Minv))
    else
        interior(Minv) .= one(T)
    end

    tol = max(s.rtol * norm_interior(b), s.atol * atol_scale(d))
    total = 0
    rnorm = T(Inf)

    while total < s.maxiter
        # r₀ = b − A x  →  V[1]
        apply!(V[1], A, x)
        interior(V[1]) .= interior(b) .- interior(V[1])
        β = norm_interior(V[1])
        rnorm = β
        β <= tol && return SolveStats(total, Float64(β), true, total)
        interior(V[1]) ./= β
        fill!(g, zero(T))
        g[1] = β

        jend = m
        for j in 1:m
            total += 1
            # right-precondition then apply the operator: V[j+1] = A·M⁻¹·V[j]
            mg === nothing ? (interior(z) .= interior(Minv) .* interior(V[j])) : vcycle!(z, V[j], mg)
            apply!(V[j+1], A, z)
            # CGS2: classical Gram–Schmidt against V[1..j], run twice
            for i in 1:j
                H[i, j] = zero(T)
            end
            for _pass in 1:2
                for i in 1:j
                    hij = T(dot_interior(V[i], V[j+1]))
                    H[i, j] += hij
                    interior(V[j+1]) .-= hij .* interior(V[i])
                end
            end
            hjp = norm_interior(V[j+1])
            H[j+1, j] = hjp
            hjp > 0 && (interior(V[j+1]) ./= hjp)
            # apply the earlier rotations to the new column, then a fresh one to kill H[j+1,j]
            for i in 1:j-1
                tmp = cs[i] * H[i, j] + sn[i] * H[i+1, j]
                H[i+1, j] = -sn[i] * H[i, j] + cs[i] * H[i+1, j]
                H[i, j] = tmp
            end
            c, sg, r = givens(H[j, j], H[j+1, j])
            cs[j], sn[j] = c, sg
            H[j, j] = r
            H[j+1, j] = zero(T)
            g[j+1] = -sg * g[j]
            g[j] = c * g[j]
            rnorm = abs(g[j+1])
            if rnorm <= tol || total >= s.maxiter
                jend = j
                break
            end
        end

        # back-substitution H[1:jend,1:jend] y = g[1:jend], then x += D⁻¹·(Σ yᵢ Vᵢ)
        for i in jend:-1:1
            acc = g[i]
            for k in i+1:jend
                acc -= H[i, k] * y[k]
            end
            y[i] = acc / H[i, i]
        end
        fill!(z.data, zero(T))
        for i in 1:jend
            interior(z) .+= y[i] .* interior(V[i])
        end
        if mg === nothing
            interior(x) .+= interior(Minv) .* interior(z)      # x += D⁻¹·(Σ yᵢ Vᵢ)
        else
            vcycle!(w, z, mg)                                  # x += B·(Σ yᵢ Vᵢ)
            interior(x) .+= interior(w)
        end

        rnorm <= tol && return SolveStats(total, Float64(rnorm), true, total)
    end
    return SolveStats(total, Float64(rnorm), false, total)
end

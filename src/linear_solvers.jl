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
=#

"Array passes over the grid per fused CG iteration (memory-traffic model for T_eff)."
const CG_PASSES_PER_ITERATION = 15
"Array passes per iteration of the textbook (unfused) implementation, for comparison."
const CG_PASSES_PER_ITERATION_UNFUSED = 24

abstract type AbstractLinearSolver end

"""
    CG(; rtol=1e-10, atol=1e-14, maxiter=10_000, jacobi=true)

Preconditioned conjugate gradient for symmetric positive definite operators.
Converges when `|r| <= max(rtol*|b|, atol)`.
"""
Base.@kwdef struct CG{T<:Real} <: AbstractLinearSolver
    rtol::T = 1e-10
    atol::T = 1e-14
    maxiter::Int = 10_000
    jacobi::Bool = true
end

struct SolveStats
    iterations::Int
    residual::Float64
    converged::Bool
end

struct CGWorkspace{F<:Field}
    r::F
    p::F
    Ap::F
    Minv::F
end

CGWorkspace(f::Field) = CGWorkspace(similar(f, :cg_r), similar(f, :cg_p), similar(f, :cg_Ap),
                                    similar(f, :cg_Minv))

workspace(::CG, f::Field) = CGWorkspace(f)

# ---- fused per-cell kernels (called inside interior_reduce2 / map kernels) ----

"r = b − Ap;  p = M⁻¹r;  returns (r·r, r·p)"
@inline function _cg_init_cell(I, r, p, b, Ap, Minv)
    @inbounds ri = b[I] - Ap[I]
    @inbounds zi = Minv[I] * ri
    @inbounds r[I] = ri
    @inbounds p[I] = zi
    return (ri * ri, ri * zi)
end

"x += αp;  r −= αAp;  returns (r·r, r·M⁻¹r)"
@inline function _cg_update_cell(I, x, r, p, Ap, Minv, α)
    @inbounds x[I] += α * p[I]
    @inbounds ri = r[I] - α * Ap[I]
    @inbounds r[I] = ri
    @inbounds return (ri * ri, ri * Minv[I] * ri)
end

@kernel function cg_direction_kernel!(p, @Const(r), @Const(Minv), β, offset)
    I = @index(Global, Cartesian) + offset
    @inbounds p[I] = Minv[I] * r[I] + β * p[I]
end

"""
    solve!(x, A, b, solver, workspace) -> SolveStats

Solve `A x = b` starting from the current `x`.
"""
function solve!(x::Field, A, b::Field, s::CG, ws::CGWorkspace)
    r, p, Ap, Minv = ws.r, ws.p, ws.Ap, ws.Minv
    d = x.decomp
    T = eltype(x)

    if s.jacobi
        diagonal!(Minv, A)
        interior(Minv) .= inv.(interior(Minv))
    else
        fill!(Minv.data, 0)
        interior(Minv) .= 1
    end

    apply!(Ap, A, x)
    rr, rz = interior_reduce2(_cg_init_cell, d, r.data, p.data, b.data, Ap.data, Minv.data)
    tol = max(s.rtol * norm_interior(b), s.atol)
    rnorm = sqrt(rr)
    rnorm <= tol && return SolveStats(0, rnorm, true)

    for k in 1:s.maxiter
        apply!(Ap, A, p)
        α = T(rz / dot_interior(p, Ap))
        rr, rz_new = interior_reduce2(_cg_update_cell, d, x.data, r.data, p.data, Ap.data, Minv.data, α)
        rnorm = sqrt(rr)
        rnorm <= tol && return SolveStats(k, rnorm, true)
        β = T(rz_new / rz)
        rz = rz_new
        launch_interior!(cg_direction_kernel!, d, p.data, r.data, Minv.data, β)
    end
    return SolveStats(s.maxiter, rnorm, false)
end

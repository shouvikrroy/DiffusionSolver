#=
Matrix-free Krylov solvers. They only need:
  apply!(out, A, v)   operator action
  diagonal!(d, A)     for Jacobi preconditioning
  dot_interior        global reductions (one Allreduce each in parallel)

Parallel note: each CG iteration does 1 operator application (1 halo exchange) and
3 global reductions (p·Ap, |r|, r·z). The reductions are the synchronisation points
that limit strong scaling; they can later be fused (e.g. pipelined/Chronopoulos-Gear CG).
=#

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
    z::F
    p::F
    Ap::F
    Minv::F
end

CGWorkspace(f::Field) = CGWorkspace(similar(f, :cg_r), similar(f, :cg_z), similar(f, :cg_p),
                                    similar(f, :cg_Ap), similar(f, :cg_Minv))

workspace(::CG, f::Field) = CGWorkspace(f)

"""
    solve!(x, A, b, solver, workspace) -> SolveStats

Solve `A x = b` starting from the current `x`.
"""
function solve!(x::Field, A, b::Field, s::CG, ws::CGWorkspace)
    r, z, p, Ap, Minv = ws.r, ws.z, ws.p, ws.Ap, ws.Minv

    if s.jacobi
        diagonal!(Minv, A)
        @inbounds for I in interior_indices(Minv.decomp)
            Minv.data[I] = inv(Minv.data[I])
        end
    else
        fill!(Minv.data, 0)
        interior(Minv) .= 1
    end

    apply!(Ap, A, x)
    @. r.data = b.data - Ap.data
    tol = max(s.rtol * norm_interior(b), s.atol)
    rnorm = norm_interior(r)
    rnorm <= tol && return SolveStats(0, rnorm, true)

    @. z.data = Minv.data * r.data
    copyto!(p, z)
    rz = dot_interior(r, z)

    for k in 1:s.maxiter
        apply!(Ap, A, p)
        α = rz / dot_interior(p, Ap)
        @. x.data += α * p.data
        @. r.data -= α * Ap.data
        rnorm = norm_interior(r)
        rnorm <= tol && return SolveStats(k, rnorm, true)
        @. z.data = Minv.data * r.data
        rz_new = dot_interior(r, z)
        β = rz_new / rz
        rz = rz_new
        @. p.data = z.data + β * p.data
    end
    return SolveStats(s.maxiter, rnorm, false)
end

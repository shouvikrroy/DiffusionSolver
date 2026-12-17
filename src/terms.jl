#=
Physics is written as a sum of terms:

    du/dt = F(u, t) = sum_k term_k(u, t)

Each term implements (defaults below are for purely explicit terms):

    rhs!(out, term, u, ctx, t)
        out .+= term(u, t) on owned cells. u's ghosts are already filled (BCs at time t).

    jvp!(out, term, v, ctx, scale, c1, accumulate)
        Linearised action, written so the implicit operator J v = α v − β Σ L_k v
        needs ONE pass over memory for the common single-term case:
            out[I] = (accumulate ? out[I] : 0) + c1 * v[I] + scale * (L_k v)[I]
        v's ghosts are filled with HOMOGENEOUS BCs.

    add_diagonal!(diag, term, ctx)   diag .+= diagonal of L_k (for Jacobi).
    is_implicit(term)                does the term enter the implicit operator?
    is_symmetric(term)               is its linearisation symmetric? (CG needs this)
    required_ghost_width(term)       stencil radius.
    stable_dt(term, decomp)          explicit stability limit (Inf if none).

All cell loops are KernelAbstractions kernels, so every term runs unchanged on CPU
threads or a GPU. Functions supplied by the user (κ(x) excepted, which is evaluated once
on the host) are called inside kernels and must be GPU-compatible when running on a GPU.

Adding physics = adding a struct + these methods. Nothing else changes.

---------------------------------------------------------------------------------
Advection (see the `Advection` term at the bottom of this file)
---------------------------------------------------------------------------------
Phase A (done): finite-volume `-∇·(a u)` treated EXPLICITLY. With implicit diffusion this
is an IMEX θ-step (unconditionally stable in diffusion, CFL-limited in advection).
Phase B (done): the same term with `implicit = true` enters the implicit operator via
`jvp!`/`add_diagonal!` and is solved with GMRES (non-symmetric, so `is_symmetric = false`
routes it away from CG); unconditionally stable, no advective CFL.
Phase C: the Q1/SUPG finite-element form.
=#

abstract type AbstractTerm end

"""
    TermContext(decomp, bcs, fields)

What a term may look at while being evaluated: the decomposition, the BCs of the field
being solved for, and *all* fields of the multiphysics problem (latest iterates), by name.
"""
struct TermContext{Dc<:AbstractDecomposition,B<:BoundaryConditions}
    decomp::Dc
    bcs::B
    fields::Dict{Symbol,Any}
end

rhs!(out::Field, term::AbstractTerm, u::Field, ctx::TermContext, t) =
    error("rhs! not implemented for $(typeof(term))")
jvp!(out::Field, term::AbstractTerm, v::Field, ctx::TermContext, scale, c1, accumulate) =
    error("jvp! not implemented for implicit term $(typeof(term))")
add_diagonal!(diag::Field, ::AbstractTerm, ::TermContext) = diag
is_implicit(::AbstractTerm) = false
is_symmetric(::AbstractTerm) = true
required_ghost_width(::AbstractTerm) = 1
stable_dt(::AbstractTerm, ::AbstractDecomposition) = Inf
# Should an explicit term be advanced forward-Euler (frozen at tⁿ), rather than θ-weighted
# across tⁿ/tⁿ⁺¹? True for an explicit, solution-dependent term (explicit advection): the
# IMEX split lags it entirely to the old time. False (default) for forcing that is correct at
# both time levels (a time-dependent Source stays θ-weighted, so Crank–Nicolson keeps order 2).
lag_explicit(::AbstractTerm) = false

@inline _base(out, I, v, c1, accumulate) =
    @inbounds((accumulate ? out[I] : zero(eltype(out))) + c1 * v[I])

# ----------------------------------------------------------------------------
# Diffusion:  div(κ grad u)
# ----------------------------------------------------------------------------

"""
    Diffusion(κ::Real)
    Diffusion(κ::Function, decomp)   # κ(x::NTuple{D}) -> value

Finite-volume diffusion `∇·(κ∇u)` on the 2D+1 point stencil (5-point in 2D,
7-point in 3D). Variable κ is stored at cell centres (ghosts included, evaluated
once on the host and copied to the device, so no communication is needed) and averaged
to faces with the harmonic mean, which is the flux-continuous choice for jumps in κ.
"""
struct Diffusion{K} <: AbstractTerm
    κ::K
end

function Diffusion(κfun::Function, decomp::AbstractDecomposition)
    T = eltype(decomp)
    K = zeros(T, array_size(decomp))
    for I in CartesianIndices(K)
        K[I] = κfun(cell_center(decomp, I))
    end
    return Diffusion(to_device(decomp, K))
end

is_implicit(::Diffusion) = true

@inline face_kappa(κ::Number, I, J) = κ
@inline function face_kappa(κ::AbstractArray, I, J)
    @inbounds a = κ[I]
    @inbounds b = κ[J]
    return 2a * b / (a + b)
end

"Σ_d (1/h_d²) [κ₊(v[I+e] − v[I]) − κ₋(v[I] − v[I−e])]"
@inline function laplacian_cell(v::AbstractArray{T,D}, κ, ih2, I) where {T,D}
    acc = zero(T)
    @inbounds vI = v[I]
    for d in 1:D
        e = unit(Val(D), d)
        Ip = I + e
        Im = I - e
        @inbounds acc += (face_kappa(κ, I, Ip) * (v[Ip] - vI) - face_kappa(κ, Im, I) * (vI - v[Im])) * ih2[d]
    end
    return acc
end

"Constant κ: κ Σ_d (v₊ + v₋ − 2v)/h_d²  (algebraically identical, ~20% fewer flops)."
@inline function laplacian_cell(v::AbstractArray{T,D}, κ::Number, ih2, I) where {T,D}
    acc = zero(T)
    @inbounds v2 = 2 * v[I]
    for d in 1:D
        e = unit(Val(D), d)
        @inbounds acc += (v[I+e] + v[I-e] - v2) * ih2[d]
    end
    return κ * acc
end

"""
Scalars handed to kernels must match the field precision: a Float64 κ inside a Float32
kernel silently promotes the whole stencil to Float64, which runs at 1/64 speed on
consumer GPUs.
"""
@inline kernel_coefficient(κ::Number, ::Type{T}) where {T} = T(κ)
@inline kernel_coefficient(κ::AbstractArray, ::Type{T}) where {T} = κ

@kernel function diffusion_kernel!(out, @Const(v), κ, ih2, scale, c1, accumulate, offset)
    I = @index(Global, Cartesian) + offset
    @inbounds out[I] = _base(out, I, v, c1, accumulate) + scale * laplacian_cell(v, κ, ih2, I)
end

inv_h2(decomp::AbstractDecomposition{D}) where {D} =
    ntuple(d -> inv(global_grid(decomp).h[d]^2), Val(D))

function rhs!(out::Field, term::Diffusion, u::Field, ctx::TermContext, t)
    T = eltype(out)
    launch_interior!(diffusion_kernel!, ctx.decomp, out.data, u.data, kernel_coefficient(term.κ, T),
                     inv_h2(ctx.decomp), one(T), zero(T), true)
    return out
end

function jvp!(out::Field, term::Diffusion, v::Field, ctx::TermContext, scale, c1, accumulate)
    T = eltype(out)
    launch_interior!(diffusion_kernel!, ctx.decomp, out.data, v.data, kernel_coefficient(term.κ, T),
                     inv_h2(ctx.decomp), T(scale), T(c1), accumulate)
    return out
end

@kernel function diffusion_diag_kernel!(dg::AbstractArray{T,D}, κ, ih2, w, n, ng, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    acc = zero(T)
    for d in 1:D
        e = unit(Val(D), d)
        wm = I[d] == ng + 1 ? w[d][1] : one(T)
        wp = I[d] == ng + n[d] ? w[d][2] : one(T)
        acc -= (wm * face_kappa(κ, I - e, I) + wp * face_kappa(κ, I, I + e)) * ih2[d]
    end
    @inbounds dg[I] += acc
end

function add_diagonal!(diag::Field{D}, term::Diffusion, ctx::TermContext) where {D}
    decomp = ctx.decomp
    T = eltype(diag)
    # weight of each block face: process boundaries behave like interior faces (1),
    # physical boundaries depend on the BC type (Dirichlet 2, Neumann 0)
    w = ntuple(dim -> ntuple(side -> is_physical_boundary(decomp, dim, side) ?
                                     T(diag_weight(ctx.bcs[dim, side])) : one(T), 2), Val(D))
    launch_interior!(diffusion_diag_kernel!, decomp, diag.data, kernel_coefficient(term.κ, T), inv_h2(decomp), w,
                     local_size(decomp), ghost_width(decomp))
    return diag
end

function stable_dt(term::Diffusion, decomp::AbstractDecomposition{D}) where {D}
    κmax = term.κ isa Number ? term.κ : global_max(decomp, maximum(term.κ))
    h = global_grid(decomp).h
    return 1 / (2κmax * sum(d -> inv(h[d]^2), 1:D))
end

# ----------------------------------------------------------------------------
# Source:  f(x, t)   (explicit, does not depend on u)
# ----------------------------------------------------------------------------

"""
    Source(f)

Volumetric source. `f` is a number or `f(x, t)` (GPU-compatible on GPU backends).
"""
struct Source{F} <: AbstractTerm
    f::F
end

@inline evalsource(f::Number, x, t) = f
@inline evalsource(f::Function, x, t) = f(x, t)

@kernel function source_kernel!(out::AbstractArray{T}, f, geom, t, offset) where {T}
    I = @index(Global, Cartesian) + offset
    @inbounds out[I] += T(evalsource(f, cell_center(geom, I), t))
end

function rhs!(out::Field, term::Source, u::Field, ctx::TermContext, t)
    launch_interior!(source_kernel!, ctx.decomp, out.data, term.f, geometry(ctx.decomp), t)
    return out
end

# ----------------------------------------------------------------------------
# LinearReaction:  -k u   (implicit; decay for k > 0)
# ----------------------------------------------------------------------------

"""
    LinearReaction(k)

Linear reaction/decay term `-k u`, treated implicitly. Example of an implicit term
that is not a stencil.
"""
struct LinearReaction{T<:Real} <: AbstractTerm
    k::T
end

is_implicit(::LinearReaction) = true

@kernel function reaction_kernel!(out, @Const(v), k, scale, c1, accumulate, offset)
    I = @index(Global, Cartesian) + offset
    @inbounds out[I] = _base(out, I, v, c1, accumulate) - scale * k * v[I]
end

function rhs!(out::Field, term::LinearReaction, u::Field, ctx::TermContext, t)
    T = eltype(out)
    launch_interior!(reaction_kernel!, ctx.decomp, out.data, u.data, T(term.k), one(T), zero(T), true)
    return out
end

function jvp!(out::Field, term::LinearReaction, v::Field, ctx::TermContext, scale, c1, accumulate)
    T = eltype(out)
    launch_interior!(reaction_kernel!, ctx.decomp, out.data, v.data, T(term.k), T(scale), T(c1), accumulate)
    return out
end

function add_diagonal!(diag::Field, term::LinearReaction, ctx::TermContext)
    interior(diag) .-= term.k
    return diag
end

# ----------------------------------------------------------------------------
# FieldCoupling:  f(x, t, u_a, u_b, ...)  from OTHER fields (explicit / lagged)
# ----------------------------------------------------------------------------

"""
    FieldCoupling(f, sources::Symbol...)

Partitioned coupling to other fields: adds `f(x, t, u_a, u_b, ...)` where `u_a, ...`
are the cell values of the named fields at their latest iterate. It is treated
explicitly in the field being solved for; sub-iterations in `MultiPhysicsProblem`
tighten the coupling. Example: heating proportional to concentration,
`FieldCoupling((x, t, c) -> q * c, :c)` on the temperature field.
"""
struct FieldCoupling{F,N} <: AbstractTerm
    f::F
    sources::NTuple{N,Symbol}
end

FieldCoupling(f, sources::Symbol...) = FieldCoupling(f, sources)

@kernel function coupling_kernel!(out::AbstractArray{T}, f, arrays, geom, t, offset) where {T}
    I = @index(Global, Cartesian) + offset
    vals = map(a -> @inbounds(a[I]), arrays)
    @inbounds out[I] += T(f(cell_center(geom, I), t, vals...))
end

function rhs!(out::Field, term::FieldCoupling, u::Field, ctx::TermContext, t)
    arrays = map(s -> ctx.fields[s].data, term.sources)
    launch_interior!(coupling_kernel!, ctx.decomp, out.data, term.f, arrays, geometry(ctx.decomp), t)
    return out
end

# ----------------------------------------------------------------------------
# Advection:  -∇·(a u)   (finite volume, conservative face fluxes)
# ----------------------------------------------------------------------------

#=
Transport of u by a given velocity a(x, t), assumed divergence-free (∇·a = 0, i.e.
incompressible), so the conservative form -∇·(a u) and the non-conservative -a·∇u agree.
The flux through the face between cells I and I+e_d is  F = a_d(face)·u_face, with u_face
reconstructed from the neighbouring cell values by `scheme`:

    Upwind1   u_face = a_d ≥ 0 ? u_I : u_{I+e}        1st order, monotone,   1 ghost layer
    Central2  u_face = (u_I + u_{I+e}) / 2            2nd order, oscillatory, 1 ghost layer
    Limited   MUSCL reconstruction with the van Leer flux limiter:
              2nd order where the solution is smooth, 1st order (monotone, no new extrema)
              near steep gradients — TVD. Reads two cells upwind/downwind, so 2 ghost layers.

The cell update is the flux divergence  out[I] -= Σ_d (F_{+,d} − F_{−,d}) / h_d. Because a
shared face is evaluated from the same coordinate on both sides, the discrete flux is
conservative (one cell's outflux is its neighbour's influx).

Treatment: `implicit = false` (default) puts advection in F(uⁿ) only — with implicit
diffusion the θ-step is IMEX (CFL-limited). `implicit = true` puts it in the implicit
operator J = αM − βL through `jvp!`/`add_diagonal!`, removing the advective CFL. The
linearisation is non-symmetric, so `is_symmetric = false`: `FieldProblem` refuses CG for an
implicit advection and GMRES must be used instead.
=#

abstract type AdvectionScheme end

"First-order upwind: u_face is the upwind cell value. Monotone; one ghost layer."
struct Upwind1 <: AdvectionScheme end

"Second-order central: u_face = (u_I + u_{I+e})/2. Oscillatory for cell Péclet > 2; one ghost."
struct Central2 <: AdvectionScheme end

"MUSCL reconstruction with the van Leer limiter: 2nd order and TVD (monotone). Two ghosts."
struct Limited <: AdvectionScheme end

scheme_ghost_width(::Upwind1) = 1
scheme_ghost_width(::Central2) = 1
scheme_ghost_width(::Limited) = 2

"""
    Galerkin()

Finite-element advection scheme for a `Q1Space`: the standard Galerkin weak form of the
advection operator, `C_ij = ∫ φ_i (a·∇φ_j) dΩ`. Unlike the finite-volume face schemes above,
it is used with a `Q1Space` (its methods live in `q1.jl`). It is non-symmetric (→ GMRES) and
oscillates for cell Péclet > 2, exactly as `Central2` does in finite volume; the SUPG scheme
(Phase C) stabilises it. See `docs/phase_c_supg_spec.md`.
"""
struct Galerkin <: AdvectionScheme end
scheme_ghost_width(::Galerkin) = 1

"""
    SUPG(κ)

Streamline-Upwind/Petrov–Galerkin stabilisation of the Q1 advection operator (Brooks &
Hughes, 1982), used with a `Q1Space`. On top of the Galerkin matrix `C` it adds the
streamline term `S_ij = ∫ τ (a·∇φ_i)(a·∇φ_j)`, with the optimal ("doubly-asymptotic")
parameter `τ = (h/2|a|)(coth Pe^h − 1/Pe^h)`, `Pe^h = |a|h/(2κ)`. In 1D linear elements this
gives the nodally exact solution. `κ` is the physical diffusivity, needed to form τ (pass the
same value as the `Diffusion` term). The element-interior strong-form diffusion residual
`−∇·(κ∇u)` vanishes for Q1 with constant κ, so the stabilisation reduces to the streamline
term. See `docs/phase_c_supg_spec.md`. Currently constant velocity, steady only. Pass the
source as `SUPG(κ; source=f)` with `f(x,t)` (the same f as the `Source` term) so the SUPG
consistency load `∫τ(a·∇φ_i)f` is included — needed to keep optimal order when `f ≠ 0`.
"""
struct SUPG{T,F} <: AdvectionScheme
    κ::T
    source::F        # f(x,t) for the SUPG load ∫τ(a·∇φ)f, or `nothing` when f = 0
end
SUPG(κ::Real; source=nothing) = SUPG{typeof(float(κ)),typeof(source)}(float(κ), source)
scheme_ghost_width(::SUPG) = 1

# Reconstructed value on the "+" face of cell at index I in direction e (the face between
# I and I+e), given the face-normal velocity af. Each scheme reads only its own stencil
# width, so the 1-ghost schemes never touch a second ghost layer. The "−" face of cell I is
# the "+" face of cell I−e.
@inline face_value_plus(::Upwind1, v, I, e, af) =
    af >= zero(af) ? (@inbounds v[I]) : (@inbounds v[I+e])

@inline face_value_plus(::Central2, v, I, e, af) = @inbounds (v[I] + v[I+e]) / 2

# van Leer limited face increment: 0.5·φ(r)·Δ_down = a·b/(a+b) when the upwind and downwind
# gradients a, b have the same sign, else 0 (clips to the upwind value, no new extremum).
@inline _vanleer(a, b) = (s = a * b; s > zero(s) ? s / (a + b) : zero(s))

@inline function face_value_plus(::Limited, v, I, e, af)
    @inbounds vL = v[I]
    @inbounds vR = v[I+e]
    if af >= zero(af)                                  # upwind cell is I
        @inbounds return vL + _vanleer(vL - v[I-e], vR - vL)
    else                                               # upwind cell is I+e
        @inbounds return vR - _vanleer(v[I+2e] - vR, vR - vL)
    end
end

"""
    Advection(velocity, scheme=Upwind1(); implicit=false)

Advection term `-∇·(a u)` for a divergence-free velocity `a`. `velocity` is a constant
`NTuple{D}` or a function `a(x, t) -> NTuple{D}` (GPU-compatible on GPU backends). `scheme`
is `Upwind1()`, `Central2()` or `Limited()`.

`implicit = false` (default) treats advection explicitly (IMEX with implicit diffusion,
advective-CFL-limited). `implicit = true` folds it into the implicit operator so the step is
unconditionally stable; the linearisation is non-symmetric, so the problem must use `GMRES()`
(not `CG()`). With the nonlinear `Limited` flux, implicit treatment is a deferred correction
(upwind Jacobian, limited residual): set `nonlinear_maxiter > 1` to reach the TVD solution.
"""
struct Advection{V,S<:AdvectionScheme} <: AbstractTerm
    velocity::V
    scheme::S
    implicit::Bool
end

Advection(velocity, scheme::AdvectionScheme=Upwind1(); implicit::Bool=false) =
    Advection(velocity, scheme, implicit)

is_implicit(t::Advection) = t.implicit
is_symmetric(::Advection) = false
required_ghost_width(t::Advection) = scheme_ghost_width(t.scheme)
lag_explicit(t::Advection) = !t.implicit    # explicit advection: forward-Euler at tⁿ

@inline evalvel(a::NTuple, x, t) = a
@inline evalvel(a::Function, x, t) = a(x, t)

"Face-normal velocity component `a_dim` at face (`dim`, `side`) of cell `I`."
@inline function face_velocity(a, geom, I, dim, side, t, ::Type{T}) where {T}
    x = face_center(geom, I, dim, side)
    return T(evalvel(a, x, t)[dim])
end

"Σ_d (F_{+,d} − F_{−,d}) / h_d = discrete ∇·(a u) at cell I; the rhs contribution is −this."
@inline function divergence_cell(v::AbstractArray{T,D}, a, geom, invh, scheme, I, t) where {T,D}
    acc = zero(T)
    for d in 1:D
        e = unit(Val(D), d)
        ap = face_velocity(a, geom, I, d, 2, t, T)     # "+" face: between I and I+e
        am = face_velocity(a, geom, I, d, 1, t, T)     # "−" face: between I−e and I
        Fp = ap * face_value_plus(scheme, v, I, e, ap)
        Fm = am * face_value_plus(scheme, v, I - e, e, am)
        acc += (Fp - Fm) * invh[d]
    end
    return acc
end

inv_h(decomp::AbstractDecomposition{D}) where {D} =
    ntuple(d -> inv(global_grid(decomp).h[d]), Val(D))

@kernel function advection_kernel!(out, @Const(v), a, geom, invh, scheme, t, offset)
    I = @index(Global, Cartesian) + offset
    @inbounds out[I] -= divergence_cell(v, a, geom, invh, scheme, I, t)
end

function rhs!(out::Field, term::Advection, u::Field, ctx::TermContext, t)
    launch_interior!(advection_kernel!, ctx.decomp, out.data, u.data, term.velocity,
                     geometry(ctx.decomp), inv_h(ctx.decomp), term.scheme, t)
    return out
end

# ---- implicit treatment (Phase B): Jacobian-vector product and diagonal --------------
#=
With `implicit = true` the advection operator L v = −∇·(a v) joins J = αM − βL and is solved
by GMRES. The velocity is evaluated at t = 0: for an incompressible *steady* velocity (the
target of Phase B) this is exact; a time-dependent velocity is then only an approximate
Jacobian, corrected by extra Newton iterations (it never changes the converged solution,
which is set by the residual's `rhs!` at the true time).

Upwind1 and Central2 are linear in u, so `jvp!` is exact and one Newton step (the default
nonlinear_maxiter = 1) solves the implicit step exactly. The van Leer `Limited` flux is
nonlinear; its Jacobian uses the first-order upwind stencil — a robust M-matrix — so the
scheme is a deferred correction: the true limited flux sits in the residual, the converged
solution stays 2nd-order TVD, and nonlinear_maxiter > 1 drives it to convergence.
=#

# scheme used for the (linear) Jacobian; the nonlinear Limited flux defect-corrects to upwind
@inline jacobian_scheme(s::AdvectionScheme) = s
@inline jacobian_scheme(::Limited) = Upwind1()

@kernel function advection_jvp_kernel!(out, @Const(v), a, geom, invh, scheme, t, scale, c1, accumulate, offset)
    I = @index(Global, Cartesian) + offset
    @inbounds out[I] = _base(out, I, v, c1, accumulate) - scale * divergence_cell(v, a, geom, invh, scheme, I, t)
end

function jvp!(out::Field, term::Advection, v::Field, ctx::TermContext, scale, c1, accumulate)
    T = eltype(out)
    launch_interior!(advection_jvp_kernel!, ctx.decomp, out.data, v.data, term.velocity,
                     geometry(ctx.decomp), inv_h(ctx.decomp), jacobian_scheme(term.scheme),
                     zero(T), T(scale), T(c1), accumulate)
    return out
end

# derivative of a face flux a·u_face w.r.t. its left (I) / right (I+e) cell value, for the
# linear Jacobian schemes. Upwind: the upwind side carries the whole flux; central: half each.
@inline dflux_dleft(::Upwind1, af) = max(af, zero(af))
@inline dflux_dleft(::Central2, af) = af / 2
@inline dflux_dright(::Upwind1, af) = min(af, zero(af))
@inline dflux_dright(::Central2, af) = af / 2

@kernel function advection_diag_kernel!(dg::AbstractArray{T,D}, a, geom, invh, scheme, t, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    acc = zero(T)
    for d in 1:D
        ap = face_velocity(a, geom, I, d, 2, t, T)     # "+" face: I is its left cell
        am = face_velocity(a, geom, I, d, 1, t, T)     # "−" face: I is its right cell
        acc -= (dflux_dleft(scheme, ap) - dflux_dright(scheme, am)) * invh[d]
    end
    @inbounds dg[I] += acc
end

function add_diagonal!(diag::Field, term::Advection, ctx::TermContext)
    T = eltype(diag)
    launch_interior!(advection_diag_kernel!, ctx.decomp, diag.data, term.velocity,
                     geometry(ctx.decomp), inv_h(ctx.decomp), jacobian_scheme(term.scheme), zero(T))
    return diag
end

# peak |a_d| over the domain (host; evaluated at t = 0 for a time-dependent velocity)
@inline max_speed(a::NTuple{D}, decomp::AbstractDecomposition{D}) where {D} =
    ntuple(d -> abs(eltype(decomp)(a[d])), Val(D))

function max_speed(a, decomp::AbstractDecomposition{D}) where {D}
    T = eltype(decomp)
    m = ntuple(_ -> zero(T), Val(D))
    for I in interior_indices(decomp)
        aI = a(cell_center(decomp, I), zero(T))
        m = ntuple(d -> max(m[d], abs(T(aI[d]))), Val(D))
    end
    return ntuple(d -> global_max(decomp, m[d]), Val(D))
end

"CFL limit for explicit advection:  Δt · Σ_d |a_d| / h_d ≤ 1."
function stable_dt(term::Advection, decomp::AbstractDecomposition{D}) where {D}
    h = global_grid(decomp).h
    amax = max_speed(term.velocity, decomp)
    s = sum(d -> amax[d] / h[d], 1:D)
    return s > 0 ? inv(s) : Inf
end

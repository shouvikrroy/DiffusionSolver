#=
Q1 Galerkin finite elements (bilinear quads in 2D, trilinear hexes in 3D), matrix-free.

Weak form of  ∂u/∂t = ∇·(κ∇u) + f  with test functions φ_i that vanish on Dirichlet
boundaries:

    Σ_j M_ij du_j/dt = − Σ_j K_ij u_j + ∫ f φ_i dΩ + ∮_Neumann κ g φ_i dS

    M_ij = ∫ φ_i φ_j dΩ           (mass matrix)
    K_ij = ∫ κ ∇φ_i · ∇φ_j dΩ     (stiffness matrix)

so  M du/dt = F(u)  with  F(u) = −K u + (load) + (Neumann flux).  The θ-method, Newton
step and CG solver are shared with the finite-volume code through the mass-matrix hooks
in operators.jl:  J = α M − β F' = α M + β K.

Mesh
----
The mesh is implicit: elements are the cells of the CartesianGrid and nodes sit at cell
corners, (N+1)^D nodes in total. On a structured grid the nodes of element E are simply
E + {0,1}^D, so no connectivity table is stored and kernels need no mesh arrays.

Matrix-free, node-centric
-------------------------
Each work-item owns ONE node k and gathers from the 2^D elements around it:

    (K v)_k = Σ_{E ∋ k} κ_E Σ_b Ke[a, b] v_{node(E, b)},     a = local index of k in E

Writing only its own entry avoids the race condition of an element loop (elements share
nodes). With a uniform grid every element has the same reference matrices Ke and Me
(passed to kernels as tuples), scaled by an element-wise κ_E.

Boundary conditions
-------------------
Dirichlet (essential): nodal values are set directly; Dirichlet rows of J are identity and
their residual entries are zeroed, so the correction δ is zero there.
Neumann (natural): the boundary integral ∮ κ g φ_i dS is added to F (lumped,
trapezoidal quadrature on each boundary face; second order like Q1 itself).

Mass matrix
-----------
`mass=:consistent` (default) uses M exactly; `mass=:lumped` replaces it by its row sums
(diagonal), which is cheaper and allows a fully explicit forward Euler.

Loads and couplings (`Source`, `FieldCoupling`): f is interpolated at the nodes and
integrated with the space's mass matrix, ∫ f φ_i ≈ Σ_j M_ij f(x_j) (consistent), or
m_i f(x_i) (lumped). Both are second order; the consistent version has a ~3× smaller
error constant on smooth problems.

MPI note: in FE, nodes on a partition boundary belong to several ranks, so the halo
operation for assembled quantities must ADD contributions (a "sum" exchange), not copy
them as in finite volume. With the node-centric gather used here, each rank can compute
its owned nodes completely if it holds one layer of ghost nodes and ghost element data,
so a plain copy-halo of the input vector suffices.
=#

"""
    Q1Space(grid; backend=default_backend(), mass=:consistent)

Q1 (bi/trilinear) finite-element space on the structured mesh whose elements are the
cells of `grid`. Unknowns live at the (N+1)^D nodes. It is used exactly like a
decomposition: `Field(:u, Q1Space(grid))`, and the same terms (`Diffusion`, `Source`,
`LinearReaction`, `FieldCoupling`) then use their Galerkin form.
"""
struct Q1Space{D,T,B} <: AbstractDecomposition{D}
    grid::CartesianGrid{D,T}
    backend::B
    lumped::Bool
end

function Q1Space(grid::CartesianGrid; backend=default_backend(), mass::Symbol=:consistent)
    mass in (:consistent, :lumped) || throw(ArgumentError("mass must be :consistent or :lumped"))
    return Q1Space(grid, backend, mass === :lumped)
end

global_grid(d::Q1Space) = d.grid
ghost_width(::Q1Space) = 1
local_size(d::Q1Space) = d.grid.N .+ 1
global_offset(::Q1Space{D}) where {D} = ntuple(_ -> 0, Val(D))
is_physical_boundary(::Q1Space, dim::Integer, side::Integer) = true
exchange_halo!(::Q1Space, A::AbstractArray) = A
global_sum(::Q1Space, x) = x
global_max(::Q1Space, x) = x
rank(::Q1Space) = 0
nranks(::Q1Space) = 1
compute_backend(d::Q1Space) = d.backend
dof_shift(::Q1Space) = 1
identity_mass(::Q1Space) = false
# weak-form residual entries are ≈ V × (pointwise value), so ‖r‖_L2 ≈ |r|₂ / √V
atol_scale(d::Q1Space) = sqrt(cell_volume(global_grid(d)))

const Q1Context = TermContext{<:Q1Space}

# ----------------------------------------------------------------------------
# Reference element matrices for an h₁ × h₂ (× h₃) element
# ----------------------------------------------------------------------------

@inline corner(::Val{D}, c::Integer) where {D} = ntuple(d -> (c >> (d - 1)) & 1, Val(D))

"""
Element stiffness (unit κ) and consistent mass matrices as flat tuples, entry (a, b) at
index a·2^D + b + 1, where a, b ∈ 0:2^D−1 encode the element corners bitwise.
Tensor-product construction from the 1D matrices
    S = (1/h)[1 −1; −1 1],   Mm = (h/6)[2 1; 1 2]:
    Me = ⊗_d Mm_d,   Ke = Σ_d S_d ⊗ (⊗_{e≠d} Mm_e).
"""
function q1_reference(h::NTuple{D,T}) where {D,T}
    S(hd, i, j) = (i == j ? one(T) : -one(T)) / hd
    Mm(hd, i, j) = hd * (i == j ? T(2) : one(T)) / 6
    nc = 1 << D
    Ke = zeros(T, nc, nc)
    Me = zeros(T, nc, nc)
    for A in 0:nc-1, B in 0:nc-1
        a, b = corner(Val(D), A), corner(Val(D), B)
        Me[A+1, B+1] = prod(Mm(h[d], a[d], b[d]) for d in 1:D)
        Ke[A+1, B+1] = sum(S(h[d], a[d], b[d]) *
                           prod((Mm(h[e], a[e], b[e]) for e in 1:D if e != d); init=one(T)) for d in 1:D)
    end
    return Tuple(vec(Ke)), Tuple(vec(Me))     # both symmetric, so storage order is immaterial
end

"""
    q1_entries(a, b, h) -> (Ke[a,b], Me[a,b])

Element stiffness (unit κ) and mass entries for corners a, b (bit-encoded), computed from
the 1D matrices instead of looked up in a table:
    Me[a,b] = Π_d m_d,   m_d = h_d (2 if a_d == b_d else 1) / 6
    Ke[a,b] = Σ_d s_d Π_{e≠d} m_e = Σ_d s_d Me[a,b] / m_d,   s_d = (±1) / h_d
On GPUs, indexing a tuple with a run-time index forces every thread to copy the whole
tuple into slow local memory; for the 3D 8×8 tables that made the Q1 operator ~100×
slower than it should be. A few multiplications are far cheaper.
"""
@inline function q1_entries(a::Int, b::Int, h::NTuple{D,T}) where {D,T}
    m = ntuple(d -> h[d] * ((((a >> (d - 1)) & 1) == ((b >> (d - 1)) & 1)) ? T(2) : one(T)) / 6, Val(D))
    M = prod(m)
    K = sum(ntuple(d -> ((((a >> (d - 1)) & 1) == ((b >> (d - 1)) & 1)) ? one(T) : -one(T)) / h[d] * (M / m[d]),
                   Val(D)))
    return K, M
end

"Everything the Q1 kernels need, as an isbits bundle (small: no 4^D tables)."
struct Q1Data{D,T,NS}
    h::NTuple{D,T}      # element size; element-matrix entries are computed from it (q1_entries)
    SK::NTuple{NS,T}    # assembled 3^D-point stencil of K (unit κ) at an interior node
    SM::NTuple{NS,T}    # assembled 3^D-point stencil of the consistent M at an interior node
    offs::NTuple{NS,CartesianIndex{D}}   # neighbour offsets {−1,0,1}^D, same order as SK/SM
    Kdiag::T            # Ke[a,a] (the same for every corner on a rectangular element)
    Mdiag::T            # Me[a,a]
    mlump::T            # element volume / 2^D: lumped mass per (element, node)
    N::NTuple{D,Int}    # elements per direction
    ng::Int
    lumped::Bool
end

"""
Assemble the element matrices of the 2^D elements around an interior node into one
3^D-point nodal stencil: entry o (neighbour offset in {−1,0,1}^D) collects
Σ_E X[a_E, b] over the elements E and corners b that put the neighbour at k + o.
"""
function q1_stencil(X::NTuple{NK,T}, ::Val{D}) where {NK,T,D}
    NC = 1 << D
    S = zeros(T, ntuple(_ -> 3, D))
    for s in 0:NC-1, b in 0:NC-1
        a = (NC - 1) - s
        o = ntuple(d -> ((b >> (d - 1)) & 1) - ((a >> (d - 1)) & 1), D)   # neighbour offset
        S[CartesianIndex(o .+ 2)] += X[a*NC+b+1]
    end
    return Tuple(vec(S))
end

function q1_data(d::Q1Space{D,T}) where {D,T}
    Ke, Me = q1_reference(d.grid.h)
    return Q1Data(d.grid.h, q1_stencil(Ke, Val(D)), q1_stencil(Me, Val(D)), q1_offsets(Val(D)), Ke[1], Me[1],
                  prod(d.grid.h) / (1 << D), d.grid.N, 1, d.lumped)
end

"Neighbour offsets {−1,0,1}^D in the same order as the stencil tuples (host-side helper)."
q1_offsets(::Val{D}) where {D} =
    Tuple(CartesianIndex(Tuple(c) .- 2) for c in vec(collect(CartesianIndices(ntuple(_ -> 3, D)))))

"Σ_o SK_o v[I+o] and Σ_o SM_o v[I+o], unrolled at compile time (3^D terms)."
@inline function q1_stencil_apply(v::AbstractArray{T,D}, I, q::Q1Data{D,T,NS}) where {T,D,NS}
    vals = ntuple(j -> @inbounds(v[I+q.offs[j]]), Val(NS))
    accK = sum(ntuple(j -> q.SK[j] * vals[j], Val(NS)))
    accM = sum(ntuple(j -> q.SM[j] * vals[j], Val(NS)))
    return accK, accM
end

@inline function interior_node(k::NTuple{D,Int}, N::NTuple{D,Int}) where {D}
    ok = true
    for d in 1:D
        ok &= (1 < k[d] <= N[d])
    end
    return ok
end

@inline node_index(I::CartesianIndex{D}, ng) where {D} = ntuple(d -> I[d] - ng, Val(D))   # 1..N+1

@inline function inside_element(E::NTuple{D,Int}, N::NTuple{D,Int}) where {D}
    ok = true
    for d in 1:D
        ok &= (1 <= E[d] <= N[d])
    end
    return ok
end

@inline function is_dirichlet_node(k::NTuple{D,Int}, N::NTuple{D,Int}, dirflags) where {D}
    fixed = false
    for d in 1:D
        fixed |= (k[d] == 1 && dirflags[d][1]) | (k[d] == N[d] + 1 && dirflags[d][2])
    end
    return fixed
end

"Number of elements touching node k (1 to 2^D)."
@inline function n_adjacent(k::NTuple{D,Int}, N::NTuple{D,Int}) where {D}
    c = 1
    for d in 1:D
        c *= (k[d] == 1 || k[d] == N[d] + 1) ? 1 : 2
    end
    return c
end

@inline element_kappa(κ::Number, E) = κ
@inline element_kappa(κ::AbstractArray, E) = @inbounds κ[CartesianIndex(E)]

dirichlet_flags(bcs::BoundaryConditions{D}) where {D} =
    ntuple(d -> (bcs[d, 1] isa Dirichlet, bcs[d, 2] isa Dirichlet), Val(D))

# ----------------------------------------------------------------------------
# The one gather kernel: out = base + cM (M v) + cK (K v)
# ----------------------------------------------------------------------------
# base = out (accumulate) or 0. Dirichlet nodes: identity row (out = v) when not
# accumulating, untouched otherwise. Used for stiffness, mass, and reaction terms.

# Interior nodes with constant κ (all 2^D elements present): branch-free 3^D-point stencil.
@kernel function q1_stencil_kernel!(out::AbstractArray{T,D}, @Const(v), κ, q, cM, cK, accumulate,
                                    offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    accK, accM = q1_stencil_apply(v, I, q)
    if q.lumped
        @inbounds accM = (1 << D) * q.mlump * v[I]
    end
    base = accumulate ? out[I] : zero(T)
    @inbounds out[I] = base + cM * accM + cK * κ * accK
end

q1_stencil_launch!(backend::KernelAbstractions.Backend, out, v, κ, q::Q1Data{D}, cM, cK, accumulate) where {D} =
    q1_stencil_kernel!(backend)(out, v, κ, q, cM, cK, accumulate,
                                CartesianIndex(ntuple(_ -> q.ng + 1, Val(D))); ndrange=q.N .- 1)

# CPU: the KernelAbstractions CPU backend runs this 27-point kernel ~4x slower than a plain
# loop (it struggles to vectorise the tuple-heavy body), so use threaded Julia loops,
# as for the reductions. Same arithmetic, same results.
function q1_stencil_launch!(::KernelAbstractions.CPU, out::AbstractArray{T,D}, v, κ, q::Q1Data{D},
                            cM, cK, accumulate) where {T,D}
    rngs = ntuple(d -> (q.ng + 2):(q.ng + q.N[d]), Val(D))   # interior-node index range per dim
    ntask = min(Threads.nthreads(), length(rngs[D]))
    if ntask == 1
        _q1_stencil_loop!(out, v, κ, q, cM, cK, accumulate, CartesianIndices(rngs))
    else
        @sync for Rs in slab_partition(rngs, ntask)
            Threads.@spawn _q1_stencil_loop!(out, v, κ, q, cM, cK, accumulate, Rs)
        end
    end
    return out
end

# branches hoisted out of the loop (Val types) so the compiler can vectorise it
_q1_stencil_loop!(out, v, κ, q, cM, cK, accumulate::Bool, R) =
    _q1_stencil_loop!(out, v, κ, q, cM, cK, Val(accumulate), Val(q.lumped), R)

function _q1_stencil_loop!(out::AbstractArray{T,D}, v, κ, q, cM, cK, ::Val{ACC}, ::Val{LUMP},
                           R) where {T,D,ACC,LUMP}
    mL = (1 << D) * q.mlump
    @inbounds for I in R
        accK, accM = q1_stencil_apply(v, I, q)
        LUMP && (accM = mL * v[I])
        base = ACC ? out[I] : zero(T)
        out[I] = base + cM * accM + cK * κ * accK
    end
    return out
end

# General gather (any node, element-wise κ). With `skip_interior`, interior nodes are
# left to the stencil kernel and this kernel only does the boundary layer.
@kernel function q1_kernel!(out::AbstractArray{T,D}, @Const(v), κ, q, cM, cK, accumulate, dirflags,
                            skip_interior, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    k = node_index(I, q.ng)
    if skip_interior && interior_node(k, q.N)
        # handled by q1_stencil_kernel!
    elseif is_dirichlet_node(k, q.N, dirflags)
        if !accumulate
            @inbounds out[I] = v[I]
        end
    else
        NC = 1 << D
        accK = zero(T)
        accM = zero(T)
        @inbounds vI = v[I]
        for s in 0:NC-1
            E = ntuple(d -> k[d] - 1 + ((s >> (d - 1)) & 1), Val(D))
            if inside_element(E, q.N)
                a = (NC - 1) - s                    # local corner of node k in element E
                κE = element_kappa(κ, E)
                if q.lumped
                    accM += q.mlump * vI
                end
                for b in 0:NC-1
                    J = CartesianIndex(ntuple(d -> I[d] - ((a >> (d - 1)) & 1) + ((b >> (d - 1)) & 1), Val(D)))
                    @inbounds vb = v[J]
                    Kab, Mab = q1_entries(a, b, q.h)
                    accK += κE * Kab * vb
                    if !q.lumped
                        accM += Mab * vb
                    end
                end
            end
        end
        base = accumulate ? out[I] : zero(T)
        @inbounds out[I] = base + cM * accM + cK * accK
    end
end

function q1_apply!(out::Field{D}, v::Field{D}, κ, cM, cK, accumulate::Bool, ctx::Q1Context) where {D}
    T = eltype(out)
    d = ctx.decomp
    q = q1_data(d)
    κk = kernel_coefficient(κ, T)
    backend = compute_backend(d)
    fast = κk isa Number && all(>(1), d.grid.N)
    if fast   # interior nodes 2..N in every direction
        q1_stencil_launch!(backend, out.data, v.data, κk, q, T(cM), T(cK), accumulate)
    end
    launch_interior!(q1_kernel!, d, out.data, v.data, κk, q, T(cM), T(cK), accumulate,
                     dirichlet_flags(ctx.bcs), fast)
    return out
end

# diag contributions: dg += cM M_kk + cK K_kk on free nodes
@kernel function q1_diag_kernel!(dg::AbstractArray{T,D}, κ, q, cM, cK, dirflags, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    k = node_index(I, q.ng)
    if !is_dirichlet_node(k, q.N, dirflags)
        acc = zero(T)
        for s in 0:(1<<D)-1
            E = ntuple(d -> k[d] - 1 + ((s >> (d - 1)) & 1), Val(D))
            if inside_element(E, q.N)
                acc += cM * (q.lumped ? q.mlump : q.Mdiag) + cK * element_kappa(κ, E) * q.Kdiag
            end
        end
        @inbounds dg[I] += acc
    end
end

@kernel function q1_finish_diag_kernel!(dg::AbstractArray{T,D}, q, α, β, dirflags, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    k = node_index(I, q.ng)
    if is_dirichlet_node(k, q.N, dirflags)
        @inbounds dg[I] = one(T)
    else
        mkk = n_adjacent(k, q.N) * (q.lumped ? q.mlump : q.Mdiag)
        @inbounds dg[I] = α * mkk - β * dg[I]
    end
end

# essential BCs: u_k = g(x_k, t) (or 0) on Dirichlet faces
@kernel function q1_dirichlet_kernel!(A::AbstractArray{T}, bc, geom, t, homogeneous, face_offset) where {T}
    I = @index(Global, Cartesian) + face_offset
    @inbounds A[I] = homogeneous ? zero(T) : T(evalbc(bc.g, cell_center(geom, I), t))
end

# natural BCs: F_k += g(x_k, t) Σ_{boundary faces of adjacent elements} κ_E |face| / 2^(D−1)
@kernel function q1_neumann_kernel!(out::AbstractArray{T,D}, bc, κ, q, geom, dim, Eb, area, t,
                                    dirflags, face_offset) where {T,D}
    I = @index(Global, Cartesian) + face_offset
    k = node_index(I, q.ng)
    if !is_dirichlet_node(k, q.N, dirflags)
        w = zero(T)
        for s in 0:(1<<D)-1
            E = ntuple(d -> k[d] - 1 + ((s >> (d - 1)) & 1), Val(D))
            if E[dim] == Eb && inside_element(E, q.N)
                w += element_kappa(κ, E) * area
            end
        end
        @inbounds out[I] += w * T(evalbc(bc.g, cell_center(geom, I), t))
    end
end

# load vector F_k += ∫ f φ_k ≈ Σ_j M_kj f(x_j, t)  (f interpolated, then integrated exactly)
# consistent mass: gather over neighbouring nodes; lumped: m_k f(x_k, t)
@inline function q1_load(q, geom, k::NTuple{D,Int}, I::CartesianIndex{D}, ::Type{T}, g::G) where {D,T,G}
    NC = 1 << D
    if q.lumped
        return n_adjacent(k, q.N) * q.mlump * T(g(I))
    end
    acc = zero(T)
    for s in 0:NC-1
        E = ntuple(d -> k[d] - 1 + ((s >> (d - 1)) & 1), Val(D))
        if inside_element(E, q.N)
            a = (NC - 1) - s
            for b in 0:NC-1
                J = CartesianIndex(ntuple(d -> I[d] - ((a >> (d - 1)) & 1) + ((b >> (d - 1)) & 1), Val(D)))
                acc += q1_entries(a, b, q.h)[2] * T(g(J))
            end
        end
    end
    return acc
end

struct _SourceAt{F,G,Tt}
    f::F
    geom::G
    t::Tt
end
@inline (s::_SourceAt)(J) = evalsource(s.f, cell_center(s.geom, J), s.t)

struct _CouplingAt{F,G,Tt,A}
    f::F
    geom::G
    t::Tt
    arrays::A
end
@inline (c::_CouplingAt)(J) = c.f(cell_center(c.geom, J), c.t, map(a -> @inbounds(a[J]), c.arrays)...)

@kernel function q1_source_kernel!(out::AbstractArray{T}, f, geom, q, t, offset) where {T}
    I = @index(Global, Cartesian) + offset
    k = node_index(I, q.ng)
    @inbounds out[I] += q1_load(q, geom, k, I, T, _SourceAt(f, geom, t))
end

@kernel function q1_coupling_kernel!(out::AbstractArray{T}, f, arrays, geom, q, t, offset) where {T}
    I = @index(Global, Cartesian) + offset
    k = node_index(I, q.ng)
    @inbounds out[I] += q1_load(q, geom, k, I, T, _CouplingAt(f, geom, t, arrays))
end

# ----------------------------------------------------------------------------
# Hooks (mass matrix, constraints, essential BCs)
# ----------------------------------------------------------------------------

apply_mass!(out::Field, v::Field, α, ctx::Q1Context) = q1_apply!(out, v, zero(eltype(out)), α, 0, false, ctx)

function constrain_residual!(res::Field, ctx::Q1Context)
    _fill_dirichlet!(res, ctx.bcs, zero(eltype(res)), true)
    return res
end

function finish_diagonal!(dg::Field, α, β, ctx::Q1Context)
    T = eltype(dg)
    launch_interior!(q1_finish_diag_kernel!, ctx.decomp, dg.data, q1_data(ctx.decomp), T(α), T(β),
                     dirichlet_flags(ctx.bcs))
    return dg
end

function _fill_dirichlet!(f::Field{D}, bcs::BoundaryConditions{D}, t, homogeneous::Bool) where {D}
    d = f.decomp
    for dim in 1:D, side in 1:2
        bc = bcs[dim, side]
        bc isa Dirichlet || continue
        face = face_indices(d, dim, side)
        face_offset = first(face) - oneunit(first(face))
        q1_dirichlet_kernel!(compute_backend(d))(f.data, bc, geometry(d), t, homogeneous, face_offset;
                                                 ndrange=size(face))
    end
    return f
end

"Q1: there are no ghost values to fill; impose the essential (Dirichlet) nodal values."
function fill_ghosts!(::Q1Space, f::Field{D}, bcs::BoundaryConditions{D}, t, homogeneous::Bool) where {D}
    tk = (homogeneous || t === nothing) ? zero(eltype(f)) : t
    return _fill_dirichlet!(f, bcs, tk, homogeneous)
end

# ----------------------------------------------------------------------------
# Galerkin forms of the terms
# ----------------------------------------------------------------------------

"κ(x) for Q1 is element-wise: evaluated once at element centres."
function Diffusion(κfun::Function, decomp::Q1Space{D,T}) where {D,T}
    g = decomp.grid
    K = [T(κfun(ntuple(d -> g.lo[d] + (E[d] - T(0.5)) * g.h[d], Val(D)))) for E in CartesianIndices(g.N)]
    return Diffusion(to_device(decomp, K))
end

function rhs!(out::Field, term::Diffusion, u::Field, ctx::Q1Context, t)
    q1_apply!(out, u, term.κ, 0, -1, true, ctx)           # F += −K u
    add_neumann!(out, term, ctx, t)                        # F += ∮ κ g φ
    return out
end

jvp!(out::Field, term::Diffusion, v::Field, ctx::Q1Context, scale, c1, accumulate) =
    q1_apply!(out, v, term.κ, c1, -scale, accumulate, ctx)   # L v = −K v

function add_diagonal!(dg::Field, term::Diffusion, ctx::Q1Context)
    T = eltype(dg)
    launch_interior!(q1_diag_kernel!, ctx.decomp, dg.data, kernel_coefficient(term.κ, T), q1_data(ctx.decomp),
                     zero(T), -one(T), dirichlet_flags(ctx.bcs))
    return dg
end

function add_neumann!(out::Field{D}, term::Diffusion, ctx::Q1Context, t) where {D}
    d = ctx.decomp
    T = eltype(out)
    q = q1_data(d)
    for dim in 1:D, side in 1:2
        bc = ctx.bcs[dim, side]
        (bc isa Neumann && !(bc.g isa Number && iszero(bc.g))) || continue
        face = face_indices(d, dim, side)
        face_offset = first(face) - oneunit(first(face))
        Eb = side == 1 ? 1 : d.grid.N[dim]
        area = prod((d.grid.h[e] for e in 1:D if e != dim); init=one(T)) / (1 << (D - 1))
        q1_neumann_kernel!(compute_backend(d))(out.data, bc, kernel_coefficient(term.κ, T), q, geometry(d),
                                               dim, Eb, T(area), t, dirichlet_flags(ctx.bcs), face_offset;
                                               ndrange=size(face))
    end
    return out
end

function rhs!(out::Field, term::Source, u::Field, ctx::Q1Context, t)
    launch_interior!(q1_source_kernel!, ctx.decomp, out.data, term.f, geometry(ctx.decomp), q1_data(ctx.decomp), t)
    return out
end

# −k u in weak form is −k M u (same mass matrix as the time derivative)
rhs!(out::Field, term::LinearReaction, u::Field, ctx::Q1Context, t) =
    q1_apply!(out, u, zero(eltype(out)), -term.k, 0, true, ctx)

jvp!(out::Field, term::LinearReaction, v::Field, ctx::Q1Context, scale, c1, accumulate) =
    q1_apply!(out, v, zero(eltype(out)), c1 - scale * term.k, 0, accumulate, ctx)

function add_diagonal!(dg::Field, term::LinearReaction, ctx::Q1Context)
    T = eltype(dg)
    launch_interior!(q1_diag_kernel!, ctx.decomp, dg.data, zero(T), q1_data(ctx.decomp),
                     T(-term.k), zero(T), dirichlet_flags(ctx.bcs))
    return dg
end

function rhs!(out::Field, term::FieldCoupling, u::Field, ctx::Q1Context, t)
    arrays = map(s -> ctx.fields[s].data, term.sources)
    launch_interior!(q1_coupling_kernel!, ctx.decomp, out.data, term.f, arrays, geometry(ctx.decomp),
                     q1_data(ctx.decomp), t)
    return out
end

# ----------------------------------------------------------------------------
# Galerkin advection:  C_ij = ∫ φ_i (a·∇φ_j) dΩ   (non-symmetric; solved with GMRES)
# ----------------------------------------------------------------------------
#=
The advection matrix for a constant, divergence-free velocity a, built node-centrically like
K and M. Each element contributes  Ce[a,b] = ∫_E φ_a (a·∇φ_b), a tensor product of 1D factors
(like q1_reference): the 1D gradient–mass matrix G (entries ±1/2, independent of h) in the
advected direction, the 1D consistent mass in the others.  C is non-symmetric, so a problem
with this term uses GMRES (is_symmetric(::Advection) = false already routes it there).
Phase C — steady only, constant velocity; SUPG stabilisation is added on top (see
docs/phase_c_supg_spec.md).
=#

"""
    q1_advection_entry(a, b, h, avel) -> Ce[a,b]

Element advection entry `∫_E φ_a (avel·∇φ_b)` for bit-encoded corners `a, b` (bit d−1 is
direction d, as in `q1_entries`), computed arithmetically — no run-time tuple table, which
would spill to local memory on GPUs:
    Ce[a,b] = Σ_d avel[d] · G_d · Π_{e≠d} m_e,   G_d = (b_d==1 ? +1 : −1)/2,
    m_e = h_e (2 if a_e==b_e else 1)/6 = the 1D consistent-mass factor.
G is the 1D gradient–mass factor ∫ N_i dN_j/dx·dx, which is ±1/2 (independent of h and a_d).
"""
@inline function q1_advection_entry(a::Int, b::Int, h::NTuple{D,T}, avel::NTuple{D,T}) where {D,T}
    m = ntuple(e -> h[e] * ((((a >> (e - 1)) & 1) == ((b >> (e - 1)) & 1)) ? T(2) : one(T)) / 6, Val(D))
    Mall = prod(m)
    return sum(ntuple(d -> avel[d] * ((((b >> (d - 1)) & 1) == 1) ? one(T) : -one(T)) / 2 * (Mall / m[d]), Val(D)))
end

"""
    q1_supg_entry(a, b, h, avel, τ) -> Se[a,b]

SUPG streamline element entry `∫_E τ (avel·∇φ_a)(avel·∇φ_b) = τ Σ_d Σ_e a_d a_e ∫ ∂_d φ_a ∂_e φ_b`.
Each `∫ ∂_d φ_a ∂_e φ_b` is a tensor product of 1D factors: 1D stiffness `(a_g==b_g ? 1:−1)/h_g`
when g = d = e; the 1D gradient factors `(a_g==1 ? 1:−1)/2` (direction d) and `(b_g==1 ? 1:−1)/2`
(direction e) for the off-diagonal g; the 1D mass `h_g(a_g==b_g ? 2:1)/6` otherwise. Symmetric.
(Runtime d,e,g loops here are a known GPU-perf cost to be optimised later; constant velocity.)
"""
@inline function q1_supg_entry(a::Int, b::Int, h::NTuple{D,T}, avel::NTuple{D,T}, τ::T) where {D,T}
    s = zero(T)
    for d in 1:D, e in 1:D
        p = one(T)
        for g in 1:D
            ag = (a >> (g - 1)) & 1
            bg = (b >> (g - 1)) & 1
            if g == d && g == e
                p *= (ag == bg ? one(T) : -one(T)) / h[g]
            elseif g == d
                p *= (ag == 1 ? one(T) : -one(T)) / 2
            elseif g == e
                p *= (bg == 1 ? one(T) : -one(T)) / 2
            else
                p *= h[g] * (ag == bg ? T(2) : one(T)) / 6
            end
        end
        s += avel[d] * avel[e] * p
    end
    return τ * s
end

"Combined advection (+ SUPG when τ≠0) element entry."
@inline function q1_adv_supg_entry(a::Int, b::Int, h::NTuple{D,T}, avel::NTuple{D,T}, τ::T) where {D,T}
    c = q1_advection_entry(a, b, h, avel)
    return iszero(τ) ? c : c + q1_supg_entry(a, b, h, avel, τ)
end

"""
    q1_supg_tau(avel, h, κ) -> τ

Optimal ("doubly-asymptotic") SUPG parameter `τ = (hs/2|a|)(coth Pe^h − 1/Pe^h)`,
`Pe^h = |a| hs/(2κ)`, with streamline element length `hs = Σ_d |a_d| h_d / |a|` (= h in 1D).
Nodally exact for 1D linear elements. τ → 0 as |a| → 0.
"""
@inline function q1_supg_tau(avel::NTuple{D,T}, h::NTuple{D,T}, κ::T) where {D,T}
    amag = sqrt(sum(ntuple(d -> avel[d]^2, Val(D))))
    amag <= eps(T) && return zero(T)
    hs = sum(ntuple(d -> abs(avel[d]) * h[d], Val(D))) / amag
    Pe = amag * hs / (2κ)
    ξ = Pe > T(1e-6) ? (coth(Pe) - inv(Pe)) : Pe / 3    # ξ → Pe/3 as Pe → 0
    return hs / (2amag) * ξ
end

# (A v)_k = Σ_{E∋k} Σ_b Ae[a_E,b] v[node(E,b)], Ae = C (+ S if τ≠0);  out = base + cC·(A v).
# Dirichlet node: identity row (out = v) when not accumulating, untouched otherwise — as in q1_kernel!.
@kernel function q1_advection_kernel!(out::AbstractArray{T,D}, @Const(v), avel, τ, q, cC, accumulate,
                                      dirflags, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    k = node_index(I, q.ng)
    if is_dirichlet_node(k, q.N, dirflags)
        if !accumulate
            @inbounds out[I] = v[I]
        end
    else
        NC = 1 << D
        acc = zero(T)
        for s in 0:NC-1
            E = ntuple(d -> k[d] - 1 + ((s >> (d - 1)) & 1), Val(D))
            if inside_element(E, q.N)
                a = (NC - 1) - s                    # local corner of node k in element E
                for b in 0:NC-1
                    J = CartesianIndex(ntuple(d -> I[d] - ((a >> (d - 1)) & 1) + ((b >> (d - 1)) & 1), Val(D)))
                    @inbounds acc += q1_adv_supg_entry(a, b, q.h, avel, τ) * v[J]
                end
            end
        end
        base = accumulate ? (@inbounds out[I]) : zero(T)
        @inbounds out[I] = base + cC * acc
    end
end

# Velocity for the FE advection path: a constant NTuple, converted to the field eltype (a
# Float64 velocity in a Float32 kernel would silently promote everything to slow FP64).
@inline _q1_velocity(a::Tuple, ::Type{T}) where {T} = map(x -> T(x), a)
_q1_velocity(::Any, ::Type) =
    throw(ArgumentError("Q1 (finite-element) advection needs a constant NTuple velocity; " *
                        "a functional velocity is not yet supported (see docs/phase_c_supg_spec.md)."))

"out = base + cC·(A v) on free nodes, A = C (+ S if τ≠0); base = out when accumulating, else 0."
function q1_advection_apply!(out::Field{D}, v::Field{D}, avel, τ, cC, accumulate::Bool, ctx::Q1Context) where {D}
    launch_interior!(q1_advection_kernel!, ctx.decomp, out.data, v.data, avel, τ, q1_data(ctx.decomp),
                     cC, accumulate, dirichlet_flags(ctx.bcs))
    return out
end

# The scheme fixes the stabilisation τ: Galerkin → 0, SUPG → optimal τ (needs κ, |a|, h).
@inline _supg_tau(::Galerkin, avel, h, ::Type{T}) where {T} = zero(T)
@inline _supg_tau(s::SUPG, avel, h, ::Type{T}) where {T} = q1_supg_tau(avel, h, T(s.κ))

# SUPG consistency load:  F_i += Σ_{E∋i} Σ_b τ [∫_E (a·∇φ_i) φ_b] f(x_b)
#   = τ Σ_b Ce[b, a_i] f(x_b)  (f interpolated at the nodes). No-op for Galerkin / f = 0.
@kernel function q1_supg_load_kernel!(out::AbstractArray{T,D}, f, avel, τ, geom, q, t, dirflags, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    k = node_index(I, q.ng)
    if !is_dirichlet_node(k, q.N, dirflags)
        NC = 1 << D
        acc = zero(T)
        for s in 0:NC-1
            E = ntuple(d -> k[d] - 1 + ((s >> (d - 1)) & 1), Val(D))
            if inside_element(E, q.N)
                a = (NC - 1) - s                    # local corner of node i = k
                for b in 0:NC-1
                    J = CartesianIndex(ntuple(d -> I[d] - ((a >> (d - 1)) & 1) + ((b >> (d - 1)) & 1), Val(D)))
                    acc += q1_advection_entry(b, a, q.h, avel) * T(evalsource(f, cell_center(geom, J), t))
                end
            end
        end
        @inbounds out[I] += τ * acc
    end
end

@inline add_supg_load!(out::Field, ::Galerkin, avel, τ, ctx::Q1Context, t) = out
@inline add_supg_load!(out::Field, ::SUPG{<:Any,Nothing}, avel, τ, ctx::Q1Context, t) = out
function add_supg_load!(out::Field, s::SUPG, avel, τ, ctx::Q1Context, t)
    launch_interior!(q1_supg_load_kernel!, ctx.decomp, out.data, s.source, avel, τ,
                     geometry(ctx.decomp), q1_data(ctx.decomp), t, dirichlet_flags(ctx.bcs))
    return out
end

# F += −(C + S) u + (SUPG consistency load)   (S and load are 0 for Galerkin)
function rhs!(out::Field, term::Advection{V,S}, u::Field, ctx::Q1Context, t) where {V,S<:Union{Galerkin,SUPG}}
    T = eltype(out)
    avel = _q1_velocity(term.velocity, T)
    τ = _supg_tau(term.scheme, avel, q1_data(ctx.decomp).h, T)
    q1_advection_apply!(out, u, avel, τ, -one(T), true, ctx)
    add_supg_load!(out, term.scheme, avel, τ, ctx, t)
    return out
end

# Implicit treatment: the operator joins J = αM − βL with L = −(C+S), so
#   out = (accumulate ? out : 0) + c1·(M v) + scale·(L v) = … + c1·(M v) − scale·((C+S) v).
# For a steady solve α = c1 = 0, so only the −scale·((C+S) v) part runs; the mass branch is for
# a transient θ-step (out of scope now, kept correct). Non-symmetric ⇒ GMRES.
function jvp!(out::Field, term::Advection{V,S}, v::Field, ctx::Q1Context, scale, c1, accumulate) where {V,S<:Union{Galerkin,SUPG}}
    T = eltype(out)
    avel = _q1_velocity(term.velocity, T)
    τ = _supg_tau(term.scheme, avel, q1_data(ctx.decomp).h, T)
    if iszero(c1)
        q1_advection_apply!(out, v, avel, τ, T(-scale), accumulate, ctx)
    else
        q1_apply!(out, v, zero(T), T(c1), zero(T), accumulate, ctx)       # base + c1·(M v), Dirichlet identity
        q1_advection_apply!(out, v, avel, τ, T(-scale), true, ctx)         # += −scale·((C+S) v) on free nodes
    end
    return out
end

# diag(L) = −(C+S)_kk = −Σ_{E∋k} Ae[a_E,a_E]. The Galerkin diagonal ~cancels at symmetric
# interior nodes; the symmetric SUPG part does not, so it stiffens the Jacobi preconditioner.
@kernel function q1_advection_diag_kernel!(dg::AbstractArray{T,D}, avel, τ, q, dirflags, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    k = node_index(I, q.ng)
    if !is_dirichlet_node(k, q.N, dirflags)
        acc = zero(T)
        NC = 1 << D
        for s in 0:NC-1
            E = ntuple(d -> k[d] - 1 + ((s >> (d - 1)) & 1), Val(D))
            if inside_element(E, q.N)
                a = (NC - 1) - s
                acc += q1_adv_supg_entry(a, a, q.h, avel, τ)
            end
        end
        @inbounds dg[I] -= acc
    end
end

function add_diagonal!(dg::Field, term::Advection{V,S}, ctx::Q1Context) where {V,S<:Union{Galerkin,SUPG}}
    T = eltype(dg)
    avel = _q1_velocity(term.velocity, T)
    τ = _supg_tau(term.scheme, avel, q1_data(ctx.decomp).h, T)
    launch_interior!(q1_advection_diag_kernel!, ctx.decomp, dg.data, avel, τ,
                     q1_data(ctx.decomp), dirichlet_flags(ctx.bcs))
    return dg
end

# ----------------------------------------------------------------------------
# Integrals and errors with nodal (lumped-mass) weights:  ∫ u ≈ Σ_k m_k u_k = 1ᵀ M u
# ----------------------------------------------------------------------------

@inline function _q1_weighted_cell(I, u, q)
    k = node_index(I, q.ng)
    return (@inbounds(n_adjacent(k, q.N) * q.mlump * u[I]), zero(eltype(u)))
end

integrate(::Q1Space, f::Field) =
    interior_reduce2(_q1_weighted_cell, f.decomp, f.data, q1_data(f.decomp))[1]

function error_norms(::Q1Space, f::Field, exact::Function)
    T = eltype(f)
    q = q1_data(f.decomp)
    U = to_host(f)
    s2 = zero(T)
    smax = zero(T)
    for I in interior_indices(f.decomp)
        e = U[I] - exact(cell_center(f.decomp, I))
        s2 += n_adjacent(node_index(I, q.ng), q.N) * q.mlump * e^2
        smax = max(smax, abs(e))
    end
    return (L2=sqrt(global_sum(f.decomp, s2)), Linf=global_max(f.decomp, smax))
end

# ----------------------------------------------------------------------------
# Geometric multigrid support for Q1 (nodal transfers)
#
# The V-cycle, damped-Jacobi smoother and hierarchy in multigrid.jl are
# discretisation-agnostic (they go through apply! and the inverse diagonal), so Q1
# only has to supply grid coarsening and the nodal restriction/prolongation pair.
# Coarsening halves the ELEMENTS per direction, so the nodes nest: coarse node j
# sits on fine node 2j−1. Prolongation is bilinear interpolation; restriction is its
# scaled transpose, the full-weighting [½ 1 ½]ᴰ stencil. Unlike the finite-volume
# transfers there is no 1/2ᴰ factor (that normalises cell averages) and no ghost-sign
# folding: Q1 boundary nodes are real DOFs, and the homogeneous correction is zero
# there because the operator keeps identity rows at Dirichlet nodes on every level.
# ----------------------------------------------------------------------------

supports_multigrid(::Q1Space) = true

can_coarsen(d::Q1Space, min_cells) = all(n -> iseven(n) && n ÷ 2 >= min_cells, d.grid.N)

function coarsen(d::Q1Space)
    g = d.grid
    gc = CartesianGrid(g.N .÷ 2, g.lo, g.hi; T=eltype(g))
    return Q1Space(gc; backend=compute_backend(d), mass=(d.lumped ? :lumped : :consistent))
end

"Nodal full-weighting restriction rc = Pᵀ rf (the [½ 1 ½]ᴰ stencil; FE scaling, no 1/2ᴰ)."
@kernel function q1_restrict_kernel!(rc::AbstractArray{T,D}, @Const(rf), Nf, ng, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    c = ntuple(d -> I[d] - ng, Val(D))                       # 1-based coarse node
    acc = zero(T)
    for j in 0:(3^D - 1)                                     # fine nodes 2c−1 + {−1,0,1} per dim
        o = ntuple(d -> (j ÷ 3^(d - 1)) % 3 - 1, Val(D))
        f = ntuple(d -> 2c[d] - 1 + o[d], Val(D))
        valid = true
        w = one(T)
        for d in 1:D
            valid &= 1 <= f[d] <= Nf[d]
            w *= iszero(o[d]) ? one(T) : T(0.5)
        end
        if valid
            @inbounds acc += w * rf[CartesianIndex(ntuple(d -> f[d] + ng, Val(D)))]
        end
    end
    @inbounds rc[I] = acc
end

"Nodal bilinear prolongation zf += P ec."
@kernel function q1_prolong_add_kernel!(zf::AbstractArray{T,D}, @Const(ec), Nc, ng, offset) where {T,D}
    I = @index(Global, Cartesian) + offset
    f = ntuple(d -> I[d] - ng, Val(D))                       # 1-based fine node
    acc = zero(T)
    for j in 0:(1 << D - 1)                                  # per even dim pick lower/upper parent
        valid = true
        w = one(T)
        c = ntuple(Val(D)) do d
            isodd(f[d]) ? ((f[d] + 1) >> 1) : ((f[d] >> 1) + ((j >> (d - 1)) & 1))
        end
        for d in 1:D
            if isodd(f[d])
                ((j >> (d - 1)) & 1) == 1 && (valid = false) # coincident node: count once
            else
                w *= T(0.5)
            end
            valid &= 1 <= c[d] <= Nc[d]
        end
        if valid
            @inbounds acc += w * ec[CartesianIndex(ntuple(d -> c[d] + ng, Val(D)))]
        end
    end
    @inbounds zf[I] += acc
end

"rc = R rf  — Q1 nodal restriction."
function mg_restrict!(rc::Field{D,T,A,<:Q1Space}, rf::Field, ::MGHierarchy) where {D,T,A}
    launch_interior!(q1_restrict_kernel!, rc.decomp, rc.data, rf.data,
                     local_size(rf.decomp), ghost_width(rc.decomp))
end

"zf += P ec  — Q1 nodal prolongation."
function mg_prolong_add!(zf::Field{D,T,A,<:Q1Space}, ec::Field, ::MGHierarchy) where {D,T,A}
    launch_interior!(q1_prolong_add_kernel!, zf.decomp, zf.data, ec.data,
                     local_size(ec.decomp), ghost_width(zf.decomp))
end

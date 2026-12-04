#=
Physical boundary conditions, imposed through the first ghost layer.

For a boundary face between owned cell I and ghost cell G (spacing h):

  Dirichlet u = g on the face:     u_G = 2g - u_I
      (the linear interpolant between the two cell centres hits g at the face: 2nd order)

  Neumann  du/dn = g (outward):     u_G = u_I + h*g
      (central difference across the face)

Only faces that `is_physical_boundary` reports are filled here. Faces shared with a
neighbouring process are filled by `exchange_halo!`. Corner/edge ghosts are never
filled because the 2nd-order diffusion stencil does not read them.

BC data `g` may be a number or a function g(x, t). Functions are evaluated inside a
device kernel, so on a GPU they must be GPU-compatible (plain math, closures over
numbers/tuples are fine; closures over host arrays or Dicts are not).
=#

abstract type AbstractBC end

"""
    Dirichlet(g)

Prescribed value on the face. `g` is a number or a function `g(x, t)` of the face-centre
coordinates and time.
"""
struct Dirichlet{G} <: AbstractBC
    g::G
end

"""
    Neumann(g)

Prescribed *outward* normal derivative `du/dn = g`. `g` is a number or `g(x, t)`.
(Flux leaving the domain is `-κ g`.)
"""
struct Neumann{G} <: AbstractBC
    g::G
end

@inline evalbc(g::Number, x, t) = g
@inline evalbc(g::Function, x, t) = g(x, t)

"""
How a homogeneous version of the BC changes the diagonal of the diffusion operator
relative to an interior face. Dirichlet: u_G = -u_I doubles the face coefficient.
Neumann: u_G = u_I removes it.
"""
diag_weight(::Dirichlet) = 2
diag_weight(::Neumann) = 0

# ghost value from (interior value, BC data, spacing):  kernel-side rules
@inline ghost_value(::Dirichlet, uI, g, h) = 2g - uI
@inline ghost_value(::Neumann, uI, g, h) = uI + h * g

"""
    BoundaryConditions((low1, high1), (low2, high2), ...)

One `(low, high)` pair per dimension, e.g. in 2D

    BoundaryConditions((Dirichlet(0), Dirichlet(1)),   # x = lo, x = hi
                       (Neumann(0),   Neumann(0)))     # y = lo, y = hi
"""
struct BoundaryConditions{D}
    faces::NTuple{D,Tuple{AbstractBC,AbstractBC}}
end

BoundaryConditions(faces::Vararg{Tuple{AbstractBC,AbstractBC},D}) where {D} =
    BoundaryConditions{D}(faces)

"Same BC on every face of a `D`-dimensional box."
uniform_bcs(D::Integer, bc::AbstractBC) = BoundaryConditions(ntuple(_ -> (bc, bc), D)...)

Base.getindex(b::BoundaryConditions, dim::Integer, side::Integer) = b.faces[dim][side]
Base.ndims(::BoundaryConditions{D}) where {D} = D

@kernel function bc_face_kernel!(A::AbstractArray{T}, bc, geom, dim, side, ghost_step, h, t,
                                 homogeneous, face_offset) where {T}
    J = @index(Global, Cartesian)
    I = J + face_offset
    G = I + ghost_step
    g = homogeneous ? zero(T) : T(evalbc(bc.g, face_center(geom, I, dim, side), t))
    @inbounds A[G] = ghost_value(bc, A[I], g, h)
end

function fill_face!(A::AbstractArray{T,D}, bc::AbstractBC, decomp, dim, side, t,
                    homogeneous::Bool) where {T,D}
    face = face_indices(decomp, dim, side)
    face_offset = first(face) - oneunit(first(face))
    ghost_step = (side == 1 ? -1 : 1) * unit(Val(D), dim)
    h = global_grid(decomp).h[dim]
    bc_face_kernel!(compute_backend(decomp))(A, bc, geometry(decomp), dim, side, ghost_step,
                                             h, t, homogeneous, face_offset; ndrange=size(face))
    return A
end

"""
    fill_ghosts!(f, bcs, t; homogeneous=false)

1. exchange ghost cells with neighbouring processes (no-op in serial),
2. impose physical BCs on the remaining faces.

`homogeneous=true` imposes the BCs with zero data. This is what the *linearised*
operator (used inside the linear solver) needs.
"""
fill_ghosts!(f::Field{D}, bcs::BoundaryConditions{D}, t; homogeneous::Bool=false) where {D} =
    fill_ghosts!(f.decomp, f, bcs, t, homogeneous)

# finite volume (any cell-centred decomposition)
function fill_ghosts!(::AbstractDecomposition, f::Field{D}, bcs::BoundaryConditions{D}, t,
                      homogeneous::Bool) where {D}
    exchange_halo!(f.decomp, f.data)
    # never hand `nothing` to a device kernel: even an unreachable g(x, nothing) must compile
    tk = (homogeneous || t === nothing) ? zero(eltype(f)) : t
    for dim in 1:D, side in 1:2
        if is_physical_boundary(f.decomp, dim, side)
            fill_face!(f.data, bcs[dim, side], f.decomp, dim, side, tk, homogeneous)
        end
    end
    return f
end

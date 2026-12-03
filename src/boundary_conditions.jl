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

function fill_face!(A::AbstractArray{T,D}, bc::Dirichlet, decomp, dim, side, t,
                    homogeneous::Bool) where {T,D}
    σ = side == 1 ? -1 : 1
    e = unit(Val(D), dim)
    @inbounds for I in face_indices(decomp, dim, side)
        G = I + σ * e
        g = homogeneous ? zero(T) : T(evalbc(bc.g, face_center(decomp, I, dim, side), t))
        A[G] = 2g - A[I]
    end
    return A
end

function fill_face!(A::AbstractArray{T,D}, bc::Neumann, decomp, dim, side, t,
                    homogeneous::Bool) where {T,D}
    σ = side == 1 ? -1 : 1
    e = unit(Val(D), dim)
    h = global_grid(decomp).h[dim]
    @inbounds for I in face_indices(decomp, dim, side)
        G = I + σ * e
        g = homogeneous ? zero(T) : T(evalbc(bc.g, face_center(decomp, I, dim, side), t))
        A[G] = A[I] + h * g
    end
    return A
end

"""
    fill_ghosts!(f, bcs, t; homogeneous=false)

1. exchange ghost cells with neighbouring processes (no-op in serial),
2. impose physical BCs on the remaining faces.

`homogeneous=true` imposes the BCs with zero data. This is what the *linearised*
operator (used inside the linear solver) needs.
"""
function fill_ghosts!(f::Field{D}, bcs::BoundaryConditions{D}, t; homogeneous::Bool=false) where {D}
    exchange_halo!(f.decomp, f.data)
    for dim in 1:D, side in 1:2
        if is_physical_boundary(f.decomp, dim, side)
            fill_face!(f.data, bcs[dim, side], f.decomp, dim, side, t, homogeneous)
        end
    end
    return f
end

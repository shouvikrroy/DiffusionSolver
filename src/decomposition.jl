#=
Domain decomposition: the ONLY place in the code that knows about parallelism.

Every other layer talks to the decomposition through the interface below.
Serial execution is just the trivial decomposition: one block, all faces physical,
halo exchange is a no-op, reductions are the identity.

An MPI backend (`MPIDecomposition`) will implement exactly the same functions:
    - local_size / global_offset   -> from a Cartesian process grid (MPI.Cart_create)
    - is_physical_boundary         -> false on faces shared with a neighbour rank
    - exchange_halo!               -> Isend/Irecv of the ghost slabs, then Waitall
    - global_sum / global_max      -> MPI.Allreduce
Nothing in fields/terms/operators/solvers has to change when it is added.
=#

"""
    AbstractDecomposition{D}

Interface every decomposition must implement:

| function                                | returns                                               |
|:----------------------------------------|:------------------------------------------------------|
| `global_grid(d)`                        | the global `CartesianGrid`                            |
| `ghost_width(d)`                        | number of ghost layers per side                       |
| `local_size(d)`                         | `NTuple{D,Int}` cells owned by this process           |
| `global_offset(d)`                      | `NTuple{D,Int}` global index of first owned cell - 1  |
| `is_physical_boundary(d, dim, side)`    | `true` if that face of the local block is a domain boundary (`side` 1 = low, 2 = high) |
| `exchange_halo!(d, A)`                  | fill ghost cells shared with neighbour processes      |
| `global_sum(d, x)`, `global_max(d, x)`  | reductions over all processes                         |
| `rank(d)`, `nranks(d)`                  | process id (0-based) and count                        |
"""
abstract type AbstractDecomposition{D} end

function global_grid end
function ghost_width end
function local_size end
function global_offset end
function is_physical_boundary end
function exchange_halo! end
function global_sum end
function global_max end
function rank end
function nranks end

is_root(d::AbstractDecomposition) = rank(d) == 0

# ----------------------------------------------------------------------------
# Serial decomposition
# ----------------------------------------------------------------------------

"""
    SerialDecomposition(grid; ghost_width=1)

Single process owns the whole grid. Every block face is a physical boundary.
"""
struct SerialDecomposition{D,T} <: AbstractDecomposition{D}
    grid::CartesianGrid{D,T}
    ng::Int
end

function SerialDecomposition(grid::CartesianGrid; ghost_width::Integer=1)
    ghost_width >= 1 || throw(ArgumentError("ghost_width must be at least 1"))
    return SerialDecomposition(grid, Int(ghost_width))
end

global_grid(d::SerialDecomposition) = d.grid
ghost_width(d::SerialDecomposition) = d.ng
local_size(d::SerialDecomposition) = d.grid.N
global_offset(::SerialDecomposition{D}) where {D} = ntuple(_ -> 0, Val(D))
is_physical_boundary(::SerialDecomposition, dim::Integer, side::Integer) = true
exchange_halo!(::SerialDecomposition, A::AbstractArray) = A
global_sum(::SerialDecomposition, x) = x
global_max(::SerialDecomposition, x) = x
rank(::SerialDecomposition) = 0
nranks(::SerialDecomposition) = 1

# ----------------------------------------------------------------------------
# Generic helpers, written only against the interface above
# ----------------------------------------------------------------------------

Base.eltype(d::AbstractDecomposition) = eltype(global_grid(d))
Base.ndims(::AbstractDecomposition{D}) where {D} = D

"Size of the local array including ghost layers."
array_size(d::AbstractDecomposition) = local_size(d) .+ 2 * ghost_width(d)

"CartesianIndices of the owned (non-ghost) cells in the local array."
function interior_indices(d::AbstractDecomposition{D}) where {D}
    ng = ghost_width(d)
    n = local_size(d)
    return CartesianIndices(ntuple(k -> (ng + 1):(ng + n[k]), Val(D)))
end

"Owned cells adjacent to face (`dim`, `side`) of the local block."
function face_indices(d::AbstractDecomposition{D}, dim::Integer, side::Integer) where {D}
    ng = ghost_width(d)
    n = local_size(d)
    edge = side == 1 ? ng + 1 : ng + n[dim]
    return CartesianIndices(ntuple(k -> k == dim ? (edge:edge) : ((ng + 1):(ng + n[k])), Val(D)))
end

"Unit CartesianIndex in direction `dim`."
@inline unit(::Val{D}, dim::Integer) where {D} = CartesianIndex(ntuple(k -> k == dim ? 1 : 0, Val(D)))

"""
    cell_center(d, I)

Physical coordinates of the centre of local cell `I` (works for ghost cells too,
which simply lie outside the local block).
"""
@inline function cell_center(d::AbstractDecomposition{D}, I::CartesianIndex{D}) where {D}
    g = global_grid(d)
    T = eltype(g)
    ng = ghost_width(d)
    off = global_offset(d)
    return ntuple(k -> g.lo[k] + (off[k] + I[k] - ng - T(0.5)) * g.h[k], Val(D))
end

"Centre of face (`dim`, `side`) of local cell `I`."
@inline function face_center(d::AbstractDecomposition{D}, I::CartesianIndex{D},
                             dim::Integer, side::Integer) where {D}
    x = cell_center(d, I)
    g = global_grid(d)
    s = side == 1 ? -1 : 1
    return ntuple(k -> k == dim ? x[k] + s * g.h[k] / 2 : x[k], Val(D))
end

#=
Domain decomposition: the ONLY place in the code that knows about parallelism,
both across processes (MPI, later) and on the node (CPU threads / GPU, via the
KernelAbstractions backend stored here).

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
| `global_sum(d, x)`, `global_max(d, x)`  | reductions over all processes (`x` may be a tuple)    |
| `rank(d)`, `nranks(d)`                  | process id (0-based) and count                        |
| `compute_backend(d)`                    | KernelAbstractions backend: `CPU()`, `CUDABackend()`, ... |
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
function compute_backend end

is_root(d::AbstractDecomposition) = rank(d) == 0

"Default compute backend: KernelAbstractions' CPU backend."
default_backend() = KernelAbstractions.CPU()

# ----------------------------------------------------------------------------
# Serial decomposition
# ----------------------------------------------------------------------------

"""
    SerialDecomposition(grid; ghost_width=1, backend=default_backend())

Single process owns the whole grid. Every block face is a physical boundary.
`backend` selects where arrays live and kernels run, e.g. `CUDABackend()` from CUDA.jl.
"""
struct SerialDecomposition{D,T,B} <: AbstractDecomposition{D}
    grid::CartesianGrid{D,T}
    ng::Int
    backend::B
end

function SerialDecomposition(grid::CartesianGrid; ghost_width::Integer=1, backend=default_backend())
    ghost_width >= 1 || throw(ArgumentError("ghost_width must be at least 1"))
    return SerialDecomposition(grid, Int(ghost_width), backend)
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
compute_backend(d::SerialDecomposition) = d.backend

# ----------------------------------------------------------------------------
# Generic helpers, written only against the interface above
# ----------------------------------------------------------------------------

Base.eltype(d::AbstractDecomposition) = eltype(global_grid(d))
Base.ndims(::AbstractDecomposition{D}) where {D} = D

"Size of the local array including ghost layers."
array_size(d::AbstractDecomposition) = local_size(d) .+ 2 * ghost_width(d)

"Allocate a zeroed local array (ghosts included) on the decomposition's backend."
allocate(d::AbstractDecomposition, ::Type{T}=eltype(d)) where {T} =
    KernelAbstractions.zeros(compute_backend(d), T, array_size(d)...)

"Copy a host array to the decomposition's backend."
function to_device(d::AbstractDecomposition, A::Array)
    B = KernelAbstractions.allocate(compute_backend(d), eltype(A), size(A)...)
    copyto!(B, A)
    return B
end

"Block until all kernels launched on the backend have finished (needed for timing)."
synchronize_backend(d::AbstractDecomposition) = KernelAbstractions.synchronize(compute_backend(d))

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

# ----------------------------------------------------------------------------
# Local geometry: a small isbits struct that kernels can carry onto the GPU
# ----------------------------------------------------------------------------

"""
    LocalGeometry

Everything a kernel needs to turn a local array index into physical coordinates.
It is `isbits`, so it can be passed to GPU kernels (the decomposition itself may
hold non-isbits objects such as an MPI communicator).
"""
struct LocalGeometry{D,T}
    lo::NTuple{D,T}
    h::NTuple{D,T}
    offset::NTuple{D,Int}
    ng::Int
    shift::T     # 1/2 for cell-centred unknowns (finite volume), 1 for nodes (Q1 finite elements)
end

"""
Position of an unknown relative to its index: cell centres (1/2) for finite volume.
Nodal discretisations (Q1Space) override this with 1.
"""
dof_shift(::AbstractDecomposition) = 0.5

function geometry(d::AbstractDecomposition)
    g = global_grid(d)
    return LocalGeometry(g.lo, g.h, global_offset(d), ghost_width(d), eltype(g)(dof_shift(d)))
end

"""
    cell_center(g, I)

Physical coordinates of the unknown stored at local index `I`: the centre of cell `I`
for finite volume, the node position for Q1 finite elements. Works for ghost entries
too, which simply lie outside the local block. `g` is a `LocalGeometry` or a decomposition.
"""
@inline function cell_center(g::LocalGeometry{D,T}, I::CartesianIndex{D}) where {D,T}
    return ntuple(k -> g.lo[k] + (g.offset[k] + I[k] - g.ng - g.shift) * g.h[k], Val(D))
end

@inline cell_center(d::AbstractDecomposition, I::CartesianIndex) = cell_center(geometry(d), I)

"Centre of face (`dim`, `side`) of local cell `I`."
@inline function face_center(g::LocalGeometry{D,T}, I::CartesianIndex{D}, dim::Integer,
                             side::Integer) where {D,T}
    x = cell_center(g, I)
    s = side == 1 ? -1 : 1
    return ntuple(k -> k == dim ? x[k] + s * g.h[k] / 2 : x[k], Val(D))
end

@inline face_center(d::AbstractDecomposition, I::CartesianIndex, dim::Integer, side::Integer) =
    face_center(geometry(d), I, dim, side)

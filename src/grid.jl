"""
    CartesianGrid(N, lo, hi; T=Float64)

Global, uniform, cell-centred Cartesian grid in `D = length(N)` dimensions.

- `N`  : number of cells per direction, e.g. `(64, 64)` or `(32, 32, 32)`
- `lo` : lower corner of the domain
- `hi` : upper corner of the domain

The grid only describes *global* geometry. Which cells a process owns, and where
its ghost cells live, is the job of an `AbstractDecomposition`.
"""
struct CartesianGrid{D,T<:AbstractFloat}
    N::NTuple{D,Int}
    lo::NTuple{D,T}
    hi::NTuple{D,T}
    h::NTuple{D,T}
end

function CartesianGrid(N::NTuple{D,Integer}, lo::NTuple{D,Real}, hi::NTuple{D,Real};
                       T::Type{<:AbstractFloat}=Float64) where {D}
    all(>(0), N) || throw(ArgumentError("cell counts must be positive, got $N"))
    lo_ = ntuple(d -> T(lo[d]), Val(D))
    hi_ = ntuple(d -> T(hi[d]), Val(D))
    all(d -> hi_[d] > lo_[d], 1:D) || throw(ArgumentError("hi must exceed lo in every direction"))
    h = ntuple(d -> (hi_[d] - lo_[d]) / N[d], Val(D))
    return CartesianGrid{D,T}(ntuple(d -> Int(N[d]), Val(D)), lo_, hi_, h)
end

Base.ndims(::CartesianGrid{D}) where {D} = D
Base.eltype(::CartesianGrid{D,T}) where {D,T} = T

"Volume (area in 2D) of one cell."
cell_volume(g::CartesianGrid) = prod(g.h)

"Total number of cells in the global grid."
ncells(g::CartesianGrid) = prod(g.N)

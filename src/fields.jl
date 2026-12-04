"""
    Field(name, decomp)

A scalar, cell-centred field on the local block of `decomp`, stored with ghost
layers on the decomposition's backend (CPU `Array`, `CuArray`, ...). `f.data` is the
full local array (ghosts included); `interior(f)` is a view of the owned cells.

Elementwise updates may run over the whole array (ghost values are always refilled
before a stencil reads them), but every *reduction* must go through the interior and
`global_sum`/`global_max`, otherwise it will double count or miss cells in parallel.

On a GPU, never index `f.data[I]` from host code (it is a device array). Use kernels,
broadcasting, or copy to the host with `to_host(f)` for post-processing.
"""
struct Field{D,T,A<:AbstractArray{T,D},Dc<:AbstractDecomposition{D}}
    name::Symbol
    data::A
    decomp::Dc
end

Field(name::Symbol, decomp::AbstractDecomposition) = Field(name, allocate(decomp), decomp)

Base.similar(f::Field, name::Symbol=f.name) = Field(name, allocate(f.decomp, eltype(f)), f.decomp)
Base.copy(f::Field) = Field(f.name, copy(f.data), f.decomp)
Base.copyto!(dst::Field, src::Field) = (copyto!(dst.data, src.data); dst)
Base.eltype(::Field{D,T}) where {D,T} = T

"View of the owned (non-ghost) cells (a device view on GPU backends)."
interior(f::Field) = view(f.data, interior_indices(f.decomp))

"Copy of the full local array (ghosts included) on the host."
to_host(f::Field) = Array(f.data)

"Copy of the owned cells on the host."
host_interior(f::Field) = to_host(f)[interior_indices(f.decomp)]

"""
    set!(f, fun)   # fun(x::NTuple{D}) -> value
    set!(f, value)

Set the owned cells from a function of the cell-centre coordinates, or a constant.
The function is evaluated on the host (so it may be any Julia function) and the
result copied to the device; this is a setup operation, not a hot path.
"""
function set!(f::Field, fun::Function)
    A = to_host(f)
    for I in interior_indices(f.decomp)
        A[I] = fun(cell_center(f.decomp, I))
    end
    copyto!(f.data, A)
    return f
end

function set!(f::Field, value::Number)
    interior(f) .= value
    return f
end

# ---- reductions (device kernels, then global_sum) ---------------------------

@inline _dot_cell(I, a, b) = (@inbounds(a[I] * b[I]), zero(eltype(a)))
@inline _sum_cell(I, a) = (@inbounds(a[I]), zero(eltype(a)))
@inline function _change_cell(I, a, b)
    @inbounds ai = a[I]
    @inbounds bi = b[I]
    return ((ai - bi)^2, ai^2)
end

"Global dot product over owned cells."
dot_interior(a::Field, b::Field) = interior_reduce2(_dot_cell, a.decomp, a.data, b.data)[1]

"Global Euclidean norm over owned cells (unscaled, used by the linear solver)."
norm_interior(a::Field) = sqrt(dot_interior(a, a))

"Integral of the field over the global domain (sum of cell values times cell volume)."
integrate(f::Field) = integrate(f.decomp, f)
integrate(::AbstractDecomposition, f::Field) =
    interior_reduce2(_sum_cell, f.decomp, f.data)[1] * cell_volume(global_grid(f.decomp))

"|a - b| / |a| over owned cells (used for coupling convergence)."
function relative_change(a::Field, b::Field)
    num, den = interior_reduce2(_change_cell, a.decomp, a.data, b.data)
    return sqrt(num / max(den, floatmin(den)))
end

"""
    error_norms(f, exact)   # exact(x::NTuple{D}) -> value

Discrete L2 norm (volume weighted, approximates the continuous L2 norm) and max norm
of `f - exact` at cell centres. Evaluated on the host (post-processing).
"""
error_norms(f::Field, exact::Function) = error_norms(f.decomp, f, exact)

function error_norms(::AbstractDecomposition, f::Field, exact::Function)
    T = eltype(f)
    A = to_host(f)
    s2 = zero(T)
    smax = zero(T)
    for I in interior_indices(f.decomp)
        e = A[I] - exact(cell_center(f.decomp, I))
        s2 += e^2
        smax = max(smax, abs(e))
    end
    V = cell_volume(global_grid(f.decomp))
    return (L2=sqrt(global_sum(f.decomp, s2) * V), Linf=global_max(f.decomp, smax))
end

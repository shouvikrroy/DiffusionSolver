"""
    Field(name, decomp)

A scalar, cell-centred field on the local block of `decomp`, stored with ghost
layers. `f.data` is the full local array (ghosts included); `interior(f)` is a view
of the owned cells.

Elementwise updates may run over the whole array (ghost values are always refilled
before a stencil reads them), but every *reduction* must go through the interior and
`global_sum`/`global_max`, otherwise it will double count or miss cells in parallel.
"""
struct Field{D,T,A<:AbstractArray{T,D},Dc<:AbstractDecomposition{D}}
    name::Symbol
    data::A
    decomp::Dc
end

function Field(name::Symbol, decomp::AbstractDecomposition{D}) where {D}
    T = eltype(decomp)
    return Field(name, zeros(T, array_size(decomp)), decomp)
end

Base.similar(f::Field, name::Symbol=f.name) = Field(name, zero(f.data), f.decomp)
Base.copy(f::Field) = Field(f.name, copy(f.data), f.decomp)
Base.copyto!(dst::Field, src::Field) = (copyto!(dst.data, src.data); dst)
Base.eltype(::Field{D,T}) where {D,T} = T

"View of the owned (non-ghost) cells."
interior(f::Field) = view(f.data, interior_indices(f.decomp))

"""
    set!(f, fun)   # fun(x::NTuple{D}) -> value
    set!(f, value)

Set the owned cells from a function of the cell-centre coordinates, or a constant.
"""
function set!(f::Field, fun::Function)
    for I in interior_indices(f.decomp)
        f.data[I] = fun(cell_center(f.decomp, I))
    end
    return f
end

function set!(f::Field, value::Number)
    interior(f) .= value
    return f
end

"Global dot product over owned cells."
function dot_interior(a::Field, b::Field)
    s = zero(eltype(a))
    @inbounds for I in interior_indices(a.decomp)
        s += a.data[I] * b.data[I]
    end
    return global_sum(a.decomp, s)
end

"Global Euclidean norm over owned cells (unscaled, used by the linear solver)."
norm_interior(a::Field) = sqrt(dot_interior(a, a))

"Integral of the field over the global domain (sum of cell values times cell volume)."
function integrate(f::Field)
    s = zero(eltype(f))
    @inbounds for I in interior_indices(f.decomp)
        s += f.data[I]
    end
    return global_sum(f.decomp, s) * cell_volume(global_grid(f.decomp))
end

"""
    error_norms(f, exact)   # exact(x::NTuple{D}) -> value

Discrete L2 norm (volume weighted, approximates the continuous L2 norm) and max norm
of `f - exact` at cell centres.
"""
function error_norms(f::Field, exact::Function)
    T = eltype(f)
    s2 = zero(T)
    smax = zero(T)
    for I in interior_indices(f.decomp)
        e = f.data[I] - exact(cell_center(f.decomp, I))
        s2 += e^2
        smax = max(smax, abs(e))
    end
    V = cell_volume(global_grid(f.decomp))
    return (L2=sqrt(global_sum(f.decomp, s2) * V), Linf=global_max(f.decomp, smax))
end

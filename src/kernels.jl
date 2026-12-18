#=
Kernel infrastructure shared by every layer.

Two launch patterns cover the whole solver:

1. Map over owned cells:   ndrange = local_size(d), and inside the kernel
       I = @index(Global, Cartesian) + offset      (offset = ghost width)
   One thread per owned cell. Used by stencils, sources, BC faces, vector updates.

2. Fused map + reduction:  `interior_reduce2(f, d, args...)`
   Each thread calls f(I, args...) -> (a, b) for its cells (f may also WRITE to the
   arrays, which is how CG updates are fused with their dot products). A fixed, small
   number of workgroups is launched and each work-item walks the grid with a stride
   (grid-stride loop), so it sums many cells in registers; only then does each
   workgroup reduce in shared memory and write one partial sum per group. The partials are summed on the device and two numbers come back.
   Two sums per pass because CG always needs two (r·r and r·z) after an update,
   and in MPI they then travel in one Allreduce.
=#

"Threads per workgroup for reduction kernels (power of two)."
const WORKGROUP = 256

"Offset that maps 1-based owned-cell indices to local array indices."
interior_offset(d::AbstractDecomposition{D}) where {D} = CartesianIndex(ntuple(_ -> ghost_width(d), Val(D)))

"""
    launch_interior!(kernel, d, args...)

Launch a KernelAbstractions kernel with one work-item per owned cell. The kernel
receives `args...` followed by the interior offset as its last argument.
"""
function launch_interior!(kernel, d::AbstractDecomposition, args...)
    kernel(compute_backend(d))(args..., interior_offset(d); ndrange=local_size(d))
    return nothing
end

@kernel function reduce2_kernel!(partials::AbstractArray{T}, f, args, cells, offset, n) where {T}
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    i = @index(Global, Linear)
    stride_grid = prod(@ndrange())
    s1 = @localmem T (WORKGROUP,)
    s2 = @localmem T (WORKGROUP,)
    # grid-stride loop: each work-item accumulates many cells before any barrier
    a = zero(T)
    b = zero(T)
    j = i
    while j <= n
        fa, fb = f(cells[j] + offset, args...)
        a += fa
        b += fb
        j += stride_grid
    end
    @inbounds s1[li] = a
    @inbounds s2[li] = b
    @synchronize
    stride = WORKGROUP ÷ 2
    while stride > 0
        if li <= stride
            @inbounds s1[li] += s1[li+stride]
            @inbounds s2[li] += s2[li+stride]
        end
        @synchronize
        stride ÷= 2
    end
    if li == 1
        @inbounds partials[1, gi] = s1[1]
        @inbounds partials[2, gi] = s2[1]
    end
end

"""
    reduction_groups(backend, n)

Number of workgroups for a reduction over `n` cells. Few groups means each work-item
sums many cells serially (cheap) and the costly barrier/tree phase runs rarely; enough
groups are kept to fill the device. Tunable per backend.
"""
reduction_groups(::KernelAbstractions.CPU, n) = min(cld(n, WORKGROUP), 4 * Sys.CPU_THREADS)
reduction_groups(::KernelAbstractions.Backend, n) = min(cld(n, WORKGROUP), 1024)

"""
    interior_reduce2(f, d, args...; T=eltype(d)) -> (a, b)

Global sums over owned cells of the pair `f(I, args...)`. `f` must be a function that
can run on the device (no captured non-isbits state); it may write to `args`.
"""
function interior_reduce2(f::F, d::AbstractDecomposition, args...; T::Type=eltype(d)) where {F}
    return global_sum(d, local_reduce2(compute_backend(d), f, d, T, args...))
end

# GPU (and any non-CPU backend): grid-stride kernel + shared-memory tree
function local_reduce2(backend::KernelAbstractions.Backend, f::F, d, ::Type{T}, args...) where {F,T}
    cells = CartesianIndices(local_size(d))
    n = length(cells)
    ngroups = reduction_groups(backend, n)
    partials = KernelAbstractions.allocate(backend, T, 2, ngroups)
    reduce2_kernel!(backend, WORKGROUP)(partials, f, args, cells, interior_offset(d), n;
                                        ndrange=ngroups * WORKGROUP)
    s = Array(sum(partials; dims=2))
    return (s[1], s[2])
end

"""
    slab_partition(rngs, ntask) -> generator of CartesianIndices

Split the box `CartesianIndices(rngs)` into at most `ntask` disjoint pieces along the last
(slowest) axis, one piece per thread. Pass the actual index ranges `rngs` (possibly offset,
e.g. `3:41`), never `axes(R)`: `axes` normalises every axis to a 1-based `OneTo`, which would
shift each piece off the real cells and silently drop the last ones in each direction (a bug
that only shows up once `ntask > 1`). The pieces together cover `rngs` exactly, without overlap.
"""
function slab_partition(rngs::NTuple{D,<:AbstractUnitRange}, ntask::Integer) where {D}
    last = rngs[D]
    width = cld(length(last), max(ntask, 1))
    return (CartesianIndices((Base.front(rngs)..., slab)) for slab in Iterators.partition(last, width))
end

# CPU: barriers are expensive when work-items are emulated, so use plain Julia loops,
# split across Julia threads by slabs of the slowest index (start julia with -t N).
function local_reduce2(::KernelAbstractions.CPU, f::F, d, ::Type{T}, args...) where {F,T}
    R = interior_indices(d)
    rngs = R.indices
    ntask = min(Threads.nthreads(), length(rngs[end]))
    ntask == 1 && return _reduce2_serial(f, R, T, args)
    tasks = map(slab_partition(rngs, ntask)) do Rs
        Threads.@spawn _reduce2_serial(f, Rs, T, args)
    end
    parts = fetch.(tasks)
    return (sum(first, parts), sum(last, parts))
end

function _reduce2_serial(f::F, R, ::Type{T}, args) where {F,T}
    a = zero(T)
    b = zero(T)
    @inbounds for I in R
        fa, fb = f(I, args...)
        a += fa
        b += fb
    end
    return (a, b)
end

# ----------------------------------------------------------------------------
# Reductions that stay on the device
# ----------------------------------------------------------------------------
#
# `reduce2_into!` writes the two sums into slots of a small device array `sc` and then
# runs `post(sc)` on the device (one thread), e.g. to form α = r·z / p·Ap. Nothing is
# copied to the host, so the CPU can keep queueing kernels and the GPU never idles
# waiting for a round-trip. Used by the CG solver; see linear_solvers.jl.

"No-op post-processing step for `reduce2_into!`."
struct NoPost end
@inline (::NoPost)(sc) = nothing

@kernel function finalize2_kernel!(sc::AbstractArray{T}, @Const(partials), ngroups, ia, ib, post) where {T}
    li = @index(Local, Linear)
    s1 = @localmem T (WORKGROUP,)
    s2 = @localmem T (WORKGROUP,)
    a = zero(T)
    b = zero(T)
    j = li
    while j <= ngroups
        @inbounds a += partials[1, j]
        @inbounds b += partials[2, j]
        j += WORKGROUP
    end
    @inbounds s1[li] = a
    @inbounds s2[li] = b
    @synchronize
    stride = WORKGROUP ÷ 2
    while stride > 0
        if li <= stride
            @inbounds s1[li] += s1[li+stride]
            @inbounds s2[li] += s2[li+stride]
        end
        @synchronize
        stride ÷= 2
    end
    if li == 1
        @inbounds sc[ia] = s1[1]
        @inbounds sc[ib] = s2[1]
        post(sc)
    end
end

"Preallocated partial-sum buffer for `reduce2_into!` on this decomposition."
reduction_buffer(d::AbstractDecomposition, ::Type{T}=eltype(d)) where {T} =
    KernelAbstractions.zeros(compute_backend(d), T, 2,
                             reduction_groups(compute_backend(d), prod(local_size(d))))

"""
    reduce2_into!(sc, ia, ib, post, f, d, partials, args...)

Global sums of `f(I, args...)` over owned cells, stored as `sc[ia]`, `sc[ib]`, followed by
`post(sc)`. On a single process everything stays on the device. With several processes
the local sums must be combined across ranks, which needs the host (or CUDA-aware MPI).
"""
function reduce2_into!(sc, ia, ib, post::P, f::F, d::AbstractDecomposition, partials, args...) where {P,F}
    if nranks(d) > 1
        a, b = interior_reduce2(f, d, args...)
        h = Array(sc)
        h[ia] = a
        h[ib] = b
        post(h)
        copyto!(sc, h)
        return sc
    end
    return _reduce2_into!(compute_backend(d), sc, ia, ib, post, f, d, partials, args...)
end

function _reduce2_into!(backend::KernelAbstractions.Backend, sc, ia, ib, post::P, f::F, d,
                        partials, args...) where {P,F}
    cells = CartesianIndices(local_size(d))
    n = length(cells)
    ngroups = size(partials, 2)
    reduce2_kernel!(backend, WORKGROUP)(partials, f, args, cells, interior_offset(d), n;
                                        ndrange=ngroups * WORKGROUP)
    finalize2_kernel!(backend, WORKGROUP)(sc, partials, ngroups, ia, ib, post; ndrange=WORKGROUP)
    return sc
end

# CPU: `sc` is an ordinary array, so the post step simply runs on the host
function _reduce2_into!(::KernelAbstractions.CPU, sc::AbstractArray{T}, ia, ib, post::P, f::F, d,
                        partials, args...) where {T,P,F}
    a, b = local_reduce2(KernelAbstractions.CPU(), f, d, T, args...)
    sc[ia] = a
    sc[ib] = b
    post(sc)
    return sc
end

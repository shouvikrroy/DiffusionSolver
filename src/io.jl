#=
Output. Serial legacy-VTK writer (opens in ParaView/VisIt).

Parallel note: with an MPI decomposition each rank writes its own piece
(`name_rankN.vti`) and the root writes a `.pvti` index that stitches them together,
using `global_offset` and `local_size` for the piece extents.
=#

"""
    write_vtk(filename, fields::Field...)

Write fields to a legacy ASCII `.vtk` file: cell data for finite-volume fields, point
(node) data for Q1 finite-element fields.
"""
function write_vtk(filename::AbstractString, fields::Field{D}...) where {D}
    isempty(fields) && throw(ArgumentError("no fields given"))
    decomp = fields[1].decomp
    nranks(decomp) == 1 || error("write_vtk is serial-only; parallel output needs .pvti pieces")
    g = global_grid(decomp)
    nodal = decomp isa Q1Space          # nodal unknowns -> POINT_DATA, cell unknowns -> CELL_DATA
    N3 = ntuple(k -> k <= D ? g.N[k] : 0, 3)
    lo3 = ntuple(k -> k <= D ? g.lo[k] : 0.0, 3)
    h3 = ntuple(k -> k <= D ? g.h[k] : 1.0, 3)
    open(filename, "w") do io
        println(io, "# vtk DataFile Version 3.0")
        println(io, "DiffusionSolver output")
        println(io, "ASCII")
        println(io, "DATASET STRUCTURED_POINTS")
        println(io, "DIMENSIONS ", N3[1] + 1, " ", N3[2] + 1, " ", N3[3] + 1)
        println(io, "ORIGIN ", join(lo3, " "))
        println(io, "SPACING ", join(h3, " "))
        println(io, nodal ? "POINT_DATA " : "CELL_DATA ", nodal ? prod(g.N .+ 1) : ncells(g))
        for f in fields
            println(io, "SCALARS ", f.name, " double 1")
            println(io, "LOOKUP_TABLE default")
            for v in host_interior(f)   # column-major = x fastest, as VTK expects
                @printf(io, "%.10e\n", v)
            end
        end
    end
    return filename
end

# Transient snapshots on a SINGLE fixed mesh: the field marched from u = 0 to steady state
# (Backward Euler), for the "single mesh evolving to steady" animations (tools/animate.py).
# Same physics as the Péclet sweep (2D boundary layer, a=(1,0.5), κ=0.05). Writes one CSV per
# dumped timestep plus a meta.csv (idx, t) under results/phase_c/anim/transient_*/.
#   julia --project=. tools/anim_transient.jl
using DiffusionSolver

const OUT = joinpath(@__DIR__, "..", "results", "phase_c", "anim")
const AVEL = (1.0, 0.5)
const KAPPA = 0.05

writecsv(path, header, cols) = open(path, "w") do io
    println(io, header)
    for r in 1:length(cols[1])
        println(io, join((string(c[r]) for c in cols), ","))
    end
end

"March (scheme, N) from u=0 to steady, dumping label_<idx>.csv every `every` steps; return times."
function march(scheme, N, dir, label; Δt=0.04, nsteps=60, every=2)
    sp = Q1Space(CartesianGrid((N, N), (0.0, 0.0), (1.0, 1.0))); u = Field(:u, sp)
    bcs = BoundaryConditions((Dirichlet(1.0), Dirichlet(0.0)), (Dirichlet(1.0), Dirichlet(0.0)))
    terms = (Diffusion(KAPPA), Advection(AVEL, scheme; implicit=true))
    mp = MultiPhysicsProblem(FieldProblem(u, bcs, terms;
             linsolver=GMRES(rtol=1e-9, restart=120, maxiter=200_000)); integrator=BackwardEuler())
    mkpath(dir)
    times = Float64[]
    function dump(i, t)
        g = host_interior(u); xs = Float64[]; ys = Float64[]; vs = Float64[]
        for j in 0:N, ii in 0:N
            push!(xs, ii / N); push!(ys, j / N); push!(vs, g[ii + 1, j + 1])
        end
        writecsv(joinpath(dir, "$(label)_$(lpad(i,2,'0')).csv"), "x,y,u", (xs, ys, vs))
        push!(times, t)
    end
    idx = 0; dump(idx, 0.0)
    for n in 1:nsteps
        step!(mp, Δt)
        if n % every == 0
            idx += 1; dump(idx, n * Δt)
        end
    end
    return times
end

# Comparison (both schemes, coarse mesh where Galerkin oscillates): N = 8, Pe_Δx ≈ 2.8.
cmp = joinpath(OUT, "transient_cmp")
march(Galerkin(), 8, cmp, "galerkin")
tc = march(SUPG(KAPPA), 8, cmp, "supg")
writecsv(joinpath(cmp, "meta.csv"), "idx,t", (collect(0:length(tc)-1), tc))
println("comparison (N=8): $(length(tc)) frames to t=$(round(tc[end],digits=2))")

# SUPG hero (single scheme, well-resolved mesh): N = 32, Pe_Δx ≈ 0.7.
hero = joinpath(OUT, "transient_supg")
th = march(SUPG(KAPPA), 32, hero, "supg")
writecsv(joinpath(hero, "meta.csv"), "idx,t", (collect(0:length(th)-1), th))
println("SUPG hero (N=32): $(length(th)) frames to t=$(round(th[end],digits=2))")
println("data -> ", OUT)

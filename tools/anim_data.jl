# Generates the data for the cell-Péclet animations (rendered by tools/animate.py).
# Both sweeps use the HW2 physics (κ = 0.05); refining the mesh lowers the cell Péclet
# Pe_Δx = |a|h/κ through the oscillation threshold Pe_Δx = 2. Galerkin oscillates above it,
# SUPG stays clean. Writes CSV frames + a meta.csv (idx, N, Pe_Δx) under results/phase_c/anim/.
#   julia --project=. tools/anim_data.jl
using DiffusionSolver

const OUT = joinpath(@__DIR__, "..", "results", "phase_c", "anim")

writecsv(path, header, cols) = open(path, "w") do io
    println(io, header)
    for r in 1:length(cols[1])
        println(io, join((string(c[r]) for c in cols), ","))
    end
end

# ---- 1D: HW2 boundary layer, a = 1, κ = 0.05, u(0)=0, u(1)=10 (global Pe = 20) -----------
function sweep_1d()
    dir = mkpath(joinpath(OUT, "peclet1d"))
    a = 1.0; κ = 0.05
    uex(x) = 10 * (exp(20x) - 1) / (exp(20) - 1)
    solve(N, scheme) = begin
        sp = Q1Space(CartesianGrid((N,), (0.0,), (1.0,))); u = Field(:u, sp)
        bcs = BoundaryConditions((Dirichlet(0.0), Dirichlet(10.0)))
        terms = (Diffusion(κ), Advection((a,), scheme; implicit=true))
        solve_steady!(MultiPhysicsProblem(FieldProblem(u, bcs, terms;
                          linsolver=GMRES(rtol=1e-12, restart=60, maxiter=100_000))))
        host_interior(u)
    end
    Ns = [4, 5, 6, 8, 10, 12, 16, 20, 26, 32, 40]
    idx = Int[]; Nc = Int[]; pe = Float64[]
    for (i, N) in enumerate(Ns)
        xs = collect(range(0, 1; length=N + 1))
        writecsv(joinpath(dir, "frame_$(lpad(i,2,'0')).csv"), "x,galerkin,supg,exact",
                 (xs, solve(N, Galerkin()), solve(N, SUPG(κ)), uex.(xs)))
        push!(idx, i); push!(Nc, N); push!(pe, a * (1 / N) / κ)
    end
    writecsv(joinpath(dir, "meta.csv"), "idx,N,pe_dx", (idx, Nc, pe))
    println("1D sweep: $(length(Ns)) frames  Pe_Δx = ", round.(pe; digits=2))
end

# ---- 2D: re-anchored boundary layer, a = (1, 0.5), κ = 0.05 -------------------------------
#   hot inflow (left+bottom = 1), cold Dirichlet outflow (right+top = 0).
function sweep_2d()
    dir = mkpath(joinpath(OUT, "layer2d"))
    a = (1.0, 0.5); κ = 0.05; amag = sqrt(a[1]^2 + a[2]^2)
    bcs = BoundaryConditions((Dirichlet(1.0), Dirichlet(0.0)), (Dirichlet(1.0), Dirichlet(0.0)))
    solve(N, scheme) = begin
        sp = Q1Space(CartesianGrid((N, N), (0.0, 0.0), (1.0, 1.0))); u = Field(:u, sp)
        terms = (Diffusion(κ), Advection(a, scheme; implicit=true))
        solve_steady!(MultiPhysicsProblem(FieldProblem(u, bcs, terms;
                          linsolver=GMRES(rtol=1e-9, restart=120, maxiter=200_000))))
        host_interior(u)
    end
    Ns = [8, 10, 12, 16, 24, 32, 48]
    idx = Int[]; Nc = Int[]; pe = Float64[]
    for (i, N) in enumerate(Ns)
        g = solve(N, Galerkin()); s = solve(N, SUPG(κ))
        xs = Float64[]; ys = Float64[]; gv = Float64[]; sv = Float64[]
        for j in 0:N, ii in 0:N
            push!(xs, ii / N); push!(ys, j / N); push!(gv, g[ii + 1, j + 1]); push!(sv, s[ii + 1, j + 1])
        end
        writecsv(joinpath(dir, "frame_$(lpad(i,2,'0')).csv"), "x,y,galerkin,supg", (xs, ys, gv, sv))
        push!(idx, i); push!(Nc, N); push!(pe, amag * (1 / N) / κ)
    end
    writecsv(joinpath(dir, "meta.csv"), "idx,N,pe_dx", (idx, Nc, pe))
    println("2D sweep: $(length(Ns)) frames  Pe_Δx = ", round.(pe; digits=2))
end

mkpath(OUT)
sweep_1d()
sweep_2d()
println("data -> ", OUT)

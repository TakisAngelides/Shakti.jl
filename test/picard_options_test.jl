    @testset "Picard options: blend_secant and first_melt_converged" begin
        @testset "secant factor" begin
            @test Shakti.secant_theta(2.0, 1.0, 0.0) ≈ (0.5 + 0.25) / 2  # shrinking towards the reference: (rho + rho^2)/2
            @test Shakti.secant_theta(1.0, 2.0, 0.0) == 1.0              # at or past the reference: rho = 1
            @test Shakti.secant_theta(1.0, -1.0, 0.0) == 0.0             # the reference flows the other way: the Picard slope
            @test Shakti.secant_theta(2.0, 1.0, 1.0) == 1.0              # latched (grown or reversed in this step): full Newton
            @test Shakti.secant_theta(0.0, 1.0, 0.0) == 1.0
            @test Shakti.secant_rev(-1.0, 1.0, 0.0, false) == 1.0        # a sign change latches
            @test Shakti.secant_rev(2.0, 1.0, 0.0, false) == 1.0         # a growing gradient latches
            @test Shakti.secant_rev(0.5, 1.0, 0.0, false) == 0.0
            @test Shakti.secant_rev(2.0, 1.0, 0.0, true) == 0.0          # the first scaling of a step has no iterate before
        end

        # Thin ice on a bumpy bed with uplift, unfilled cavities and ImplicitUpwind, as "thin ice with hollows" in
        # implicit_upwind_test.jl: both options change the iterations only, so every run lands on the same head and water.
        nx, ny = 40, 12
        grid = Grid(nx, ny, 3.9e3, 1.1e3)
        sl = RegularizedCoulombSlidingLaw(0.25)
        x, y = Array(grid.x), Array(grid.y)
        zb = [0.05 * xi + 15 * sin(2pi * xi / 800) * cos(pi * yj / 1100) for xi in x, yj in y]
        H  = [50 + 200 * sqrt(xi / x[end]) for xi in x, yj in y]
        mask = fill(GROUNDED, nx, ny); mask[1, :] .= LAND
        tol = 1e-9
        function run(; kw...)
            p = ModelParameters()
            state = State(grid)
            set_initial_conditions!(state, grid, p, sl, mask, fill(2.4e-24, nx, ny), zb, zb .+ H, fill(1e-3, nx, ny), fill(0.06, nx, ny),
                                    fill(30.0 / (365 * 86400), nx + 1, ny), zeros(nx, ny + 1), zeros(nx, ny), zeros(nx + 1, ny), zeros(nx, ny + 1))
            ps = PicardSolver(500, floattype(tol), LUDirectSolver(grid), grid; kw...)
            sim = Simulation(grid, state, 1, floattype(86400.0), p, ConstantMeltInput(), sl; ps, cavity_filling = UnfilledCavities(),
                             uplift = IceUplift(), k_face_choice = "implicit_upwind", gap_coupling = ConsistentGapCoupling())
            conv = true
            for _ in 1:10
                step!(sim)
                conv &= first(Shakti.picard_status(sim.hs))
            end
            return sim, conv
        end
        ref, cref = run(; blend_secant = false, first_melt_converged = false)
        @test ref.hs.ps.secant === nothing && ref.hs.ps.first_melt === nothing
        g = Array(ref.state.mask) .== GROUNDED
        hscale = maximum(abs, Array(ref.state.h))
        for kw in ((; blend_secant = true), (; first_melt_converged = true), (; blend_secant = true, first_melt_converged = true))
            sim, c = run(; kw...)
            @test cref && c
            haskey(kw, :blend_secant) && @test sim.hs.ps.secant isa Shakti.BlendSecantWork
            haskey(kw, :first_melt_converged) && @test sim.hs.ps.first_melt isa Shakti.ConvergedMelt && sim.hs.ps.first_melt.valid
            @test maximum(abs, Array(sim.state.h)[g] .- Array(ref.state.h)[g]) < 100 * tol * hscale
            @test maximum(abs, Array(sim.state.W)[g] .- Array(ref.state.W)[g]) < 100 * tol * hscale
        end
    end

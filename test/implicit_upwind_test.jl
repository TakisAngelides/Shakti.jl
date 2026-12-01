    @testset "ImplicitUpwind (water thickness at the end of the step, Newton in W)" begin

        sl = RegularizedCoulombSlidingLaw(0.25)
        ub = 30.0 / (365 * 86400)

        # 1-D bed ramp after Schoof, Hewitt & Werder (2012) Fig. 7, 40 x 3 cells of 100 m: sliding over the bumps opens the
        # gap faster than the melt fills it in the upper part (free surface, pw = 0), the lower part is filled; LAND margin
        # in the last column. Melt terms off, so the melt input m is the only source and mdot does not depend on the head.
        # The free-surface layer is off here unless a test passes fs_factor/fs_omega (it is on by default).
        ramp_params(; b_min = 1e-6, e_v = 0.0, omega = 1e-4, outflow = true, fs_factor = 1.0, fs_omega = 1.0, kw...) =
            ModelParameters(; br = 0.1, lr = 2.0, b_min = b_min, e_v = e_v, omega = omega, fs_factor = fs_factor, fs_omega = fs_omega,
                            mdot_includes_G = false, mdot_includes_frictional = false, mdot_includes_potential = false,
                            mdot_includes_sensible = false, mdot_includes_qT = false, limit_freeze_on = false,
                            outflow_only_land = outflow, outflow_only_ocean = outflow, kw...)
        function ramp(; kface = "implicit_upwind", solver = :auto, dt = 3600.0, m_mmd = 5.0, omega = 1e-4, e_v = 0.0,
                        cf = UnfilledCavities(), up = NoUplift(), hp = BedPotential(), gap = FullyImplicitGapScheme(), gc = ExplicitGapCoupling(), atol = 0, b_min = 1e-6, outflow = true, fs = (;))
            nx, ny = 40, 3
            grid = Grid(nx, ny, 3.9e3, 200.0)
            x = Array(grid.x)
            zb = repeat(80.0 .* (1 .- x ./ x[end]), 1, ny)
            H  = repeat([400.0 * sqrt(max(0.0, 1 - xi / x[end])) for xi in x], 1, ny)
            mask = fill(GROUNDED, nx, ny); mask[end, :] .= LAND
            p = ramp_params(; b_min, e_v, omega, outflow, fs...)
            state = State(grid)
            set_initial_conditions!(state, grid, p, sl, mask, fill(5e-25, nx, ny), zb, zb .+ H, fill(0.005, nx, ny), zeros(nx, ny),
                                    fill(ub, nx + 1, ny), zeros(nx, ny + 1), fill(m_mmd / 1000 / 86400, nx, ny), zeros(nx + 1, ny), zeros(nx, ny + 1))
            solver === :auto && (solver = kface == "implicit_upwind" ? :lu : :cholesky)
            ls = solver === :lu ? LUDirectSolver(grid) : CholeskyDirectSolver(grid)
            return Simulation(grid, state, 1, floattype(dt), p, ConstantMeltInput(), sl; gap_scheme = gap,
                              k_face_choice = kface, cavity_filling = cf, uplift = up, hydraulic_potential = hp, gap_coupling = gc,
                              ps = PicardSolver(200, floattype(1e-11), ls, grid; atol))
        end
        grounded(sim) = Array(sim.state.mask) .== GROUNDED
        unfilled(sim) = grounded(sim) .& (Array(sim.state.h) .< Array(sim.state.zb))
        water(s) = Array(s.W)
        function budget_residual(sim, W_old)
            s, p, g = sim.state, sim.p, sim.grid
            qx, qy = Array(s.q_x), Array(s.q_y)
            div = [(qx[i+1, j] - qx[i, j]) / g.dx + (qy[i, j+1] - qy[i, j]) / g.dy for i in 1:g.nx, j in 1:g.ny]
            return (water(s) .- W_old) ./ sim.dt[] .+ div .- (Array(s.mdot) ./ p.rho_w .+ Array(s.ieb))
        end

        @testset "no free water thickness: the heads of Upwind" begin
            a = ramp(kface = "upwind", cf = FilledCavities())
            b = ramp(kface = "implicit_upwind", cf = FilledCavities())
            for _ in 1:3
                step!(a); step!(b)
            end
            @test Array(b.state.h) ≈ Array(a.state.h) rtol = 1e-9
            @test all(iszero, Array(b.state.Jw_x)) && all(iszero, Array(b.state.Jw_y))
        end

        @testset "Newton coefficient is d|q|/dW of the donor (omega = $omega)" for omega in (0.0, 1e-4, 0.8)
            sim = ramp(omega = omega, m_mmd = omega > 0.1 ? 0.02 : 5.0) # rough flow (omega = 0.8) carries ~100 times less: less input for a free surface
            for _ in 1:3
                step!(sim)
            end
            s, p = sim.state, sim.p
            Shakti.prepare_head_solve!(sim)
            k = argmax(abs.(Array(s.Jw_x)))
            i, j = Tuple(k)
            J = Array(s.Jw_x)[i, j]
            @test abs(J) > 0
            d = J > 0 ? i : i - 1 # the donor cell
            q0 = abs(Array(s.q_x)[i, j])
            δ = 1e-7 * Array(s.b_w)[d, j]
            s.b[d, j] += δ # W = b + (h - zb) in the unfilled donor: moves W alone, the gradient stays
            Shakti.compute_face_flux!(s, p, sim.kfs)
            q1 = abs(Array(s.q_x)[i, j])
            s.b[d, j] -= δ
            @test abs(J) ≈ (q1 - q0) / δ rtol = 1e-4
        end

        @testset "blend Newton term is d|q|/dr dr/d|dphi| (omega = $omega)" for omega in (0.0, 0.01)
            # One face between two GROUNDED cells, the thicker one the donor: at fixed water thicknesses the flux moves with
            # |dphi| through K0 = K_thin + (K_up - K_thin) r(|dphi|) besides the K0 |dphi| the head rows hold already.
            kfs = ImplicitUpwind(grad_blend = 1e-2)
            c0, nu = 9.81 / (12 * 1.787e-6), 1.787e-6
            Wa, Wb = 0.02, 0.05 # b, the higher-potential cell, is the thicker one
            Ka, Kb = c0 * Wa^3, c0 * Wb^3
            q(r, g) = (K0 = Ka + (Kb - Ka) * r; x = K0 * g / nu; omega == 0 ? nu * x : nu * (sqrt(1 + 4 * omega * x) - 1) / (2 * omega))
            for g in (1e-3, 4e-3, 7e-3)
                r = Shakti.upwind_share(kfs, g)
                Re = q(r, g) / nu
                Jg = Shakti.blend_newton(kfs, g, Re, Wa, Wb, Shakti.GROUNDED, Shakti.GROUNDED, 0.0, 0.0, c0, omega, 0.0, 0.0, nu)
                δ = 1e-7 * g
                Jfd = (q(Shakti.upwind_share(kfs, g + δ), g) - q(Shakti.upwind_share(kfs, g - δ), g)) / (2δ)
                @test Jg > 0
                @test Jg ≈ Jfd rtol = 1e-5
                # the donor the thinner cell: K0 moves with the head gradient no more, and the term is 0
                @test Shakti.blend_newton(kfs, -g, Re, Wa, Wb, Shakti.GROUNDED, Shakti.GROUNDED, 0.0, 0.0, c0, omega, 0.0, 0.0, nu) == 0
            end
        end

        @testset "head matrix is the Jacobian of the row residual (laminar, $(nameof(typeof(gc)))$(isempty(fs) ? "" : ", free surface")$(kf isa String ? "" : ", inside the blend"))" for (gc, fs, kf) in
                ((ExplicitGapCoupling(), (;), "implicit_upwind"), (ConsistentGapCoupling(), (;), "implicit_upwind"), (ExplicitGapCoupling(), (fs_factor = 4.0, fs_blend = 2.0), "implicit_upwind"),
                 (ExplicitGapCoupling(), (;), ImplicitUpwind(grad_blend = 1.0)), (ExplicitGapCoupling(), (fs_factor = 4.0, fs_blend = 2.0), ImplicitUpwind(grad_blend = 1.0)))
            # laminar: the transmissivity depends on the head only through the water thickness (more input: laminar flow carries more,
            # and both regimes are wanted). Under ConsistentGapCoupling the filled cells' water thickness is the gap scheme's G(N(h)) too.
            # The free-surface ramp over twice the gap puts every unfilled cell inside it (e = zb - h < b), where the weight moves
            # with the head, and keeps d|q|/dh > 0 (no clamp). grad_blend = 1 puts every face of the ramp (head gradient about 0.02)
            # inside the blend, where the upwind share r moves with the head gradient too (blend_newton).
            sim = ramp(omega = 0.0, m_mmd = 50.0, gc = gc, fs = fs, kface = kf, solver = :lu)
            for _ in 1:3
                step!(sim)
            end
            s, g, p = sim.state, sim.grid, sim.p
            h0 = copy(Array(s.h)) # the converged head (the extrapolated guess may sit exactly on a regime boundary, a kink of the residual)
            Shakti.prepare_head_solve!(sim)
            sals = sim.hs.ps.ls.sals
            # The rows assembled at h hold the Newton terms J*(h - h^k) at h^k = h, which cancel: M(h)*h - rhs(h) is
            # the residual of the implicit (end-of-step water thickness) equations at h.
            gct = Shakti.gap_coupling_terms(sim)
            function residual(h)
                s.h .= h
                refresh_head_dependents!(s, g, p, sim.mt, sim.kfs, sim.sl; gc = gct)
                Shakti.update_SALS_elliptic!(sals, s, g, p, sim.kfs, NoDiffusion(), gct)
                return sals.M * vec(h) .- sals.rhs
            end
            residual(h0)
            M0 = Matrix(sals.M)
            gr = findall(vec(grounded(sim)))
            @test any(unfilled(sim)) && any(grounded(sim) .& .!unfilled(sim)) # both regimes present
            isempty(fs) || @test count(w -> 0 < w < 1, Array(s.fsw)) == count(unfilled(sim))
            Jfd = zeros(length(gr), length(gr))
            for (c, jj) in enumerate(gr)
                δ = 1e-6
                hp = copy(h0); hp[jj] += δ
                hm = copy(h0); hm[jj] -= δ
                Jfd[:, c] = ((residual(hp) .- residual(hm)) ./ (2δ))[gr]
            end
            residual(h0)
            @test maximum(abs, M0[gr, gr] .- Jfd) < 1e-5 * maximum(abs, M0[gr, gr]) # (the gap slopes are central differences)
            @test !issymmetric(M0[gr, gr]) # the Newton terms are in
        end

        @testset "free-surface layer (fs_factor, fs_omega, fs_blend)" begin
            # The weight: 0 in a filled cell, 1 below the ramp, a smoothstep in the empty depth e = zb - h inside it
            w(e; blend = 0.5, b = 0.01, stor = 1.0) = Shakti.free_surface_weight(stor, GROUNDED, -e, 0.0, b, blend)
            @test w(-1e-3) == (0.0, 0.0) && w(1e-3; stor = 0.0) == (0.0, 0.0) && w(1e-3; blend = 0.0) == (1.0, 0.0)
            @test Shakti.free_surface_weight(1.0, LAND, -1e-3, 0.0, 0.01, 0.5) == (0.0, 0.0)
            @test w(0.005) == (1.0, 0.0) && first(w(0.0025)) ≈ 0.5
            @test last(w(0.001)) ≈ (first(w(0.001 - 1e-9)) - first(w(0.001))) / 1e-9 rtol = 1e-5 # slope in h = -slope in e
            @test_throws ArgumentError ModelParameters(fs_factor = 0.0)
            @test_throws ArgumentError ModelParameters(fs_blend = -0.1)
            # The narrowest ramp that keeps the transmissivity monotone in the head (laminar binds for fs_omega >= 1)
            @test Shakti.fs_blend_monotone(4.0, 2.0) ≈ 0.645 atol = 1e-3
            @test Shakti.fs_blend_monotone(4.0, 2.0) <= ModelParameters().fs_blend
            @test Shakti.fs_blend_monotone(1.0, 2.0) == 0.0

            # Laminar, a free-surface donor carries fs_factor = 4 times the duct (g W^3/(3 nu)); fully turbulent, with omega
            # doubled (the mirrored duct's Re = 2|q|/nu), sqrt(2) times
            sim = ramp(m_mmd = 5.0)
            for _ in 1:3
                step!(sim)
            end
            s = sim.state
            Shakti.prepare_head_solve!(sim)
            for (omega, ratio, rtol) in ((0.0, 4.0, 1e-12), (1e4, sqrt(2), 1e-2))
                Shakti.compute_face_flux!(s, ramp_params(; omega), sim.kfs, sim.gcp)
                q0 = abs.(Array(s.q_x))
                Shakti.compute_face_flux!(s, ramp_params(; omega, fs_factor = 4.0, fs_omega = 2.0), sim.kfs, sim.gcp)
                q1, fsw, gx = abs.(Array(s.q_x)), Array(s.fsw), Array(s.dhdx)
                faces = [(i, j) for i in 2:sim.grid.nx-1, j in 1:sim.grid.ny if q0[i, j] > 0 && abs(gx[i, j]) >= sim.kfs.grad_blend && fsw[gx[i, j] > 0 ? i : i - 1, j] == 1]
                @test !isempty(faces)
                i, j = argmax(f -> q0[f...], faces)
                @test q1[i, j] / q0[i, j] ≈ ratio rtol = rtol
            end

            # Off (fs_factor = fs_omega = 1) against on; with the default ramp (fs_blend = 0.65) the step converges at dt = 1 day, the budget closes,
            # and the unfilled water is shallower than in the duct
            a = ramp(dt = 86400.0, m_mmd = 50.0)
            b = ramp(dt = 86400.0, m_mmd = 50.0, fs = (fs_factor = 4.0, fs_omega = 2.0))
            for k in 1:100
                W_old = water(b.state)
                step!(a); step!(b)
                @test first(Shakti.picard_status(b.hs))
                k == 100 || continue
                g = grounded(b)
                res = budget_residual(b, W_old)
                @test maximum(abs, res[g]) < 1e-6 * maximum(abs, Array(b.state.ieb)[g])
            end
            @test all(iszero, Array(a.state.fsw))
            u = unfilled(a) .& unfilled(b)
            @test any(u) && sum(Array(b.state.W)[u]) < 0.9 * sum(Array(a.state.W)[u])

            # On by default; no unfilled cavities, no free surface and no warning; a ramp too narrow to keep the transmissivity
            # monotone warns, the default not
            @test ModelParameters().fs_factor == 4 && ModelParameters().fs_omega == 2 && Shakti.free_surface_on(ModelParameters())
            @test_logs min_level = Base.CoreLogging.Warn ramp(kface = "arithmetic", cf = FilledCavities(), fs = (fs_factor = 4.0, fs_omega = 2.0))
            @test_logs (:warn, r"fs_blend = 0.0 < 0.645") match_mode = :any ramp(fs = (fs_factor = 4.0, fs_blend = 0.0))
            @test_logs (:warn, r"fs_blend = 0.5 < 0.645") match_mode = :any ramp(fs = (fs_factor = 4.0, fs_blend = 0.5))
            @test_logs min_level = Base.CoreLogging.Warn ramp(fs = (fs_factor = 4.0, fs_omega = 2.0))
        end

        @testset "free surface: a loose head tolerance does not loosen the water (water test on the cell's own terms)" begin
            # At tol = 1e-4 the relative head test passes with the head of a thin free-surface layer ~1e-5 m off, which moves
            # a face flux by ~1 % and a cell's water by up to a tenth of its input, a small part of its throughflow. Every step is
            # compared with the same run solved to 1e-12 (the earlier test, against all the cell's terms, left 9e-2 of the input).
            # Two runs, not a deepcopy: a copied Simulation shares its solver's UMFPACK factorization (a segfault).
            # The bound is twice the water test's WATER_TOL = 1e-3 of the cell's own terms: the first step leaves 1.2e-3 of the input
            # (it left 6e-10 while a donor-polishing round, removed with the blended faces, iterated past the head test).
            mk(tol) = (sim = ramp(dt = 86400.0, m_mmd = 50.0, gc = ConsistentGapCoupling(), fs = (fs_factor = 4.0, fs_omega = 2.0)); sim.hs.ps.tol = tol; sim)
            a, ref = mk(1e-4), mk(1e-12)
            input = 50e-3 # m per step
            for k in 1:6
                step!(a); step!(ref)
                @test first(Shakti.picard_status(a.hs))
                g = grounded(a)
                @test maximum(abs, (Array(a.state.W) .- Array(ref.state.W))[g]) < 2e-3 * input
            end
        end

        @testset "dt = 1 day: converges every step, pw >= 0, budget closes, steady state of dt = 2 h" begin
            a = ramp(dt = 86400.0)
            b = ramp(dt = 7200.0)
            for k in 1:300
                W_old = water(a.state)
                step!(a)
                @test first(Shakti.picard_status(a.hs))
                k == 300 || continue
                g = grounded(a)
                @test minimum(Array(a.state.pw)[g]) >= 0
                res = budget_residual(a, W_old)
                @test maximum(abs, res[g]) < 1e-6 * maximum(abs, Array(a.state.ieb)[g])
            end
            for _ in 1:3600
                step!(b)
            end
            g = grounded(a)
            @test any(unfilled(a))
            @test Array(a.state.h)[g] ≈ Array(b.state.h)[g] rtol = 1e-6
            @test Array(a.state.b_w)[g] ≈ Array(b.state.b_w)[g] rtol = 1e-3
        end

        @testset "dry cells next to the LAND margin drain no water they do not have ($kface)" for kface in ("upwind", "implicit_upwind")
            # Cells with no water (W = 0) whose head stays above the LAND neighbour's: with a transmissivity floor at
            # min(b, b_min) they kept draining, and update_water_budget!'s W >= 0 floor created that water (Drang Drung at 25 m:
            # 1.4 m^3/s, 21 times the melt input; here ~6 % of the input under Upwind). The water thickness now has no floor.
            sim = ramp(kface = kface, b_min = 1e-3)
            s, nx = sim.state, sim.grid.nx
            s.W[nx-4:nx-1, :] .= 0 # the water the rows and transmissivities read
            W_old = water(s)
            step!(sim)
            @test first(Shakti.picard_status(sim.hs))
            g = grounded(sim)
            res = budget_residual(sim, W_old)
            @test maximum(abs, res[g]) < 1e-9 * maximum(abs, Array(s.ieb)[g])
            @test abs(sum(res[g])) < 1e-9 * sum(Array(s.ieb)[g])
            if kface == "upwind" # start-of-step water thickness: the dry cells stay dry and discharge nothing into LAND
                @test all(iszero, Array(s.b_w)[nx-4:nx-1, :])
                @test all(iszero, Array(s.q_x)[nx, :])
            end
        end

        @testset "gap scheme $gap at dt = 1 day" for gap in (ExplicitGapScheme(), FullyImplicitGapScheme())
            sim = ramp(dt = 86400.0, gap = gap)
            for _ in 1:20
                step!(sim)
                @test first(Shakti.picard_status(sim.hs))
            end
            @test all(isfinite, Array(sim.state.h))
        end

        @testset "water-surface potential and parabolic scheme at dt = 1 day" begin
            for kw in ((; hp = SheetTopPotential()), (; e_v = 1e-4))
                sim = ramp(; dt = 86400.0, kw...)
                for _ in 1:20
                    step!(sim)
                    @test first(Shakti.picard_status(sim.hs))
                end
                g = grounded(sim)
                @test minimum(Array(sim.state.pw)[g]) >= 0
            end
        end

        @testset "uplift: a 3 m^3/s moulin at dt = 3 h and 1 day" begin
            # The moulin fixture of ice_uplift_test.jl, where the start-of-step water thickness needs dt <= 30 min (and even there the
            # moulin cell lifts and drops on alternate steps). The uplift decays as sliding and melt open the gap at N = 0. At dt = 1 day
            # the explicit gap scheme itself fails (creep*dt ~ 4 collapses the gap to b_min), so that step uses the fully implicit one.
            # The default gap coupling of implicit_upwind (ConsistentGapCoupling) is used: end-of-step gap in the transmissivity too.
            nx, ny = 6, 6
            grid = Grid(nx, ny, 1e3, 1e3)
            mask = fill(GROUNDED, nx, ny); mask[end, :] .= OCEAN; mask[1, :] .= LAND; mask[:, 1] .= OTHER_BASIN
            zb = repeat(reshape(-0.02 .* grid.x, nx, 1), 1, ny)
            for (dt, gap) in ((3 * 3600.0, ExplicitGapScheme()), (86400.0, FullyImplicitGapScheme()))
                p = ModelParameters(b_min = 1e-6)
                state = State(grid)
                ieb = zeros(nx, ny); ieb[3, 3] = 3.0 / (grid.dx * grid.dy)
                set_initial_conditions!(state, grid, p, sl, mask, fill(5e-25, nx, ny), zb, zb .+ 500.0, fill(1e-3, nx, ny), fill(0.06, nx, ny),
                                        fill(1e-6, nx + 1, ny), zeros(nx, ny + 1), ieb, zeros(nx + 1, ny), zeros(nx, ny + 1))
                sim = Simulation(grid, state, 1, floattype(dt), p, ConstantMeltInput(), sl; gap_scheme = gap,
                                 ps = PicardSolver(500, floattype(1e-10), LUDirectSolver(grid), grid), k_face_choice = "implicit_upwind",
                                 cavity_filling = UnfilledCavities(), uplift = IceUplift())
                s = sim.state
                for k in 1:4
                    W_old = water(s)
                    step!(sim)
                    g = Array(s.mask) .== GROUNDED
                    @test first(Shakti.picard_status(sim.hs))
                    @test maximum((Array(s.pw) .- Array(s.po))[g]) <= 1e-9 * maximum(Array(s.po))
                    k == 1 && dt < 86400 && @test Array(water_above_gap(s))[3, 3] > 0 # the moulin cell lifts the ice (at dt = 1 day the gap has opened enough within the step)
                    res = budget_residual(sim, W_old)
                    @test maximum(abs, res[g]) < 1e-9 * maximum(abs, Array(s.mdot) ./ p.rho_w .+ Array(s.ieb))
                end
            end
        end

        @testset "ConsistentGapCoupling: the head rows store what the gap scheme opens" begin
            # Filled cavities (the original equations), implicit gap scheme, dt = 1 day: creep*dt ~ 2 on the ramp. The head rows
            # of ExplicitGapCoupling assume the explicit gap change, so water is created or lost; with ConsistentGapCoupling the
            # water balance of every cell closes.
            gap_balance(sim, b_old) = begin
                s, g, p = sim.state, sim.grid, sim.p
                qx, qy = Array(s.q_x), Array(s.q_y)
                div = [(qx[i+1, j] - qx[i, j]) / g.dx + (qy[i, j+1] - qy[i, j]) / g.dy for i in 1:g.nx, j in 1:g.ny]
                res = (Array(s.b) .- b_old) ./ sim.dt[] .+ div .- (Array(s.mdot) ./ p.rho_w .+ Array(s.ieb))
                maximum(abs, res[grounded(sim)]) / maximum(abs, Array(s.ieb)[grounded(sim)])
            end
            for (gc, expect_closed) in ((ExplicitGapCoupling(), false), (ConsistentGapCoupling(), true))
                sim = ramp(kface = "upwind", cf = FilledCavities(), dt = 86400.0, gc = gc)
                worst = 0.0
                for _ in 1:10
                    b_old = copy(Array(sim.state.b))
                    step!(sim)
                    @test first(Shakti.picard_status(sim.hs))
                    worst = max(worst, gap_balance(sim, b_old))
                end
                expect_closed ? (@test worst < 1e-6) : (@test worst > 1e-2)
            end
            # with the explicit gap scheme the two couplings differ only by the b_min/b_max clamp (inactive here)
            a = ramp(kface = "upwind", cf = FilledCavities(), gap = ExplicitGapScheme(), gc = ExplicitGapCoupling())
            c = ramp(kface = "upwind", cf = FilledCavities(), gap = ExplicitGapScheme(), gc = ConsistentGapCoupling())
            for _ in 1:3
                step!(a); step!(c)
            end
            @test Array(c.state.h) ≈ Array(a.state.h) rtol = 1e-6
            # unfilled cavities, implicit water thickness, every gap scheme (the explicit one at dt = 3 h: at 1 day creep*dt ~ 2 makes
            # the explicit gap update itself collapse to b_min): the empty volume stays within its limits (no water created or
            # lost by the bookkeeping) and the water budget closes
            for (gap, dt) in ((ExplicitGapScheme(), 3 * 3600.0), (FullyImplicitGapScheme(), 86400.0))
                sim = ramp(dt = dt, gap = gap, gc = ConsistentGapCoupling())
                for _ in 1:30
                    W_old = water(sim.state)
                    step!(sim)
                    @test first(Shakti.picard_status(sim.hs))
                    g = grounded(sim)
                    res = budget_residual(sim, W_old)
                    @test maximum(abs, res[g]) < 1e-6 * maximum(abs, Array(sim.state.ieb)[g])
                end
            end
        end

        @testset "regime-crossing and within-regime step limit" begin
            # One cell of the ramp (unfilled cavities + uplift, so both limits are active), iterate h_prev -> h_new, after the limit:
            sim = ramp(up = IceUplift())
            step!(sim)
            s = sim.state
            i, j = 10, 2
            z, bc = Array(s.zb)[i, j], Array(s.b)[i, j]
            ho = z + Array(s.po)[i, j] / (sim.p.rho_w * sim.p.g)
            ins = max(1e-6 * bc, 64 * eps(abs(z) + one(z)))
            function limited(hp, hn; dl = 0.0, filled_cap = false)
                dli = zeros(size(s.dh_it)); dli[i, j] = dl; copyto!(s.dh_it, dli) # the previous step of the cell (oscillation damping)
                h_prev = copy(Array(s.h)); h_prev[i, j] = hp
                h = copy(h_prev); h[i, j] = hn
                copyto!(s.h, h)
                Shakti.limit_head_step!(Shakti.picard_guard(sim), s, typeof(s.h)(h_prev), sim.p; filled_cap)
                return Array(s.h)[i, j]
            end
            @test ho > z + 10 && bc > 4e-3
            @test limited(z + 1, z - 5) ≈ z - ins                   # filled -> unfilled: just below the bed
            @test limited(z - 1e-3, z + 5) == z                      # unfilled -> filled: at the bed
            @test limited(z + 1, ho + 5) ≈ ho + ins                  # filled -> uplifted: just above the overburden head
            @test limited(ho + 1e-3, z + 1) == ho                    # uplifted -> filled: at the overburden head
            @test limited(z - ins, z - 1000) ≈ z - ins - 0.75 * bc  # unfilled: from the bed, 3/4 of the gap
            @test limited(z - 2e-3, z - 1000) ≈ z - 2e-3 - max(0.75 * bc, 2e-3)
            @test limited(z - 50, z - 1000) ≈ z - 100               # below the bed: the depth at most doubles
            @test limited(ho + 1e-2, ho + 1e4) ≈ ho + 1e-2 + (bc + 1e-2) # the uplift layer at most doubles
            @test limited(z - 2e-3, z - 2.1e-3) == z - 2.1e-3        # small steps are untouched
            @test limited(ho + 1e-2, ho + 2e-2) == ho + 2e-2
            @test limited(z - 2e-3, z - 2e-3) == z - 2e-3            # a fixed point stays one
            hm, δ = (z + ho) / 2, (ho - z) / 10                     # filled, steps that stay filled
            @test limited(hm, hm + δ; dl = -0.4δ) ≈ hm + 0.2δ         # a reversal without contraction: half the previous step
            @test limited(hm, hm + 0.1δ; dl = -0.4δ) ≈ hm + 0.1δ      # a contracting reversal is untouched
            @test limited(hm, hm + δ; dl = 0.4δ) ≈ hm + δ             # no reversal: untouched
            @test Array(s.dh_it)[i, j] ≈ δ                              # the limited step is kept for the next iteration
            # the filled cap of ConsistentGapCoupling: |dN| <= max(|N|/2, po/4) from a filled cell, none from an unfilled one
            rg = sim.p.rho_w * sim.p.g
            Nm = Array(s.po)[i, j] - rg * (hm - z)
            capm = max(abs(Nm) / 2, Array(s.po)[i, j] / 4) / rg
            @test limited(hm, hm - 1e4; filled_cap = true) ≈ hm - capm
            @test limited(hm, hm + 0.1δ; filled_cap = true) ≈ hm + 0.1δ   # a step within the cap is untouched
            @test limited(z - 50, z - 1000; filled_cap = true) ≈ z - 100  # unfilled: only the regime limits
            @test !Shakti.PicardGuard().active
            s0 = copy(Array(s.h)); Shakti.limit_head_step!(Shakti.PicardGuard(), s, typeof(s.h)(s0 .+ 1e4), sim.p)
            @test Array(s.h) == s0                                     # an inactive guard limits nothing
        end

        @testset "uplift blisters: found, and damped as a whole" begin
            sim = ramp(up = IceUplift())
            step!(sim)
            s, g, p, dt = sim.state, sim.grid, sim.p, sim.dt[]
            guard = Shakti.picard_guard(sim)
            @test guard.blisters && !Shakti.picard_guard(ramp()).blisters
            zb = Array(s.zb)
            ho = zb .+ Array(s.po) ./ (p.rho_w * p.g)
            hp = min.(Array(s.h), ho .- 1)                                   # nothing uplifted
            for i in (10, 11, 12, 20); hp[i, 2] = ho[i, 2] + 1e-2; end       # but three neighbours and a lone cell
            hp[13, 2] = (zb[13, 2] + ho[13, 2]) / 2                           # filled
            Kx, Ky = fill(1e-3, size(s.K_x)), fill(1e-3, size(s.K_y))       # K dt/dx^2 = 3.6e-4
            Kx[13, 2] = Kx[31, 2] = 10.0                                      # K dt/dx^2 = 3.6: cell 13 joins 12, and 30 joins 31
            copyto!(s.K_x, Kx); copyto!(s.K_y, Ky)
            bw = Shakti.BlisterWork(s.h)
            ng = Shakti.label_blisters!(bw, hp, zb, Array(s.po), Array(s.stor_up), Array(s.mask), Kx, Ky, p.rho_w * p.g, dt / g.dx^2, dt / g.dy^2)
            blister = [CartesianIndex(i, 2) for i in 10:13]
            @test ng == 1 && sort(bw.cells) == LinearIndices(hp)[blister]
            @test bw.lab[20, 2] == 0 && bw.lab[30, 2] == 0 && bw.lab[31, 2] == 0 # a lone uplifted cell, and cells with none uplifted, are no blister
            function limited(step, last) # the blister's and the lone cell's steps after the limit, and the steps kept for the next iteration
                h, dl = copy(hp), zeros(size(hp))
                for (c, sc, lc) in zip(blister, step, last); h[c] += sc; dl[c] = lc; end
                h[20, 2] += step[1]; dl[20, 2] = last[1]
                copyto!(s.h, h); copyto!(s.dh_it, dl)
                Shakti.limit_blister_steps!(bw, guard, s, g, typeof(s.h)(hp), p, dt)
                hn, dn = Array(s.h), Array(s.dh_it)
                return [hn[c] - hp[c] for c in blister], hn[20, 2] - hp[20, 2], [dn[c] for c in blister]
            end
            δ = 1e-3
            step, last = [-δ, -δ, -δ, 0.1δ], fill(δ, 4)
            d, dlone, dl = limited(step, last)     # a reversal longer than half the last step: cut to half its length, as one vector
            @test d ≈ sqrt(sum(abs2, last) / (4 * sum(abs2, step))) .* step && dl ≈ d # (cell by cell the first three would be halved)
            @test dlone ≈ -δ / 2                   # the lone cell on its own
            d, dlone, _ = limited(step, -last)     # no reversal: untouched
            @test d ≈ step && dlone ≈ -δ
            d, _, _ = limited(0.4 .* step, last)   # a reversal shorter than half the last step: untouched
            @test d ≈ 0.4 .* step
        end

        @testset "stall damping: a creeping cycle stalls, a converging iteration does not" begin
            function factor(updates)
                ω, best, since = 1.0, Inf, 0
                for dh in updates; ω, best, since = Shakti.stall_damping(ω, best, since, dh); end
                return ω
            end
            creeping = [0.999^(k ÷ 10) * (0.2 + mod(k, 10) / 10) for k in 0:Shakti.STALL_ITERS] # a cycle of ten, its smallest update 0.1 % lower each time round
            @test factor(creeping) == 1 / 2
            @test factor([0.98^k for k in 0:200]) == 1                                         # 2 % less every check
        end

        @testset "Picard guard: resolved from the kinks it protects, not the K-face scheme" begin
            guard(; kw...) = Shakti.picard_guard(ramp(; kw...))
            gd = guard() # unfilled cavities, implicit upwind
            @test gd.active && !gd.filled_cap && gd.outflow_land && gd.outflow_ocean # outflow-only faces by default
            @test !guard(kface = "arithmetic", cf = FilledCavities(), outflow = false).active # SHAKTI's original sheet: no limits
            @test guard(kface = "arithmetic", cf = FilledCavities()).active          # but its outflow-only faces get their stops
            @test guard(kface = "implicit_upwind", cf = FilledCavities()).active   # the flow reversals of implicit upwind
            @test guard(kface = "arithmetic", cf = FilledCavities(), gc = ConsistentGapCoupling()).filled_cap
            @test guard(kface = "implicit_upwind", cf = FilledCavities(), gc = ConsistentGapCoupling()).filled_cap # the dry floor had no cap here
            @test guard(gc = ConsistentGapCoupling()).filled_cap
            @test guard(kface = "upwind", gc = ConsistentGapCoupling()).filled_cap # upwind gets the cap too
            @test guard(kface = "upwind").active                                    # and the regime stops of a free surface
        end

        @testset "face transmissivity: blend from the thinner cell to the upstream one" begin
            @test ImplicitUpwind().grad_blend ≈ 1e-4
            iu = ImplicitUpwind(grad_blend = 1e-3)
            fm(a, b, g; kfs = iu) = Shakti.face_mean(kfs, a, b, g)
            @test iu.grad_blend ≈ 1e-3
            @test fm(3.0, 2.0, 0.0) == 2.0 && fm(2.0, 3.0, 0.0) == 2.0                # no flow: the thinner cell
            @test fm(3.0, 2.0, -1e-3) == 3.0 && fm(3.0, 2.0, 1e-3) == 2.0              # from grad_blend on: upstream (low index for g < 0)
            @test fm(3.0, 2.0, -0.5e-3) ≈ 2.5 && fm(2.0, 3.0, 0.5e-3) ≈ 2.5           # halfway: smoothstep(1/2) = 1/2
            @test fm(3.0, 2.0, 0.5e-3) == 2.0                                          # the thinner cell upstream: its own, throughout
            @test fm(3.0, 2.0, -1e-12) - 2.0 < 1e-15 && fm(3.0, 2.0, 1e-12) == 2.0    # continuous across a reversal
            @test all(g -> 2.0 <= fm(3.0, 2.0, g) <= 3.0, range(-2e-3, 2e-3; length = 101))
            iu0 = ImplicitUpwind(grad_blend = 0)
            @test fm(3.0, 2.0, -1e-12; kfs = iu0) == 3.0 && fm(3.0, 2.0, 1e-12; kfs = iu0) == 2.0 && fm(3.0, 2.0, 0.0; kfs = iu0) == 2.0
            @test_throws ArgumentError ImplicitUpwind(grad_blend = -1.0)
            # the face's free-surface weight blends as its transmissivity: thinner cell's at no flow, upstream cell's from grad_blend on
            fw(Ka, Kb, wa, wb, g; ma = GROUNDED, mb = GROUNDED) = Shakti.face_weight(iu, Shakti.face_conductance(iu, Ka, ma, Kb, mb, g), Ka, ma, Kb, mb, wa, wb, g)
            @test fw(3.0, 2.0, 0.8, 0.2, 0.0) == 0.2 && fw(3.0, 2.0, 0.8, 0.2, -1e-3) == 0.8 && fw(3.0, 2.0, 0.8, 0.2, -0.5e-3) ≈ 0.5
            @test fw(3.0, 2.0, 0.8, 0.2, 0.5e-3) == 0.2                                # the thinner cell upstream: its own
            @test fw(3.0, 0.0, 0.8, 0.0, 1e-5; mb = OCEAN) == 0.8                       # an outlet face: the grounded cell's
            # the donor's Newton share: r where it is the thicker cell, whole where it is the thinner one
            @test Shakti.donor_share(iu, 0.5e-3, 3.0, 2.0) ≈ 0.5 && Shakti.donor_share(iu, 0.5e-3, 2.0, 3.0) == 1.0
            @test Shakti.donor_share(iu, 2e-3, 3.0, 2.0) == 1.0
            # The Newton coefficient of a face is the derivative of its flux in the donor's head at a fixed gradient (the donor's water
            # thickness W and free-surface weight w move with it), inside the blend and out, for either donor side, thick or thin,
            # laminar and turbulent: the blend of K0 and of omega's weight is linearized in full in the donor.
            c0, nu, a, o = 9.81 / (12 * 1.787e-6), 1.787e-6, 3.0, 1.0
            function qface(g, Wa, Wb, wa, wb, omega)
                Ka, Kb = c0 * (1 + a * wa) * Wa^3, c0 * (1 + a * wb) * Wb^3
                K0 = Shakti.face_mean(iu, Ka, Kb, g)
                om = omega * (1 + o * Shakti.face_weight(iu, K0, Ka, GROUNDED, Kb, GROUNDED, wa, wb, g))
                D = K0 * abs(g) / nu
                Re = 2 * D / (1 + sqrt(1 + 4 * om * D))
                return nu * Re, Re, K0 / (1 + om * Re)
            end
            dW, dw = 1.0, -4.0
            for omega in (0.0, 1e-3, 0.5), g in (0.3e-3, -0.3e-3, 0.8e-3, -2e-3), (Wa, Wb, wa, wb) in ((0.012, 0.004, 0.6, 0.3), (0.004, 0.012, 0.2, 0.7))
                _, Re, Kf = qface(g, Wa, Wb, wa, wb, omega)
                J = Shakti.face_newton(iu, g, Kf, Re, Wa, Wb, dW, dW, GROUNDED, GROUNDED, wa, wb, dw, dw, c0, omega, a, o, nu)
                δ = 1e-9
                db = g > 0 # the donor: b at the high index
                qp = first(db ? qface(g, Wa, Wb + dW * δ, wa, wb + dw * δ, omega) : qface(g, Wa + dW * δ, Wb, wa + dw * δ, wb, omega))
                qm = first(db ? qface(g, Wa, Wb - dW * δ, wa, wb - dw * δ, omega) : qface(g, Wa - dW * δ, Wb, wa - dw * δ, wb, omega))
                @test sign(J) == (db ? 1 : -1)
                @test abs(J) ≈ (qp - qm) / (2δ) rtol = 1e-5
            end
            # on the ramp the steady faces are Upwind's wherever the gradient exceeds grad_blend
            sim = ramp(up = IceUplift())
            step!(sim)
            s = sim.state
            @test sim.hs.ps.converged
            @test maximum(abs, Array(s.dhdx)[Array(s.K_x) .> 0]) > 1e-3
        end

        @testset "absolute Picard tolerance (atol, metres of head)" begin
            @test Shakti.head_converged(1e-3, 4500.0, 1e-6, 0.0) && !Shakti.head_converged(1e-2, 4500.0, 1e-6, 0.0) # relative: 1e-6 of 4.5 km
            @test Shakti.head_converged(1e-4, 4500.0, 1e-12, 1e-3) && !Shakti.head_converged(2e-3, 4500.0, 1.0, 1e-3) # atol > 0 replaces it
            for e_v in (0.0, 1e-4)
                a, b = ramp(dt = 86400.0, e_v = e_v), ramp(dt = 86400.0, e_v = e_v, atol = 1e-4)
                sa, sb = a.hs.ps, b.hs.ps
                @test sa.atol == 0 && sb.atol == 1e-4
                step!(a); step!(b)
                @test sb.converged && sb.last_iter < sa.last_iter                  # 1e-4 m is looser than 1e-11 of the head
                @test maximum(abs, Array(a.state.h) .- Array(b.state.h)) < 1e-3
            end
        end

        @testset "needs a solver for non-symmetric matrices" begin
            @test_throws ErrorException ramp(kface = "implicit_upwind", solver = :cholesky)
        end

        @testset "ConsistentGapCoupling on thick ice (dt = $dt)" for dt in (3600.0, 86400.0)
            # 1.5 to 3 km of ice: a 1 mm gap closes within a step at N = po, where the gap update is nearly flat in N and an
            # unlimited Newton step from a filled cell jumps between the bed and the overburden head every iteration
            nx, ny = 20, 3
            grid = Grid(nx, ny, 19e3, 2e3)
            x = Array(grid.x)
            zb = repeat(-50.0 .* x ./ x[end], 1, ny)
            H  = repeat(1500.0 .+ 1500.0 .* sqrt.(x ./ x[end]), 1, ny)
            mask = fill(GROUNDED, nx, ny); mask[1, :] .= LAND
            p = ModelParameters()
            state = State(grid)
            set_initial_conditions!(state, grid, p, sl, mask, fill(2.4e-24, nx, ny), zb, zb .+ H, fill(1e-3, nx, ny), fill(0.06, nx, ny),
                                    fill(100.0 / (365 * 86400), nx + 1, ny), zeros(nx, ny + 1), zeros(nx, ny), zeros(nx + 1, ny), zeros(nx, ny + 1))
            sim = Simulation(grid, state, 1, floattype(dt), p, ConstantMeltInput(), sl;
                             ps = PicardSolver(200, 1e-6, LUDirectSolver(grid), grid), cavity_filling = UnfilledCavities(),
                             uplift = IceUplift(), k_face_choice = "implicit_upwind", gap_coupling = ConsistentGapCoupling())
            g = grounded(sim)
            for _ in 1:4
                W_old = water(sim.state)
                step!(sim)
                @test sim.hs.ps.converged && sim.hs.ps.last_iter < 50
                @test maximum(abs, budget_residual(sim, W_old)[g]) < 1e-12 * maximum(abs, Array(sim.state.mdot)[g] ./ p.rho_w)
            end
            NP = Array(sim.state.N)[g] ./ Array(sim.state.po)[g]
            @test all(0 .< NP .< 1) # a filled sheet, neither at the bed nor at the overburden head
        end

        @testset "thin ice with hollows at dt = 1 day (tol = $tol)" for tol in (1e-6, 1e-8)
            # 50 to 250 m of ice on a bumpy bed: hollows by the outlet (below the LAND head) and inland fill with water while
            # their filled rows are nearly flat in N. The head test alone accepted iterates parked at a stop of
            # limit_head_step! (water created and lost, up to 100 times the melt) or cycled to the iteration cap
            # (an outflow-only face opening and closing, a block of filled cells moving together). The boundary-head stop, the
            # stall damping and the water test of the Picard loop converge every step and close the budget.
            nx, ny = 40, 12
            grid = Grid(nx, ny, 3.9e3, 1.1e3)
            x, y = Array(grid.x), Array(grid.y)
            zb = [0.05 * xi + 15 * sin(2pi * xi / 800) * cos(pi * yj / 1100) for xi in x, yj in y]
            H  = [50 + 200 * sqrt(xi / x[end]) for xi in x, yj in y]
            mask = fill(GROUNDED, nx, ny); mask[1, :] .= LAND
            p = ModelParameters()
            state = State(grid)
            set_initial_conditions!(state, grid, p, sl, mask, fill(2.4e-24, nx, ny), zb, zb .+ H, fill(1e-3, nx, ny), fill(0.06, nx, ny),
                                    fill(30.0 / (365 * 86400), nx + 1, ny), zeros(nx, ny + 1), zeros(nx, ny), zeros(nx + 1, ny), zeros(nx, ny + 1))
            sim = Simulation(grid, state, 1, floattype(86400.0), p, ConstantMeltInput(), sl;
                             ps = PicardSolver(500, floattype(tol), LUDirectSolver(grid), grid), cavity_filling = UnfilledCavities(),
                             uplift = IceUplift(), k_face_choice = "implicit_upwind", gap_coupling = ConsistentGapCoupling())
            g = grounded(sim)
            for _ in 1:20
                W_old = water(sim.state)
                step!(sim)
                @test first(Shakti.picard_status(sim.hs))
                @test maximum(abs, budget_residual(sim, W_old)[g]) < 1e-9 * maximum(abs, Array(sim.state.mdot)[g] ./ p.rho_w)
            end
        end

        @testset "LUDirectSolver(lagged = true): GMRES on the last factors, the direct solve's heads" begin
            # A sheet fed by a few moulins, from cold. The lagged solver refactorizes a handful of times in a hundred
            # solves, takes the direct solver's Picard iterations and lands on its head and water to the GMRES
            # tolerance. itmax = 1 makes every GMRES stall: the fallback factorizes and solves directly, so that
            # run is the direct one bit for bit.
            nx, ny = 80, 20
            grid = Grid(nx, ny, 20000.0, 5000.0)
            mask = fill(GROUNDED, nx, ny); mask[1, :] .= LAND; mask[end, :] .= OTHER_BASIN; mask[:, [1, end]] .= OTHER_BASIN
            zs = [6 * (sqrt(x + 5000.0) - sqrt(5000.0)) + 1 for x in grid.x, y in grid.y]
            ieb = fill(1.0 / (365 * 86400.0), nx, ny)
            for (i, j) in ((15, 5), (30, 15), (45, 8), (60, 12))
                ieb[i, j] += 2.0 / (grid.dx * grid.dy)
            end
            p, sl_c = ModelParameters(), RegularizedCoulombSlidingLaw(0.25)
            function lu_sim(ls)
                state = State(grid)
                set_initial_conditions!(state, grid, p, sl_c, mask, fill(5e-25, nx, ny), zeros(nx, ny), zs, fill(0.01, nx, ny), fill(0.05, nx, ny),
                                        fill(1e-6, nx + 1, ny), zeros(nx, ny + 1), ieb, zeros(nx + 1, ny), zeros(nx, ny + 1))
                Simulation(grid, state, 1, floattype(3600.0), p, ConstantMeltInput(), sl_c;
                           ps = PicardSolver(200, floattype(1e-6), ls, grid))
            end
            direct, lagged, stalled = lu_sim(LUDirectSolver(grid)), lu_sim(LUDirectSolver(grid; lagged = true)), lu_sim(LUDirectSolver(grid; lagged = true, itmax = 1))
            @test lagged.kfs isa ImplicitUpwind
            solves = 0
            for _ in 1:10
                foreach(step!, (direct, lagged, stalled))
                solves += direct.hs.ps.last_iter
                @test lagged.hs.ps.last_iter == direct.hs.ps.last_iter && first(Shakti.picard_status(lagged.hs))
                @test maximum(abs, Array(lagged.state.h) .- Array(direct.state.h)) < 1e-12 * maximum(abs, Array(direct.state.h))
                @test maximum(abs, Array(lagged.state.W) .- Array(direct.state.W)) < 1e-10 * maximum(abs, Array(direct.state.W))
                @test Array(stalled.state.h) == Array(direct.state.h) && Array(stalled.state.W) == Array(direct.state.W)
            end
            @test direct.hs.ps.ls.refactorizations[] == solves # one per Picard iteration
            @test lagged.hs.ps.ls.refactorizations[] < solves ÷ 10
            @test stalled.hs.ps.ls.refactorizations[] == solves

            # KLU, the :auto choice on these 1600 cells, against UMFPACK: the same Picard iterations and the same heads and
            # water to rounding, with KLU pivoting afresh only now and then
            @test direct.hs.ps.ls.fact isa Shakti.KLU.KLUFactorization
            umf, klu = lu_sim(LUDirectSolver(grid; factorization = :umfpack)), lu_sim(LUDirectSolver(grid; factorization = :klu))
            for _ in 1:10
                foreach(step!, (umf, klu))
                @test klu.hs.ps.last_iter == umf.hs.ps.last_iter && first(Shakti.picard_status(klu.hs))
                @test maximum(abs, Array(klu.state.h) .- Array(umf.state.h)) < 1e-12 * maximum(abs, Array(umf.state.h))
                @test maximum(abs, Array(klu.state.W) .- Array(umf.state.W)) < 1e-10 * maximum(abs, Array(umf.state.W))
            end
            # Only the first factorization chooses pivots here (1 in 77 refactorizations, still 1 in 559 over 100
            # steps); the bound leaves room for one fresh pivoting on another platform's rounding
            @test klu.hs.ps.ls.refactorizations[] > 50 && klu.hs.ps.ls.pivotings[] <= 2

            # BiCGStabIterativeSolver, the matrix-free (GPU-resident) solver: its stencil carries the same water-depth
            # Newton terms as the assembled matrix, so it takes the direct solver's Picard iterations to its heads, with
            # the multigrid preconditioner (the default) or Jacobi.
            mf = lu_sim(BiCGStabIterativeSolver(grid; rtol = 1e-10, atol = 0.0))
            jac = lu_sim(BiCGStabIterativeSolver(grid; multigrid = false, rtol = 1e-10, atol = 0.0))
            direct = lu_sim(LUDirectSolver(grid))
            for _ in 1:10
                foreach(step!, (direct, mf, jac))
                for sim in (mf, jac)
                    @test sim.hs.ps.last_iter == direct.hs.ps.last_iter && first(Shakti.picard_status(sim.hs))
                    @test maximum(abs, Array(sim.state.h) .- Array(direct.state.h)) < 1e-12 * maximum(abs, Array(direct.state.h))
                    @test maximum(abs, Array(sim.state.W) .- Array(direct.state.W)) < 1e-10 * maximum(abs, Array(direct.state.W))
                end
                @test mf.hs.ps.ls.ws.stats.niter < 20 < jac.hs.ps.ls.ws.stats.niter
            end
            s, gc = mf.state, Shakti.gap_coupling_terms(mf)
            sals, mfls = SparseAssembledLinearSystem(grid), MatrixFreeLinearSystem(grid)
            Shakti.update_SALS_elliptic!(sals, s, grid, p, mf.kfs, mf.ds, gc, mf.dt[], s.h)
            Shakti.update_MFLS_elliptic!(mfls, s, grid, p, mf.kfs, mf.ds, gc, mf.dt[], s.h)
            @test sals.M != sals.M' # the Newton terms are there
            x = randn(nx * ny)
            @test Array(mul!(similar(mfls.rhs), Shakti.StencilOperator(mfls), x)) ≈ sals.M * x rtol = 1e-14
            @test Array(mfls.rhs) == sals.rhs

            # Each multigrid level is the Galerkin product P'*A*P of the one above, P aggregating 2 x 2 cells of the rows
            # with neighbour couplings (an aggregate with none gets an identity row)
            mg = AggregationMultigrid(mfls)
            Shakti.update_multigrid!(mg)
            @test length(mg.levels) > 2
            A = sals.M
            for l in 1:length(mg.levels)-1
                f, c = mg.levels[l], mg.levels[l+1]
                (nxf, nyf), (nxc, nyc) = size(f.aP), size(c.aP)
                w, cf = vec(Array(f.w)), LinearIndices((nxc, nyc))
                Pr = sparse(1:nxf*nyf, [cf[cld(i, 2), cld(j, 2)] for i in 1:nxf, j in 1:nyf][:], w, nxf * nyf, nxc * nyc)
                Ac = Pr' * A * Pr
                Ac += Diagonal(vec(sum(Pr; dims = 1)) .== 0)
                xc = randn(nxc * nyc)
                @test Array(mul!(similar(c.b, nxc * nyc), Shakti.StencilOperator(c.aP, c.aE, c.aW, c.aN, c.aS, nxc, nyc), xc)) ≈ Ac * xc rtol = 1e-12
                A = Ac
            end
        end

        @testset "WithDiffusion: the transmissivity takes a gap solve with the start-of-step melt" begin
            nx, ny = 40, 3
            grid = Grid(nx, ny, 3.9e3, 200.0)
            x = Array(grid.x)
            zb = repeat(80.0 .* (1 .- x ./ x[end]), 1, ny)
            H  = repeat([400.0 * sqrt(max(0.0, 1 - xi / x[end])) for xi in x], 1, ny)
            mask = fill(GROUNDED, nx, ny); mask[end, :] .= LAND
            p = ramp_params()
            state = State(grid)
            set_initial_conditions!(state, grid, p, sl, mask, fill(5e-25, nx, ny), zb, zb .+ H, fill(0.005, nx, ny), zeros(nx, ny),
                                    fill(ub, nx + 1, ny), zeros(nx, ny + 1), fill(5e-3 / 86400, nx, ny), zeros(nx + 1, ny), zeros(nx, ny + 1))
            sim = Simulation(grid, state, 2, floattype(3600.0), p, ConstantMeltInput(), sl; k_face_choice = "implicit_upwind",
                             cavity_filling = UnfilledCavities(), uplift = NoUplift(), gap_coupling = ConsistentGapCoupling(),
                             diffusion_scheme = WithDiffusion(CholeskyDirectSolver(grid)),
                             ps = PicardSolver(200, floattype(1e-11), LUDirectSolver(grid), grid))
            step!(sim)
            s = sim.state; gc = Shakti.gap_coupling_terms(sim)
            @test gc isa Shakti.DiffusiveGapUpdate
            g = Array(s.mask) .== GROUNDED
            # the melt keyword is the melt opening the gap system takes
            mo = copy(s.melt_open)
            s.melt_open0 .= ifelse.(g, 2e-7, 0.0) # a start-of-step melt opening different from the iterate's (melt terms off, so 0)
            Shakti.solve_gap_iterate!(gc, sim.ds, s, grid, p; melt = s.melt_open0); bn0, dbn0 = copy(s.b_next), copy(s.db_next)
            copyto!(s.melt_open, s.melt_open0); Shakti.solve_gap_iterate!(gc, sim.ds, s, grid, p)
            @test s.b_next == bn0 && s.db_next == dbn0
            copyto!(s.melt_open, mo)
            # refresh_head_dependents!: the transmissivity's water from the solve with melt_open0, the head rows' gap (the last
            # b_next) from the iterate's melt. D is fixed here (melt terms off), so the solves can be repeated afterwards.
            Shakti.refresh_head_dependents!(s, grid, p, sim.mt, sim.kfs, sim.sl; cnc = sim.cnc, ds = sim.ds, gc = gc)
            bw, bn_rows = copy(s.b_w), copy(s.b_next)
            Shakti.solve_gap_iterate!(gc, sim.ds, s, grid, p)
            @test s.b_next == bn_rows
            Shakti.solve_gap_iterate!(gc, sim.ds, s, grid, p; melt = s.melt_open0)
            Shakti.compute_b_w_iterate!(s, p, gc)
            @test s.b_w == bw
            Shakti.solve_gap_iterate!(gc, sim.ds, s, grid, p)
            Shakti.compute_b_w_iterate!(s, p, gc)
            @test s.b_w != bw # the iterate's melt would give another transmissivity
        end

    end

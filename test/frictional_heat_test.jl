    @testset "Frictional heat from face products (frictional_heat_abs, frictional_heat_margin)" begin

        YR = 365.25 * 86400
        sl = RegularizedCoulombSlidingLaw(0.25)

        # A State on `mask` with the face fields replaced by the given ones (compute_mdot! reads them as they are).
        function qb_state(grid, mask, ubx, uby, tbx, tby, p)
            nx, ny = size(mask)
            zb = repeat(reshape(-0.01 .* grid.x, nx, 1), 1, ny)
            s = State(grid)
            set_initial_conditions!(s, grid, p, sl, mask, fill(5e-25, nx, ny), zb, zb .+ 600.0, fill(0.02, nx, ny),
                                    fill(0.05, nx, ny), ubx, uby, zeros(nx, ny), tbx, tby)
            s.ub_x .= ubx; s.ub_y .= uby; s.taub_x .= tbx; s.taub_y .= tby
            return s
        end
        mt_of(abs_, margin) = Shakti.melt_terms(ModelParameters(frictional_heat_abs = abs_, frictional_heat_margin = margin))
        function Qb(s, abs_, margin)
            p = ModelParameters(frictional_heat_abs = abs_, frictional_heat_margin = margin)
            compute_mdot!(s, p, Shakti.melt_terms(p))
            return copy(s.Q_b)
        end

        @testset "parameters and MeltTerms" begin
            p = ModelParameters()
            @test p.frictional_heat_abs === :cell && p.frictional_heat_margin === :half
            @test_throws ArgumentError ModelParameters(frictional_heat_abs = :sum)
            @test_throws ArgumentError ModelParameters(frictional_heat_margin = :conserve)
            @test Shakti.melt_terms(p) === MeltTerms{true, true, true, true, true, false}() ===
                  MeltTerms{true, true, true, true, true, false, false, false}()
            @test mt_of(:face, :half) === MeltTerms{true, true, true, true, true, false, true, false}()
            @test mt_of(:cell, :full) === MeltTerms{true, true, true, true, true, false, false, true}()
            @test mt_of(:face, :full) === MeltTerms{true, true, true, true, true, false, true, true}()
        end

        # 10 x 4 cells: GROUNDED west of an OCEAN column, an OTHER_BASIN row in the south and one FROZEN_BED cell;
        # random face fields with y-face products of both signs.
        nx, ny = 10, 4
        grid = Grid(nx, ny, 500.0, 500.0)
        mask = fill(GROUNDED, nx, ny); mask[end, :] .= OCEAN; mask[1, 2] = LAND; mask[:, 1] .= OTHER_BASIN; mask[5, 3] = FROZEN_BED
        # irregular but reproducible fields (x-face products positive, y-face products of both signs)
        ubx = [(30 + 25 * sin(1.3i + 0.7j)) / YR for i in 1:nx+1, j in 1:ny]
        uby = [20 * sin(0.9i - 1.7j) / YR for i in 1:nx, j in 1:ny+1]
        tbx = [1e4 * (1.1 + sin(2.1i * j)) for i in 1:nx+1, j in 1:ny]
        tby = [1e4 * cos(0.4i + 2.3j) for i in 1:nx, j in 1:ny+1]

        @testset "defaults: the v1.0.0 formula, bit for bit" begin
            s = qb_state(grid, mask, ubx, uby, tbx, tby, ModelParameters())
            q = Qb(s, :cell, :half)
            ref = [abs((ubx[i+1, j]*tbx[i+1, j] + ubx[i, j]*tbx[i, j]) / 2 + (uby[i, j+1]*tby[i, j+1] + uby[i, j]*tby[i, j]) / 2)
                   for i in 1:nx, j in 1:ny]
            @test q == ref
            # and mdot with them: the default MeltTerms and the six-flag one compile to the same kernel
            s2 = qb_state(grid, mask, ubx, uby, tbx, tby, ModelParameters())
            compute_mdot!(s2, ModelParameters(), MeltTerms{true, true, true, true, true, false}())
            @test s2.mdot == s.mdot && s2.Q_b == s.Q_b
        end

        @testset "uniform sliding on a strip next to the ocean: P inside, P or 1.5P at the margin" begin
            mk = fill(GROUNDED, nx, ny); mk[end, :] .= OCEAN
            u, t = 30 / YR, 2e4
            P = u * t
            s = qb_state(grid, mk, fill(u, nx + 1, ny), zeros(nx, ny + 1), fill(t, nx + 1, ny), zeros(nx, ny + 1), ModelParameters())
            for a in (:cell, :face)
                h = Qb(s, a, :half); f = Qb(s, a, :full)
                @test all(h[1:nx-1, :] .≈ P)                   # :half: the local heat density everywhere, margin included
                @test all(f[1:nx-2, :] .≈ P)                   # :full: interior unchanged (domain-edge faces keep 1/2)
                @test all(f[nx-1, :] .≈ 1.5P)                  # :full: the margin cell takes the whole ocean face
                @test f[nx, :] == h[nx, :]                     # the OCEAN cell's own Q_b is not changed
            end
        end

        @testset ":face + :full conserves the friction work on the faces of GROUNDED cells" begin
            # GROUNDED interior ringed by OCEAN and LAND, so every face of a GROUNDED cell is a GROUNDED-GROUNDED or a
            # margin face (no domain edge, OTHER_BASIN or FROZEN_BED faces, which keep 1/2 by choice)
            mk = fill(GROUNDED, nx, ny); mk[1, :] .= LAND; mk[end, :] .= OCEAN; mk[:, 1] .= OCEAN; mk[:, end] .= LAND
            s = qb_state(grid, mk, ubx, uby, tbx, tby, ModelParameters())
            g = mk .== GROUNDED
            A = grid.dx * grid.dy
            total = sum(Qb(s, :face, :full)[g]) * A
            work = 0.0
            for j in 1:ny, i in 1:nx+1                         # x faces: face i lies between cells i-1 and i
                (i > 1 && g[i-1, j]) || (i <= nx && g[i, j]) || continue
                work += abs(ubx[i, j] * tbx[i, j]) * A
            end
            for j in 1:ny+1, i in 1:nx
                (j > 1 && g[i, j-1]) || (j <= ny && g[i, j]) || continue
                work += abs(uby[i, j] * tby[i, j]) * A
            end
            @test total ≈ work rtol = 1e-12
            @test sum(Qb(s, :face, :half)[g]) * A < work     # :half credits half of each margin face to no cell
        end

        @testset "a face whose stress opposes its sliding: :cell keeps the signed sum, :face counts it as heat" begin
            mk = fill(GROUNDED, nx, ny)
            u, t = 30 / YR, 2e4
            bx = fill(u, nx + 1, ny); tx = fill(t, nx + 1, ny)
            i, j = 4, 2
            tx[i+1, j] = -0.5t                                # the east face of (4, 2): P_E = -P/2
            s = qb_state(grid, mk, bx, zeros(nx, ny + 1), tx, zeros(nx, ny + 1), ModelParameters())
            P = u * t
            @test Qb(s, :cell, :half)[i, j] ≈ abs(-P/4 + P/2)          # P/4: the signed work of the cell
            @test Qb(s, :face, :half)[i, j] ≈ P/4 + P/2                # 3P/4
            @test Qb(s, :cell, :half)[i+1, j] ≈ P/4 && Qb(s, :face, :half)[i+1, j] ≈ 3P/4   # its east neighbour shares the face
            tx[i+1, j] = -3t                                  # a negative sum: :cell flips its sign, :face adds
            s = qb_state(grid, mk, bx, zeros(nx, ny + 1), tx, zeros(nx, ny + 1), ModelParameters())
            @test Qb(s, :cell, :half)[i, j] ≈ abs(-1.5P + P/2) ≈ P
            @test Qb(s, :face, :half)[i, j] ≈ 2P
            @test Qb(s, :cell, :half)[i-1, j] == Qb(s, :face, :half)[i-1, j]   # cells with positive faces agree exactly
        end

        @testset "Simulation builds the MeltTerms of its parameters" begin
            p = ModelParameters(e_v = 0.0, frictional_heat_abs = :face, frictional_heat_margin = :full)
            s = qb_state(grid, mask, ubx, uby, tbx, tby, p)
            sim = Simulation(grid, s, 1, floattype(86400.0), p, ConstantMeltInput(), sl;
                             ps = PicardSolver(300, floattype(1e-9), LUDirectSolver(grid), grid))
            @test sim.mt === MeltTerms{true, true, true, true, true, false, true, true}()
        end
    end

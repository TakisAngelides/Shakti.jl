@testset "sea level z_sl" begin

    p0 = ModelParameters(e_v = 0.0)
    RW, RSW, GG = p0.rho_w, p0.rho_sw, p0.g

    @testset "default 0, and dirichlet_head takes the sea surface above the bed" begin
        @test p0.z_sl == 0
        @test ModelParameters(z_sl = 12.5).z_sl == floattype(12.5)
        # zb = -100 m under a sea at +10 m: 110 m of sea water
        @test Shakti.dirichlet_head(OCEAN, -100.0, 0.0, RW, RSW, 10.0, GG) ≈ RSW * 110 / RW - 100
        # a bed at 5 m under a sea at 10 m is still submerged; at 20 m it is dry and takes p_atm
        @test Shakti.dirichlet_head(OCEAN, 5.0, 0.0, RW, RSW, 10.0, GG) ≈ RSW * 5 / RW + 5
        @test Shakti.dirichlet_head(OCEAN, 20.0, 0.0, RW, RSW, 10.0, GG) == 20.0
        # z_sl = 0 is the old formula, bit for bit (zb - 0 == zb), and LAND does not see the sea level
        for zb in (-1234.5678, -0.1, 0.0, -0.0, 3.3)
            @test Shakti.dirichlet_head(OCEAN, zb, 0.0, RW, RSW, 0.0, GG) === (-RSW * GG * min(zb, 0.0)) / (RW * GG) + zb
        end
        @test Shakti.dirichlet_head(LAND, 55.0, 0.0, RW, RSW, 40.0, GG) == Shakti.dirichlet_head(LAND, 55.0, 0.0, RW, RSW, 0.0, GG) == 55.0
    end

    # A marine margin: the bed crosses the datum inside the domain, the OCEAN column lies about 120 m deep, and
    # one OCEAN cell has its bed 5 m above the datum.
    nx, ny = 8, 6
    grid = Grid(nx, ny, 1e3, 1e3)
    sl = RegularizedCoulombSlidingLaw(0.25)
    mask = fill(GROUNDED, nx, ny); mask[end, :] .= OCEAN; mask[1, :] .= LAND; mask[:, 1] .= OTHER_BASIN
    zb0 = repeat(reshape(30.0 .- 0.15 .* grid.x, nx, 1), 1, ny)
    zb0[end, 3] = 5.0
    dt = floattype(10800.0)
    function make_state(p, zb; z_sl = p.z_sl)
        s = State(grid)
        set_initial_conditions!(s, grid, p, sl, mask, fill(5e-25, nx, ny), zb, zb .+ 500.0, fill(0.01, nx, ny), fill(0.06, nx, ny),
                                fill(1e-6, nx + 1, ny), zeros(nx, ny + 1), fill(1e-8, nx, ny), zeros(nx + 1, ny), zeros(nx, ny + 1); z_sl)
        return s
    end

    @testset "apply_boundary_pw!: OCEAN pressure of the sea water up to z_sl" begin
        p = ModelParameters(e_v = 0.0, z_sl = 10.0)
        s = make_state(p, zb0)
        ocean = findall(==(OCEAN), Array(s.mask))
        pw, zb = Array(s.pw), Array(s.zb)
        @test all(pw[i] ≈ p.rho_sw * p.g * max(10.0 - zb[i], 0.0) for i in ocean)
        @test pw[nx, 3] ≈ p.rho_sw * p.g * 5.0                              # bed at 5 m, sea at 10 m
        @test pw[1, 3] == p.p_atm && all(pw[i] == p.p_atm for i in findall(==(LAND), Array(s.mask)))
        @test Array(make_state(ModelParameters(e_v = 0.0, z_sl = 40.0), zb0).pw)[nx, 3] ≈ p.rho_sw * p.g * 35.0
    end

    # The datum is arbitrary: raising zb, zs and z_sl by the same D raises the head by D and changes nothing else.
    @testset "datum invariance: zb, zs and z_sl raised together ($name)" for (name, mk) in (
            "GlaDS2Sheet, LU" => (p, zb) -> Simulation(grid, make_state(p, zb), 3, dt, p, ConstantMeltInput(), sl;
                                                        ps = PicardSolver(500, floattype(1e-10), LUDirectSolver(grid), grid)),
            "ShaktiSheet(original = true), Cholesky" => (p, zb) -> Simulation(grid, make_state(p, zb), 3, dt, p, ConstantMeltInput(), sl;
                                                        ps = PicardSolver(500, floattype(1e-10), CholeskyDirectSolver(grid), grid), sheet = ShaktiSheet(original = true)),
            "ShaktiSheet(original = true), matrix-free CG" => (p, zb) -> Simulation(grid, make_state(p, zb), 3, dt, p, ConstantMeltInput(), sl;
                                                        ps = PicardSolver(500, floattype(1e-10), CGIterativeSolver(grid, MatrixFreeLinearSystem; multigrid = false), grid), sheet = ShaktiSheet(original = true)))
        D = 250.0
        a = mk(ModelParameters(e_v = 0.0), zb0)
        b = mk(ModelParameters(e_v = 0.0, z_sl = D), zb0 .+ D)
        @test Array(b.state.pw) ≈ Array(a.state.pw)                         # the boundary pressures before any step
        run!(a); run!(b)
        @test Array(b.state.h) ≈ Array(a.state.h) .+ D rtol = 1e-8
        @test Array(b.state.pw) ≈ Array(a.state.pw) rtol = 1e-6
        @test Array(b.state.b) ≈ Array(a.state.b) rtol = 1e-6
        # a sea level above the datum is not a shift of the bed: it raises the OCEAN heads and so the grounded ones
        c = mk(ModelParameters(e_v = 0.0, z_sl = 20.0), zb0)
        run!(c)
        @test all(Array(c.state.h)[nx, j] ≈ Array(a.state.h)[nx, j] + RSW / RW * 20.0 for j in (2, 4, 5, 6))
        @test Array(c.state.h)[nx, 3] ≈ Array(a.state.h)[nx, 3] + RSW / RW * 15.0   # bed at 5 m: 15 m of sea above it instead of none
    end
    # A sea level that varies in space (State.z_sl, set_sea_level!): each OCEAN cell takes the sea water above its own
    # bed; a uniform field is the parameter, bit for bit.
    @testset "set_sea_level!: per-cell sea level ($name)" for (name, ms) in (
            "GlaDS2Sheet, LU" => (p, s) -> Simulation(grid, s, 3, dt, p, ConstantMeltInput(), sl;
                                                       ps = PicardSolver(500, floattype(1e-10), LUDirectSolver(grid), grid)),
            "ShaktiSheet(original = true), matrix-free CG" => (p, s) -> Simulation(grid, s, 3, dt, p, ConstantMeltInput(), sl;
                                                       ps = PicardSolver(500, floattype(1e-10), CGIterativeSolver(grid, MatrixFreeLinearSystem; multigrid = false), grid), sheet = ShaktiSheet(original = true)))
        p0 = ModelParameters(e_v = 0.0)
        @test all(==(0), Array(make_state(p0, zb0).z_sl))                    # p.z_sl by default
        @test all(==(7.5), Array(set_sea_level!(make_state(p0, zb0), 7.5).z_sl))
        c = ms(ModelParameters(e_v = 0.0, z_sl = 20.0), make_state(ModelParameters(e_v = 0.0, z_sl = 20.0), zb0))
        d = ms(p0, make_state(p0, zb0; z_sl = fill(20.0, nx, ny)))
        run!(c); run!(d)
        @test Array(d.state.h) == Array(c.state.h) && Array(d.state.b) == Array(c.state.b)
        zf = [10.0 * j for i in 1:nx, j in 1:ny]                            # sea level rising with j
        s = make_state(p0, zb0; z_sl = zf)
        pw, zb = Array(s.pw), Array(s.zb)
        @test all(pw[i] ≈ p0.rho_sw * p0.g * max(zf[i] - zb[i], 0.0) for i in findall(==(OCEAN), Array(s.mask)))
        e = ms(p0, s); run!(e)
        h = Array(e.state.h)
        @test all(h[i] ≈ Shakti.dirichlet_head(OCEAN, zb[i], p0.p_atm, p0.rho_w, p0.rho_sw, zf[i], p0.g) for i in findall(==(OCEAN), Array(e.state.mask)))
    end
end

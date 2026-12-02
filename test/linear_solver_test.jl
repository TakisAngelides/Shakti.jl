    @testset "MatrixFreeLinearSystem agrees with SparseAssembledLinearSystem" begin

        # A nontrivial mask/state: GROUNDED interior, OCEAN/LAND/OTHER_BASIN
        # edges, sloped bed, point-source moulin -- exercises every branch of
        # update_SALS_elliptic_kernel!/update_MFLS_elliptic_kernel! (all four mask cases, and
        # every face of the GROUNDED stencil), not just a trivial uniform case
        # that could pass by coincidence.
        nx, ny = 6, 6
        grid = Grid(nx, ny, 1e3, 1e3)
        state = State(grid)
        p = ModelParameters(e_v = 0.0)
        sl = RegularizedCoulombSlidingLaw(0.25)
        kfs = Arithmetic()

        mask = fill(GROUNDED, nx, ny)
        mask[end, :] .= OCEAN
        mask[1, :]   .= LAND
        mask[:, 1]   .= OTHER_BASIN

        A_visc = fill(5e-25, nx, ny)
        zb     = repeat(reshape(-0.02 .* grid.x, nx, 1), 1, ny)
        zs     = zb .+ 500.0
        b      = fill(0.01, nx, ny)
        G      = fill(0.06, nx, ny)
        ub_x   = fill(1e-6, nx + 1, ny)
        ub_y   = zeros(nx, ny + 1)
        ieb    = zeros(nx, ny)
        ieb[3, 3] = 3 / (grid.dx * grid.dy)
        taub_x = zeros(nx + 1, ny) # unused by RegularizedCoulombSlidingLaw (recomputed from N/ub each Picard iteration)
        taub_y = zeros(nx, ny + 1)

        set_initial_conditions!(state, grid, p, sl, mask, A_visc, zb, zs, b, G, ub_x, ub_y, ieb, taub_x, taub_y)

        # Perturb h and recompute everything it feeds, the same sequence
        # Picard_iteration! runs (minus the linear solve itself) -- so the
        # assembly is compared on a state that actually looks like a mid-solve
        # iterate, not just the untouched initial condition.
        state.h .+= 0.01 .* reshape(1:(nx * ny), nx, ny)
        compute_dhdx!(state, grid)
        compute_dhdy!(state, grid)
        compute_pw!(state, p)
        compute_dpwdx!(state, grid, p)
        compute_dpwdy!(state, grid, p)
        compute_N!(state, p)
        compute_face_flux!(state, p)
        compute_Re!(state)
        compute_taub_x!(state, p, sl)
        compute_taub_y!(state, p, sl)
        mt = MeltTerms{p.mdot_includes_G, p.mdot_includes_frictional, p.mdot_includes_potential, p.mdot_includes_sensible, p.mdot_includes_qT}()
        compute_mdot!(state, p, mt)

        sals = SparseAssembledLinearSystem(grid)
        mfls = MatrixFreeLinearSystem(grid)

        Shakti.update_SALS_elliptic!(sals, state, grid, p, kfs)
        Shakti.update_MFLS_elliptic!(mfls, state, grid, p, kfs)

        @test sals.rhs ≈ mfls.rhs

        # Dirichlet BCs (OCEAN/LAND) are eliminated symmetrically -- a
        # GROUNDED cell's coupling to a Dirichlet neighbour is folded into
        # rhs rather than left as a one-sided matrix entry -- so the
        # assembled operator should be exactly symmetric.
        @test issymmetric(sals.M)

        # SALS bakes the minus sign for off-diagonal (neighbor) entries
        # directly into nzval; MFLS stores the raw positive face transmissivity
        # and the minus sign is applied later, in the matvec -- so the
        # diagonal compares directly, but each off-diagonal comparison needs
        # a sign flip.
        for j in 1:ny, i in 1:nx
            @test sals.M.nzval[sals.idxP[i, j]] ≈ mfls.aP[i, j]
            i < nx && @test sals.M.nzval[sals.idxE[i, j]] ≈ -mfls.aE[i, j]
            i > 1  && @test sals.M.nzval[sals.idxW[i, j]] ≈ -mfls.aW[i, j]
            j < ny && @test sals.M.nzval[sals.idxN[i, j]] ≈ -mfls.aN[i, j]
            j > 1  && @test sals.M.nzval[sals.idxS[i, j]] ≈ -mfls.aS[i, j]
        end

    end

    @testset "the two assemblers agree under every head-row option (storage, wall diffusion, gap couplings, frozen cells)" begin

        # update_SALS_*/update_MFLS_* are written twice, once per representation; the test above covers the
        # Arithmetic rows at e_v = 0 and implicit_upwind_test.jl the default sheet. Here the rest of the head rows'
        # terms (englacial storage, SUHMO's wall diffusion, each gap coupling, a FROZEN_BED cell) and b's own
        # diffusion system, on the state a few steps leave.
        nx, ny = 8, 6
        grid = Grid(nx, ny, 1e3, 1e3)
        sl = RegularizedCoulombSlidingLaw(0.25)
        mask = fill(GROUNDED, nx, ny); mask[end, :] .= OCEAN; mask[1, :] .= LAND; mask[:, 1] .= OTHER_BASIN; mask[4, 6] = FROZEN_BED
        zb = repeat(reshape(-0.02 .* grid.x, nx, 1), 1, ny)
        function run_sim(p; kw...)
            state = State(grid)
            set_initial_conditions!(state, grid, p, sl, mask, fill(5e-25, nx, ny), zb, zb .+ 500.0, fill(0.01, nx, ny), fill(0.06, nx, ny),
                                    fill(1e-6, nx + 1, ny), zeros(nx, ny + 1), fill(1e-8, nx, ny), zeros(nx + 1, ny), zeros(nx, ny + 1))
            sim = Simulation(grid, state, 3, floattype(10800.0), p, ConstantMeltInput(), sl; ps = PicardSolver(300, floattype(1e-8), LUDirectSolver(grid), grid), kw...)
            run!(sim)
            return sim
        end
        with_storage, without = ModelParameters(e_v = 1e-3, b_min = 1e-6), ModelParameters(e_v = 0.0, b_min = 1e-6)
        cases = ((with_storage, (;)), (with_storage, (; gap_coupling = ExplicitGapCoupling())),
                 (without, (; sheet = ShaktiSheet(original = true))),
                 (with_storage, (; diffusion_scheme = WithDiffusion(LUDirectSolver(grid)))),
                 (without, (; diffusion_scheme = WithDiffusion(LUDirectSolver(grid)), gap_coupling = ExplicitGapCoupling())))
        for (p, kw) in cases
            sim = run_sim(p; kw...)
            s, gc = sim.state, Shakti.gap_coupling_terms(sim)
            sals, mfls = SparseAssembledLinearSystem(grid), MatrixFreeLinearSystem(grid)
            x = randn(nx * ny)
            Shakti.update_SALS_elliptic!(sals, s, grid, p, sim.kfs, sim.ds, gc, sim.dt[], s.h)
            Shakti.update_MFLS_elliptic!(mfls, s, grid, p, sim.kfs, sim.ds, gc, sim.dt[], s.h)
            @test mul!(similar(mfls.rhs), Shakti.StencilOperator(mfls), x) ≈ sals.M * x rtol = 1e-14
            @test mfls.rhs == sals.rhs
            Shakti.update_SALS_b_diffusion!(sals, s, grid, p, sim.dt[])
            Shakti.update_MFLS_b_diffusion!(mfls, s, grid, p, sim.dt[])
            @test mul!(similar(mfls.rhs), Shakti.StencilOperator(mfls), x) ≈ sals.M * x rtol = 1e-14
            @test mfls.rhs == sals.rhs
        end

    end

    @testset "CGIterativeSolver matches CholeskyDirectSolver" begin

        # Same nontrivial mask/state as above, but this time actually solving
        # (not just comparing assembly) -- CG and Cholesky are only valid
        # because the assembled operator is SPD (see the symmetry test
        # above), so this confirms the swap from GMRES/BiCGSTAB/LU to
        # CG/Cholesky still converges to/produces the same head field.
        nx, ny = 6, 6
        grid = Grid(nx, ny, 1e3, 1e3)
        p = ModelParameters(e_v = 0.0)
        sl = RegularizedCoulombSlidingLaw(0.25)
        kfs = Arithmetic()

        mask = fill(GROUNDED, nx, ny)
        mask[end, :] .= OCEAN
        mask[1, :]   .= LAND
        mask[:, 1]   .= OTHER_BASIN

        A_visc = fill(5e-25, nx, ny)
        zb     = repeat(reshape(-0.02 .* grid.x, nx, 1), 1, ny)
        zs     = zb .+ 500.0
        b      = fill(0.01, nx, ny)
        G      = fill(0.06, nx, ny)
        ub_x   = fill(1e-6, nx + 1, ny)
        ub_y   = zeros(nx, ny + 1)
        ieb    = zeros(nx, ny)
        ieb[3, 3] = 3 / (grid.dx * grid.dy)
        taub_x = zeros(nx + 1, ny) # unused by RegularizedCoulombSlidingLaw (recomputed from N/ub each Picard iteration)
        taub_y = zeros(nx, ny + 1)

        function fresh_state()
            state = State(grid)
            set_initial_conditions!(state, grid, p, sl, mask, A_visc, zb, zs, b, G, ub_x, ub_y, ieb, taub_x, taub_y)
            state.h .+= 0.01 .* reshape(1:(nx * ny), nx, ny)
            compute_dhdx!(state, grid)
            compute_dhdy!(state, grid)
            compute_pw!(state, p)
            compute_dpwdx!(state, grid, p)
            compute_dpwdy!(state, grid, p)
            compute_N!(state, p)
            compute_face_flux!(state, p)
            compute_Re!(state)
            compute_taub_x!(state, p, sl)
            compute_taub_y!(state, p, sl)
            mt = MeltTerms{p.mdot_includes_G, p.mdot_includes_frictional, p.mdot_includes_potential, p.mdot_includes_sensible, p.mdot_includes_qT}()
            compute_mdot!(state, p, mt)
            return state
        end

        state_lu = fresh_state()
        ls_lu = CholeskyDirectSolver(grid)
        Shakti.solve_elliptic_linear_system!(ls_lu, state_lu, grid, p, kfs)

        # amg = true is CGIterativeSolver(g, SparseAssembledLinearSystem)'s
        # default (see linear_solver.jl) -- locking that in here so a future
        # default change doesn't silently drift unnoticed.
        state_cg_default = fresh_state()
        ls_cg_default = CGIterativeSolver(grid, SparseAssembledLinearSystem; rtol = 1e-10, atol = 0.0) # an exact solve: the default rtol is relative to the warm start (Shakti.KRYLOV_RTOL)
        @test ls_cg_default.precond isa AMGPreconditioner
        Shakti.solve_elliptic_linear_system!(ls_cg_default, state_cg_default, grid, p, kfs)
        @test state_cg_default.h ≈ state_lu.h atol=1e-5

        # Plain Jacobi (amg = false, chebyshev_degree = nothing): the baseline
        # every accelerated preconditioner below should beat-or-match on CG
        # iteration count.
        state_cg_jacobi = fresh_state()
        ls_cg_jacobi = CGIterativeSolver(grid, SparseAssembledLinearSystem; amg = false, rtol = 1e-10, atol = 0.0)
        Shakti.solve_elliptic_linear_system!(ls_cg_jacobi, state_cg_jacobi, grid, p, kfs)
        @test state_cg_jacobi.h ≈ state_lu.h atol=1e-5

        state_cg_mf = fresh_state()
        ls_cg_mf = CGIterativeSolver(grid, MatrixFreeLinearSystem; multigrid = false, rtol = 1e-10, atol = 0.0) # MFLS has no amg option (see linear_solver.jl); this is plain Jacobi
        Shakti.solve_elliptic_linear_system!(ls_cg_mf, state_cg_mf, grid, p, kfs)
        @test state_cg_mf.h ≈ state_lu.h atol=1e-5

        # AggregationMultigrid (multigrid.jl), MFLS's default: GPU-capable, and far fewer iterations than Jacobi
        state_cg_mf_mg = fresh_state()
        ls_cg_mf_mg = CGIterativeSolver(grid, MatrixFreeLinearSystem; rtol = 1e-10, atol = 0.0) # an exact solve: the default rtol is relative to the warm start (Shakti.KRYLOV_RTOL)
        @test ls_cg_mf_mg.precond isa AggregationMultigrid
        Shakti.solve_elliptic_linear_system!(ls_cg_mf_mg, state_cg_mf_mg, grid, p, kfs)
        @test state_cg_mf_mg.h ≈ state_lu.h atol=1e-5
        @test ls_cg_mf_mg.ws.stats.niter < ls_cg_mf.ws.stats.niter

        # ChebyshevPreconditioner (see preconditioner.jl): should converge to
        # the same head field as plain Jacobi/Cholesky regardless of degree
        # (it's still an exact solve to CG's tolerance, just via a different
        # preconditioner), and should need fewer outer CG iterations than
        # Jacobi once the degree is large enough to approximate A^-1 well.
        state_cg_cheb = fresh_state()
        ls_cg_cheb = CGIterativeSolver(grid, SparseAssembledLinearSystem; chebyshev_degree = 4, amg = false, rtol = 1e-10, atol = 0.0)
        Shakti.solve_elliptic_linear_system!(ls_cg_cheb, state_cg_cheb, grid, p, kfs)
        @test state_cg_cheb.h ≈ state_lu.h atol=1e-5
        @test ls_cg_cheb.ws.stats.niter <= ls_cg_jacobi.ws.stats.niter

        state_cg_mf_cheb = fresh_state()
        ls_cg_mf_cheb = CGIterativeSolver(grid, MatrixFreeLinearSystem; multigrid = false, chebyshev_degree = 4, rtol = 1e-10, atol = 0.0)
        Shakti.solve_elliptic_linear_system!(ls_cg_mf_cheb, state_cg_mf_cheb, grid, p, kfs)
        @test state_cg_mf_cheb.h ≈ state_lu.h atol=1e-5
        @test ls_cg_mf_cheb.ws.stats.niter <= ls_cg_mf.ws.stats.niter

        # AMGPreconditioner (see preconditioner.jl): SALS-only (no GPU array
        # support in AlgebraicMultigrid.jl). Measured (test/amg_rerun.jl,
        # test/precond_vs_channelization.jl) to consistently beat plain
        # Jacobi's CG iteration count by a wide margin, hence the default.
        state_cg_amg = fresh_state()
        ls_cg_amg = CGIterativeSolver(grid, SparseAssembledLinearSystem; amg = true, rtol = 1e-10, atol = 0.0)
        Shakti.solve_elliptic_linear_system!(ls_cg_amg, state_cg_amg, grid, p, kfs)
        @test state_cg_amg.h ≈ state_lu.h atol=1e-5
        @test ls_cg_amg.ws.stats.niter <= ls_cg_jacobi.ws.stats.niter

        # The construction-time AMG hierarchy comes from SALS's placeholder matrix (no coarse
        # levels); whatever amg_refresh_every is, the first solve must rebuild it from the
        # assembled matrix, or CG runs effectively unpreconditioned until the first refresh.
        for k in (1, 5)
            st = fresh_state()
            ls_k = CGIterativeSolver(grid, SparseAssembledLinearSystem; amg_refresh_every = k, rtol = 1e-10, atol = 0.0) # exact solve, like ls_cg_amg
            @test ls_k.precond.refresh_every == k
            @test isempty(ls_k.precond.precond.ml.levels)
            Shakti.solve_elliptic_linear_system!(ls_k, st, grid, p, kfs)
            @test !isempty(ls_k.precond.precond.ml.levels)
            @test ls_k.ws.stats.niter == ls_cg_amg.ws.stats.niter
            @test st.h ≈ state_lu.h atol=1e-5
        end
        @test CGIterativeSolver(grid, SparseAssembledLinearSystem).precond.refresh_every == 5
        @test_throws ErrorException AMGPreconditioner(CGIterativeSolver(grid, SparseAssembledLinearSystem).lsy.M; refresh_every = 0)

        # amg and chebyshev_degree are mutually exclusive preconditioner
        # choices, and amg isn't offered on MatrixFreeLinearSystem at all.
        @test_throws ErrorException CGIterativeSolver(grid, SparseAssembledLinearSystem; amg = true, chebyshev_degree = 4)
        @test_throws ErrorException CGIterativeSolver(grid, MatrixFreeLinearSystem; amg = true)
        @test_throws ErrorException CGIterativeSolver(grid, MatrixFreeLinearSystem; chebyshev_degree = 4)

    end

    @testset "ChebyshevPreconditioner degrades gracefully on invalid eigenvalue estimate" begin

        # The Lanczos-via-CG-recurrence eigenvalue estimator (estimate_eigenvalue_bounds)
        # is only exact in infinite precision; on ill-conditioned problems it
        # can hand back a nonsensical (even negative) bounds interval instead
        # of erroring (see test/cheb_512_diag.jl, which found exactly this at
        # 512x512 -- too large a grid for a fast unit test, but an all-zero
        # rhs reproduces the same NaN/Inf cascade cheaply and deterministically:
        # gamma = dot(r,r) = 0 makes the very first alphas[1] = gamma/pAp = 0/0).
        # update_chebyshev_bounds! should catch this and keep the previous
        # (here, still-placeholder) bounds rather than propagating NaN/Inf
        # into P.lambda_min/lambda_max, which downstream would either silently
        # corrupt the preconditioner or surface as Krylov.jl's much more
        # cryptic "operator or preconditioner is not SPD" error.
        n = 36
        M = spdiagm(0 => fill(4.0, n), 1 => fill(-1.0, n - 1), -1 => fill(-1.0, n - 1))
        d = fill(4.0, n)
        cheb = ChebyshevPreconditioner(M, d, 4; bounds = :lanczos) # the Lanczos-estimate path this test exercises (the default, :gershgorin, never estimates)
        @test cheb.lambda_min == 1.0 && cheb.lambda_max == 1.0 # construction-time placeholder

        bad_rhs = zeros(n)
        @test_logs (:warn,) match_mode = :any update_chebyshev_bounds!(cheb, bad_rhs)
        @test cheb.lambda_min == 1.0 && cheb.lambda_max == 1.0 # unchanged, not NaN/Inf

    end

    @testset "ChebyshevPreconditioner applies the Chebyshev residual polynomial" begin

        # With A = Diagonal(lambda) and unit Jacobi diagonal, ldiv!(y, P, ones) gives y_i = p(lambda_i),
        # so the residual polynomial 1 - lambda*p(lambda) can be read off pointwise and compared with
        # T_k((d - lambda)/c) / T_k(d/c), d/c the interval's midpoint/half-width. A wrong coefficient
        # at the second step (the Templates-book recurrence) breaks this from degree 2 on.
        cheb_T(k, t) = abs(t) <= 1 ? cos(k * acos(t)) : cosh(k * acosh(t)) # t >= -1 here
        for (lmin, lmax) in ((2 / 30, 2.0), (1.0, 10.0)), k in 1:6
            lam = collect(range(lmin, lmax; length = 201))
            cheb = ChebyshevPreconditioner(Diagonal(lam), ones(length(lam)), k)
            cheb.lambda_min, cheb.lambda_max = lmin, lmax
            y = similar(lam)
            ldiv!(y, cheb, ones(length(lam)))
            dm, c = (lmax + lmin) / 2, (lmax - lmin) / 2
            @test 1 .- lam .* y ≈ cheb_T.(k, (dm .- lam) ./ c) ./ cheb_T(k, dm / c) atol = 1e-12
            @test maximum(abs, 1 .- lam .* y) ≈ 1 / cheb_T(k, dm / c) rtol = 1e-10 # the minimax bound, attained at lmin
        end

    end

    @testset "AggregationMultigrid is a symmetric positive definite preconditioner (CG needs one)" begin

        # An odd-sized grid, so the 2 x 2 aggregates at the far edges are cut to 1 x 2, 2 x 1 and 1 x 1, with a masked
        # hole (OCEAN, Dirichlet rows the weights leave out) inside: the cases the 80 x 20 check did not reach.
        nx, ny = 15, 9
        grid = Grid(nx, ny, 14e3, 8e3)
        p = ModelParameters(e_v = 0.0)
        sl = RegularizedCoulombSlidingLaw(0.25)
        mask = fill(GROUNDED, nx, ny)
        mask[end, :] .= OCEAN; mask[1, :] .= LAND; mask[:, 1] .= OTHER_BASIN
        mask[6:7, 4:5] .= OCEAN; mask[11, 7] = OCEAN
        zb = repeat(reshape(-0.02 .* grid.x, nx, 1), 1, ny)
        b = [0.01 + 0.004 * sin(i + 2j) for i in 1:nx, j in 1:ny]
        ieb = zeros(nx, ny); ieb[3, 3] = 3 / (grid.dx * grid.dy)
        state = State(grid)
        set_initial_conditions!(state, grid, p, sl, mask, fill(5e-25, nx, ny), zb, zb .+ 500.0, b, fill(0.06, nx, ny),
                                fill(1e-6, nx + 1, ny), zeros(nx, ny + 1), ieb, zeros(nx + 1, ny), zeros(nx, ny + 1))
        ls = CGIterativeSolver(grid, MatrixFreeLinearSystem)
        sim = Simulation(grid, state, 1, floattype(3600.0), p, ConstantMeltInput(), sl; cavity_filling = FilledCavities(),
                         uplift = NoUplift(), ps = PicardSolver(500, 1e-9, ls, grid))
        step!(sim)
        mg = ls.precond
        @test mg isa AggregationMultigrid
        Shakti.update_multigrid!(mg)
        @test length(mg.levels) > 2

        Pm(v) = ldiv!(similar(v), mg, copy(v))
        for _ in 1:10
            x, y = randn(nx * ny), randn(nx * ny)
            @test dot(x, Pm(y)) ≈ dot(y, Pm(x)) rtol = 1e-10
            @test dot(x, Pm(x)) > 0
        end
    end
    @testset "LUDirectSolver(factorization = :klu) keeps its pivots until rcond drops, then pivots afresh" begin
        # A diagonally dominant five-point matrix on the solver's own pattern: the first assembled matrix pivots,
        # a small change refactorizes on the kept pivots, and a refactorization judged stale (rcond_ref raised above
        # any rcond) pivots afresh. Every solve stays exact to rounding.
        grid = Grid(6, 6, 600.0, 600.0)
        ls = LUDirectSolver(grid; factorization = :klu)
        @test ls.fact isa Shakti.KLU.KLUFactorization
        @test LUDirectSolver(grid).fact isa Shakti.KLU.KLUFactorization # :auto on 36 cells
        @test LUDirectSolver(grid; factorization = :umfpack).fact isa SparseArrays.UMFPACK.UmfpackLU
        @test_throws ErrorException LUDirectSolver(grid; factorization = :pardiso)
        M = ls.sals.M; n = size(M, 1); rows, vals = rowvals(M), nonzeros(M)
        setdiag!(d) = for j in 1:n, k in nzrange(M, j); vals[k] = rows[k] == j ? d(j) : -1.0 - 0.1 * (rows[k] > j); end
        ls.sals.rhs .= 1:n
        exact() = norm(M * ls.h_vec - ls.sals.rhs) < 1e-12 * norm(ls.sals.rhs)
        setdiag!(j -> 5.0); Shakti.lu_solve!(ls, ls.h_vec)
        @test ls.pivotings[] == 1 && exact()
        setdiag!(j -> 5.0 + j / n); Shakti.lu_solve!(ls, ls.h_vec)
        @test ls.pivotings[] == 1 && exact()
        ls.rcond_ref[] = Inf
        setdiag!(j -> 6.0); Shakti.lu_solve!(ls, ls.h_vec)
        @test ls.pivotings[] == 2 && exact() && isfinite(ls.rcond_ref[])
        @test ls.refactorizations[] == 3
        # neither the refactorization on kept pivots nor the solve allocates, for KLU; UMFPACK's solve does not either
        solve_bytes(ls) = @allocated Shakti.lu_solve!(ls, ls.h_vec)
        # Julia < 1.13 keeps a small fixed allocation in the KLU solve (48 bytes on 1.12); none from 1.13 on
        solve_bytes(ls); @test solve_bytes(ls) <= (VERSION >= v"1.13" ? 0 : 64)
        um = LUDirectSolver(grid; factorization = :umfpack)
        copyto!(nonzeros(um.sals.M), vals); um.sals.rhs .= ls.sals.rhs
        Shakti.lu_solve!(um, um.h_vec)
        @test um.h_vec ≈ ls.h_vec rtol = 1e-12
        @test (@allocated ldiv!(um.h_vec, um.fact, um.sals.rhs)) == 0
    end

    @testset "Smooth cap of the transmissivity's water (smooth_water_cap)" begin
        @test ModelParameters().smooth_water_cap === true
        @test ModelParameters(smooth_water_cap = false).smooth_water_cap === false
        cw = Shakti.capped_water
        r0 = Shakti.WATER_CAP_R0
        W0, s0, s1 = 0.4, 1.0, 1.3
        # off: the plain minimum, with the slope of the smaller side
        for W1 in (0.0, 0.1, 0.39, 0.4, 0.5)
            @test cw(W0, s0, W1, s1, false) == (W1 < W0 ? (W1, s1) : (W0, s0))
        end
        # on: the row's water at or below r0 W0, W0 at or above W0, the same as off there
        for W1 in (0.0, 0.5r0 * W0, r0 * W0, W0, 1.2W0)
            @test cw(W0, s0, W1, s1, true) == cw(W0, s0, W1, s1, false)
        end
        # between: never below the row's water, never above W0, continuous and increasing in W1
        rs = range(r0, 1; length = 2001)
        vals = [cw(W0, s0, r * W0, s1, true)[1] for r in rs]
        @test all(vals .>= rs .* W0 .- 1e-15) && all(vals .<= W0 + 1e-15)
        @test all(diff(vals) .>= -1e-15)
        @test cw(W0, s0, (r0 + 1e-9) * W0, s1, true)[1] ≈ (r0 + 1e-9) * W0 rtol = 1e-7
        @test cw(W0, s0, (1 - 1e-9) * W0, s1, true)[1] ≈ W0 rtol = 1e-7
        # the slope: d/dh of W0 s(W1/W0) with W0 = W0(h), W1 = W1(h), against a central difference
        for r in (0.3, 0.5, 0.8, 0.95)
            h = 0.0; d = 1e-7
            f(h) = cw(W0 + s0 * h, s0, r * W0 + s1 * h, s1, true)[1]
            @test cw(W0, s0, r * W0, s1, true)[2] ≈ (f(h + d) - f(h - d)) / 2d rtol = 1e-5
        end
        # the slope is 1 times the row's slope at r0 and 0 times it at W0 (no kink at either end)
        @test cw(W0, 0.0, (r0 + 1e-9) * W0, 1.0, true)[2] ≈ 1 rtol = 1e-6
        @test abs(cw(W0, 0.0, (1 - 1e-6) * W0, 1.0, true)[2]) < 1e-9
    end

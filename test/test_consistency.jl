# test/test_consistency.jl — filter consistency calibration (NEES vs Q).

using Test
using InsulinGlucoseControl
using LinearAlgebra

const CC_M = baked_hovorka((BW = 70.0,))
cc_ukf(m, sen, Q, R) = UKFConfig(m, sen, Q, R)
cc_ekf(m, sen, Q, R) = EKFConfig(m, sen, Q, R)

@testset "filter consistency calibration" begin

    @testset "NEES decreases monotonically in Q — the premise of bisection" begin
        # Non-monotone NEES invalidates bisection in calibrate_process_noise.
        sc = scenario(:single_meal)
        vals = [first(filter_nees(cc_ukf, CC_M, sc; q_scale = q))
                for q in (1e-3, 1e-2, 1e-1, 1.0)]
        @test all(isfinite, vals)
        @test issorted(vals; rev = true)
        @test vals[1] > vals[end]
    end

    @testset "Q CANNOT make this filter consistent — and that is reported" begin
        # MEASURED 2026-08-15, and it is the reason this file changed shape.
        # NEES saturates in Q:
        #
        #   q_scale  1e-10  1e-8   1e-6   1e-4   1e-2   1.0
        #   NEES/n   0.382  0.382  0.334  0.229  0.140  0.095
        #
        # so no process-noise scale reaches 1.0 and `calibrate_process_noise`
        # is right to refuse. Asserting `converged` here would have been
        # asserting something false about the filter.
        #
        # This changed when the fasting states became genuine equilibria.
        # The sweep recorded in the function's own docstring (7.195 down to
        # 0.089, crossing 1) was taken while the plant diverged immediately
        # from a non-equilibrium start and manufactured the error the
        # calibration was implicitly using.
        r = calibrate_process_noise(cc_ukf, CC_M, :three_meals)
        @test r isa ConsistencyResult
        @test !r.converged                       # the honest answer
        @test r.nees < 0.8                       # conservative, not consistent
        @test r.scenario === :three_meals
        io = IOBuffer(); consistency_report(r; io = io)
        out = String(take!(io))
        @test occursin("NOT CONVERGED", out)     # says so rather than implying
        @test occursin("conservative", out)
        @test occursin("THIS scenario", out)     # the caveat travels
    end

    @testset "P0 calibration DOES reach consistency" begin
        # P0 is the binding parameter: it is both what the initial estimate
        # is drawn from and what the filter claims, so it sets the scale of
        # the error the run inherits.
        #
        #   p0_scale  1e-3   1e-2   3e-2   1e-1
        #   NEES/n    1.157  0.863  0.434  0.140
        r = calibrate_initial_covariance(cc_ukf, CC_M, :three_meals)
        @test r isa ConsistencyResult
        @test r.converged
        @test isapprox(r.nees, 1.0; atol = 0.1)
        @test 0 < r.q_scale < 1                  # field carries the p0 scale
        @test r.scenario === :three_meals
        @test r.evaluations <= 20
        io = IOBuffer(); consistency_report(r; io = io)
        out = String(take!(io))
        @test occursin("consistent", out)
        @test occursin("THIS scenario", out)
    end

    @testset "the calibrated scale is SCENARIO-DEPENDENT" begin
        # The whole reason a NEES figure without its scenario is not
        # interpretable, and one of the concrete motivations for
        # simulation/scenarios.jl. Measured: 0.0075 vs 0.0422.
        a = calibrate_initial_covariance(cc_ukf, CC_M, :three_meals)
        b = calibrate_initial_covariance(cc_ukf, CC_M, :single_meal)
        @test a.converged && b.converged
        @test !isapprox(a.q_scale, b.q_scale; rtol = 0.2)
    end

    @testset "different filters agree, which is the cross-check" begin
        # UKF and EKF calibrating to nearly the same scale says the quantity
        # is a property of the MODEL and SCENARIO, not of the filter — which
        # is what makes "the filter is defective" the wrong reading of a bad
        # NEES. Measured: both 0.0075 on :three_meals.
        u = calibrate_initial_covariance(cc_ukf, CC_M, :three_meals)
        e = calibrate_initial_covariance(cc_ekf, CC_M, :three_meals)
        @test u.converged && e.converged
        @test isapprox(u.q_scale, e.q_scale; rtol = 0.5)
    end

    @testset "an unreachable target is reported, not faked" begin
        # NEES saturates in Q, so a target below the large-Q asymptote
        # cannot be hit. Returning the endpoint as though it were a solution
        # would be the failure mode worth guarding.
        r = calibrate_process_noise(cc_ukf, CC_M, :single_meal;
                                     target = 1e-6, bracket = (1e-3, 1.0))
        @test !r.converged
        @test r.trace === nothing        # no trace for a non-solution
        @test r.bracket == (1e-3, 1.0)
    end

    @testset "an estimator with no covariance is refused" begin
        # MHE and FIE carry none; NEES is undefined for them and must not be
        # fabricated.
        mkmhe(m, sen, Q, R) = MHEConfig(m, sen, Q, R, 5)
        @test_throws ArgumentError calibrate_process_noise(mkmhe, CC_M, :single_meal)
        @test isnan(first(filter_nees(mkmhe, CC_M, scenario(:single_meal))))
    end

    @testset "input validation" begin
        @test_throws ArgumentError calibrate_process_noise(cc_ukf, CC_M, :single_meal;
                                                            bracket = (1.0, 0.1))
        @test_throws ArgumentError calibrate_process_noise(cc_ukf, CC_M, :single_meal;
                                                            bracket = (0.0, 1.0))
        @test_throws ArgumentError calibrate_process_noise(cc_ukf, CC_M, :not_a_scenario)
    end
end

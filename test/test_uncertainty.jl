# test/test_uncertainty.jl — sensor/infusion/plant uncertainty (graceful degradation, ordering).

using Test
using InsulinGlucoseControl
using LinearAlgebra
using Random

const UQ_M = baked_hovorka((BW = 70.0,))
const UQ_NAMES = state_names(UQ_M)
const UQ_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                    :s1=>0.0,:s2=>0.0,:I_t=>5.0,:G1=>0.0,:G2=>0.0)[s] for s in UQ_NAMES]

"""Run the standard loop with configurable uncertainty on all three axes."""
function uq_run(; noise = GaussianNoise(0.1), delivery = IdentityDelivery(),
                 design = UQ_M, plant = UQ_M, seed = 11, tspan = (0.0, 300.0))
    sensor = SensorModel(plant, [StateSensorConfig(:G_t, 5.0; noise_model = noise)])
    act    = ActuatorModel(plant, [ChannelActuatorConfig(:U_i; delivery_fn = delivery)])
    # The ESTIMATOR and CONTROLLER use `design`; the plant is `plant`. When
    # they differ, that is the plant-uncertainty axis.
    est = UKFConfig(design, sensor, scaled_covariance(design, 0.01), reshape([0.01],1,1))
    ctrl = NMPCController(design, 4, 5.0, 6.0)
    return simulate(plant, ctrl, NMPCState(4), sensor, act, est,
                    UKFState(copy(UQ_X0), scaled_covariance(design, 0.1)),
                    Patient(:uq, (BW = 70.0,), UQ_X0, :synthetic),
                    scenario(:single_meal).profile, tspan, 5.0;
                    rng = MersenneTwister(seed), label = "uq")
end

@testset "sensor uncertainty" begin
    @testset "ColoredNoise runs and is genuinely autocorrelated" begin
        # REGRESSION: ColoredNoise had never been executed. Every call site
        # built `SensorState(-Inf, 0.0, nothing)` by hand, hardcoding "this
        # noise model has no memory" — true for NoNoise and GaussianNoise,
        # false for the one model whose entire content is memory. It died
        # with a MethodError at the first `measure`.
        sensor = SensorModel(UQ_M, [StateSensorConfig(:G_t, 5.0;
                                     noise_model = ColoredNoise(0.4, 30.0))])
        st = initial_sensor_states(sensor)
        @test st[:G_t].noise_state isa ColoredNoiseState
        rng = MersenneTwister(1)
        vals = Float64[]
        for k in 0:39
            ctx = TickContext(5.0 * k, 5.0, t -> [0.0]; rng = rng)
            r, st = measure(sensor, st, UQ_M, UQ_X0, ctx, NamedTuple())
            push!(vals, r[:G_t])
        end
        @test all(isfinite, vals)
        @test length(unique(vals)) > 1          # it is actually noisy

        # Autocorrelation is the POINT of colored noise: CGM error is
        # correlated in time, and every filter here is optimal under white
        # noise. A white model cannot exercise that mismatch.
        e = vals .- observable_value(UQ_M, :G_t, UQ_X0)
        lag1 = sum(e[1:end-1] .* e[2:end]) / sum(abs2, e)
        @test lag1 > 0.2

        gs = SensorModel(UQ_M, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.4))])
        gst = initial_sensor_states(gs)
        @test gst[:G_t].noise_state === nothing   # memoryless, correctly
        rng2 = MersenneTwister(1); vg = Float64[]
        for k in 0:39
            ctx = TickContext(5.0 * k, 5.0, t -> [0.0]; rng = rng2)
            r, gst = measure(gs, gst, UQ_M, UQ_X0, ctx, NamedTuple())
            push!(vg, r[:G_t])
        end
        eg = vg .- observable_value(UQ_M, :G_t, UQ_X0)
        @test abs(sum(eg[1:end-1] .* eg[2:end]) / sum(abs2, eg)) < lag1
    end

    @testset "estimator degrades gracefully as sensor noise grows" begin
        errs = map((0.05, 0.5, 2.0)) do σ
            estimator_report(uq_run(noise = GaussianNoise(σ)))[:mean_aggregate_error]
        end
        @test all(isfinite, errs)
        # Not asserting monotonicity: one seed and a nonlinear closed loop do
        # not guarantee it, and a test that demands it would be asserting
        # luck. The real requirement is that nothing diverges.
        @test all(e -> e < 10.0, errs)
    end

    @testset "the loop survives colored sensor noise end to end" begin
        tr = uq_run(noise = ColoredNoise(0.3, 30.0))
        @test all(isfinite, tr.y[:G_t])
        @test all(isfinite, estimator_report(tr)[:mean_aggregate_error])
    end
end

@testset "infusion uncertainty" begin
    @testset "quantized delivery rounds DOWN and stays in the box" begin
        # Rounding down is the conservative direction for insulin and is a
        # deliberate choice, not an artefact — over-delivery is the dangerous
        # error.
        act = ActuatorModel(UQ_M, [ChannelActuatorConfig(:U_i;
                                    delivery_fn = QuantizedDelivery(0.05))])
        st = Dict(c => ActuatorState(nothing, nothing) for c in channel_names(act))
        ctx = TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1))
        ua, st2 = deliver(act, st, Dict(:U_i => 1.237), ctx)
        @test ua[:U_i] <= 1.237
        @test isapprox(ua[:U_i], 1.20; atol = 1e-9)
        ur, _ = report_actuation(act, st2, ua, ctx)
        @test isfinite(ur[:U_i])
    end

    @testset "the loop survives a coarse pump increment" begin
        for step in (0.05, 1.0, 5.0)
            tr = uq_run(delivery = QuantizedDelivery(step))
            @test all(isfinite, tr.y[:G_t])
            u = tr.u_actual[:U_i]
            @test all(0.0 .<= u .<= 100.0)
            # Every delivered value must land on the quantization grid.
            # Measured as DISTANCE TO THE NEAREST grid point rather than by
            # recomputing floor(u/step)*step: re-deriving the quantizer's own
            # arithmetic from an already-quantized value trips on a one-ULP
            # boundary, which is a property of floating point, not of the
            # actuator.
            @test all(u) do u_i
                r = mod(u_i, step)
                min(r, step - r) < 1e-6
            end
        end
    end

    @testset "coarser quantization does not silently improve control" begin
        fine   = metrics_report(uq_run(delivery = QuantizedDelivery(0.05)); target = 6.0)
        coarse = metrics_report(uq_run(delivery = QuantizedDelivery(5.0));  target = 6.0)
        @test isfinite(fine[:iae]) && isfinite(coarse[:iae])
        # A 5 U/min grid discards most of the controller's resolution. It is
        # allowed to be worse; it must not be dramatically BETTER, which
        # would mean the fine case was being penalised by something else.
        @test coarse[:iae] > 0.5 * fine[:iae]
    end
end

@testset "plant uncertainty (design model != plant)" begin
    # The axis that matters most for this project: dual control exists
    # because the internal model is wrong about the state, and a mismatched
    # parameter set is the cheapest way to make that concrete.
    matched  = uq_run(design = UQ_M, plant = UQ_M)
    sens_hi  = uq_run(design = baked_hovorka((BW = 70.0, S_IT = 0.0102)), plant = UQ_M)
    sens_lo  = uq_run(design = baked_hovorka((BW = 70.0, S_IT = 0.00256)), plant = UQ_M)
    weight   = uq_run(design = baked_hovorka((BW = 85.0,)), plant = UQ_M)

    @testset "mismatched designs still run" begin
        for tr in (matched, sens_hi, sens_lo, weight)
            @test all(isfinite, tr.y[:G_t])
            @test all(isfinite, tr.x̂)
        end
    end

    @testset "mismatch changes the trajectory" begin
        # If a 2x insulin-sensitivity error produced an identical trace, the
        # design model would not be influencing the loop at all.
        @test matched.u_actual[:U_i] != sens_hi.u_actual[:U_i]
        @test matched.u_actual[:U_i] != sens_lo.u_actual[:U_i]
        @test matched.u_actual[:U_i] != weight.u_actual[:U_i]
    end

    @testset "the matched design estimates its own plant best" begin
        # The one ordering that must hold: a filter using the true parameters
        # should track the true state at least as well as one using wrong
        # ones. If this fails, the estimator is not really using its model.
        em = estimator_report(matched)[:mean_aggregate_error]
        for tr in (sens_hi, sens_lo, weight)
            @test estimator_report(tr)[:mean_aggregate_error] >= em - 1e-9
        end
    end

    @testset "NEES exposes overconfidence under mismatch" begin
        # A filter running the wrong model is wrong in a way its covariance
        # does not know about, so NEES should be no better than matched.
        # This is the check that was impossible before the trace carried P.
        nm = estimator_report(matched)[:nees_ratio]
        nh = estimator_report(sens_hi)[:nees_ratio]
        @test isfinite(nm) && isfinite(nh)
        @test nh >= nm - 1e-9
    end
end

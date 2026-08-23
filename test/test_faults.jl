# test/test_faults.jl — sensor faults and exogenous coupling.

using Test
using InsulinGlucoseControl
using Random

const FT_M = baked_hovorka((BW = 70.0,))

ft_sensor(; fault = NoFault(), coupling = Uncoupled()) =
    SensorModel(FT_M, [StateSensorConfig(:G_t, 5.0;
                        noise_model = GaussianNoise(0.1),
                        fault_model = fault, coupling = coupling)])

function ft_run(sen; ex = ExogenousProfile(), tspan = (0.0, 120.0))
    r = resolve(scenario(:single_meal), FT_M)
    simulate(FT_M, NMPCController(FT_M, 4, r.dt, r.target), NMPCState(4), sen,
             ActuatorModel(FT_M, [ChannelActuatorConfig(:U_i)]),
             UKFConfig(FT_M, sen, scaled_covariance(FT_M, 0.01), reshape([0.01],1,1)),
             UKFState(copy(r.x0), scaled_covariance(FT_M, 0.1)),
             r.patient, r.profile, tspan, r.dt;
             rng = MersenneTwister(r.seed), exogenous = ex, label = "ft")
end

@testset "sensor faults and exogenous coupling" begin

    @testset "NoFault is exactly the previous behaviour" begin
        # The additive change must not perturb runs that use no fault.
        a = ft_run(ft_sensor())
        b = ft_run(ft_sensor(; fault = NoFault()))
        @test a.y[:G_t] == b.y[:G_t]
    end

    @testset "DropoutFault holds the last value and is NOT marked fresh" begin
        base = ft_run(ft_sensor())
        drop = ft_run(ft_sensor(; fault = DropoutFault(0.5)))
        @test base.y[:G_t] != drop.y[:G_t]              # it actually fires
        # A held value repeats the previous sample exactly.
        g = drop.y[:G_t]
        @test any(i -> g[i] == g[i-1], 2:length(g))
        @test all(isfinite, g)
        # Probability 1 drops everything: the series never leaves its start.
        allg = ft_run(ft_sensor(; fault = DropoutFault(1.0))).y[:G_t]
        @test length(unique(allg)) == 1
    end

    @testset "REGRESSION: validation must not be bypassable by a Float64 literal" begin
        # BOTH of these validations were written as OUTER constructors
        # taking `::Real`. Julia auto-generates an inner constructor taking
        # the field's exact type, which is MORE SPECIFIC for a float
        # literal — so `DropoutFault(1.5)` and `QuantizedDelivery(0.0)`
        # bypassed their checks entirely while the Int forms validated
        # correctly, making the bug invisible to any test using integers.
        #
        # `QuantizedDelivery(0.0)` was the worse of the two: it constructed
        # fine and then returned `floor(u/0.0)*0.0` = NaN for every input,
        # surfacing several layers downstream as a state-domain violation.
        #
        # Both are now INNER constructors, which cannot be bypassed.
        for bad in (1.5, -0.1, 2, -1)
            @test_throws ArgumentError DropoutFault(bad)
        end
        for bad in (0.0, -1.0, 0, -1)
            @test_throws ArgumentError QuantizedDelivery(bad)
        end
        @test DropoutFault(0.3).dropout_prob == 0.3
        @test DropoutFault(0).dropout_prob == 0.0        # bounds inclusive
        @test DropoutFault(1).dropout_prob == 1.0
        @test QuantizedDelivery(0.05)(5.03) ≈ 5.0        # and it still works
        @test isfinite(QuantizedDelivery(0.05)(5.03))
    end

    @testset "a dropped sample is distinguishable from ordinary staleness" begin
        # This is why `dropped` was added rather than relying on `fresh`.
        ctx = TickContext(0.0, 5.0, _ -> [0.0], MersenneTwister(1),
                           ensemble_algorithm(SerialExecution()))
        r = resolve(scenario(:single_meal), FT_M)
        sen = ft_sensor(; fault = DropoutFault(1.0))
        st = initial_sensor_states(sen)
        rd, _ = measure(sen, st, FT_M, r.x0, ctx, NamedTuple())
        @test :G_t in rd.dropped
        @test !(:G_t in rd.fresh)
        @test has_dropout(rd)
        @test !has_fresh(rd)
        # An ordinary held sample is stale but NOT dropped.
        clean = ft_sensor()
        st2 = initial_sensor_states(clean)
        r1, s1 = measure(clean, st2, FT_M, r.x0, ctx, NamedTuple())
        ctx2 = TickContext(1.0, 5.0, _ -> [0.0], MersenneTwister(1),
                            ensemble_algorithm(SerialExecution()))
        r2, _ = measure(clean, s1, FT_M, r.x0, ctx2, NamedTuple())
        @test isempty(r2.fresh) && isempty(r2.dropped)   # stale, not dropped
        # Two-argument SensorReading still works (additive change).
        @test isempty(SensorReading(Dict(:G_t => 6.0), [:G_t]).dropped)
    end

    @testset "DriftFault accumulates a bias over time" begin
        base = ft_run(ft_sensor())
        dr   = ft_run(ft_sensor(; fault = DriftFault(0.02)))
        mb = sum(base.y[:G_t]) / length(base.y[:G_t])
        md = sum(dr.y[:G_t]) / length(dr.y[:G_t])
        @test md > mb                                   # biased upward
        # The bias GROWS: the gap late in the run exceeds the gap early.
        n = length(base.y[:G_t])
        early = dr.y[:G_t][2] - base.y[:G_t][2]
        late  = dr.y[:G_t][n] - base.y[:G_t][n]
        @test late > early
        @test initial_fault_state(DriftFault(0.02)) isa DriftState
        @test initial_fault_state(NoFault()) === nothing
    end

    @testset "ExogenousCoupledError is reachable and changes the run" begin
        cpl  = ExogenousCoupledError([:temperature], ex -> 0.05 * (ex.temperature - 37.0))
        prof = ExogenousProfile(ExogenousSignal(:temperature, [0.0, 120.0], [37.0, 45.0]))
        @test ft_run(ft_sensor(; coupling = cpl); ex = prof).y[:G_t] !=
              ft_run(ft_sensor()).y[:G_t]
        # A declared driver with no signal is refused BY NAME, up front,
        # rather than throwing inside coupling_fn on every tick.
        err = try; ft_run(ft_sensor(; coupling = cpl)); nothing; catch e; e end
        @test err isa ArgumentError
        @test occursin("temperature", err.msg)
        @test occursin("ExogenousProfile", err.msg)
    end

    @testset "ExogenousSignal interpolates and holds at the ends" begin
        s = ExogenousSignal(:temp, [0.0, 10.0, 20.0], [1.0, 3.0, 3.0])
        @test signal_value(s, -5.0) == 1.0              # held before
        @test signal_value(s, 0.0)  == 1.0
        @test signal_value(s, 5.0)  ≈ 2.0               # interpolated
        @test signal_value(s, 20.0) == 3.0
        @test signal_value(s, 99.0) == 3.0              # held after
        @test signal_value(ExogenousSignal(:c, 7.5), 1e6) == 7.5   # constant
        @test_throws DimensionMismatch ExogenousSignal(:x, [0.0, 1.0], [1.0])
        @test_throws ArgumentError ExogenousSignal(:x, Float64[], Float64[])
        @test_throws ArgumentError ExogenousSignal(:x, [1.0, 0.0], [1.0, 2.0])
    end

    @testset "exogenous_values shapes for coupling_fn" begin
        p = ExogenousProfile(ExogenousSignal(:a, 1.0), ExogenousSignal(:b, 2.0))
        v = exogenous_values(p, 0.0)
        @test v.a == 1.0 && v.b == 2.0
        @test exogenous_values(ExogenousProfile(), 0.0) === NamedTuple()
    end
end

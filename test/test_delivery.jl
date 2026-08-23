# test/test_delivery.jl — stateful actuator delivery (apply_delivery with state).

using Test
using InsulinGlucoseControl
using Random

const DL_M = baked_hovorka((BW = 70.0,))

function dl_run(dfn; tspan = (0.0, 120.0))
    r = resolve(scenario(:single_meal), DL_M)
    sen = SensorModel(DL_M, [StateSensorConfig(:G_t, 5.0;
                              noise_model = GaussianNoise(0.1))])
    simulate(DL_M, NMPCController(DL_M, 4, r.dt, r.target), NMPCState(4), sen,
             ActuatorModel(DL_M, [ChannelActuatorConfig(:U_i; delivery_fn = dfn)]),
             UKFConfig(DL_M, sen, scaled_covariance(DL_M, 0.01), reshape([0.01],1,1)),
             UKFState(copy(r.x0), scaled_covariance(DL_M, 0.1)),
             r.patient, r.profile, tspan, r.dt;
             rng = MersenneTwister(r.seed), label = "dl")
end

@testset "stateful delivery" begin

    @testset "BACKWARD COMPATIBILITY: stateless models are unchanged" begin
        # The generic `apply_delivery` fallback calls any callable as
        # `fn(u)` and passes state through. If this fails, the contract
        # change broke every existing caller.
        base = dl_run(IdentityDelivery())
        @test dl_run(u -> Float64(u)).u_actual[:U_i] == base.u_actual[:U_i]
        @test all(isfinite, dl_run(QuantizedDelivery(0.5)).u_actual[:U_i])
        # A plain anonymous scaling still works and still scales.
        scaled = dl_run(u -> 0.5 * Float64(u))
        @test all(scaled.u_actual[:U_i] .<= base.u_commanded[:U_i] .+ 1e-9)
        @test initial_delivery_state(IdentityDelivery()) === nothing
    end

    @testset "RateLimitedDelivery binds at exactly its bound" begin
        base = dl_run(IdentityDelivery())
        unconstrained = maximum(abs, diff(base.u_actual[:U_i]))
        for mr in (0.1, 0.02, 0.005)
            tr = dl_run(RateLimitedDelivery(mr))
            observed = maximum(abs, diff(tr.u_actual[:U_i]))
            @test observed <= mr * 5.0 + 1e-9        # dt = 5 min
            @test all(>=(0), tr.u_actual[:U_i])      # never negative
        end
        # A limit tighter than the natural slew must actually constrain.
        tight = dl_run(RateLimitedDelivery(0.005))
        @test maximum(abs, diff(tight.u_actual[:U_i])) < unconstrained
        # commanded and delivered DIVERGE — the diagnostic the three-way
        # split exists for, now reachable for a reason other than saturation.
        @test tight.u_commanded[:U_i] != tight.u_actual[:U_i]
        @test_throws ArgumentError RateLimitedDelivery(0.0)
        @test_throws ArgumentError RateLimitedDelivery(-1.0)
        @test initial_delivery_state(RateLimitedDelivery(1.0)) isa RateLimitState
    end

    @testset "TransportDelayDelivery lags by whole ticks" begin
        base = dl_run(IdentityDelivery())
        td = dl_run(TransportDelayDelivery(15.0))       # 3 ticks at dt = 5
        # Nothing has arrived while the buffer fills — delivering the
        # current command instead would make the delay silently absent.
        @test all(iszero, td.u_actual[:U_i][1:3])
        @test td.u_actual[:U_i] != base.u_actual[:U_i]
        # After the lag, delivered equals what was commanded 3 ticks earlier.
        n = length(td.u_actual[:U_i])
        @test td.u_actual[:U_i][5:n] ≈ td.u_commanded[:U_i][2:n-3]
        # Zero delay is the identity.
        @test dl_run(TransportDelayDelivery(0.0)).u_actual[:U_i] == base.u_actual[:U_i]
        # A fractional-tick delay is REFUSED, not silently rounded: it needs
        # interpolation between buffered commands, a modelling choice.
        err = try; dl_run(TransportDelayDelivery(7.0)); nothing; catch e; e end
        @test err isa ArgumentError
        @test occursin("whole number", err.msg)
        @test_throws ArgumentError TransportDelayDelivery(-1.0)
        @test initial_delivery_state(TransportDelayDelivery(5.0)) isa TransportDelayState
    end

    @testset "apply_delivery contract, called directly" begin
        ctx = TickContext(0.0, 5.0, _ -> [0.0], MersenneTwister(1),
                           ensemble_algorithm(SerialExecution()))
        u, st = apply_delivery(IdentityDelivery(), 3.0, nothing, ctx)
        @test u == 3.0 && st === nothing
        # Rate limit: from 0, one tick of a 0.1/min limit allows 0.5.
        u2, st2 = apply_delivery(RateLimitedDelivery(0.1), 100.0, RateLimitState(0.0), ctx)
        @test u2 ≈ 0.5
        @test st2.last_u ≈ 0.5
        # And it ratchets rather than resetting.
        u3, _ = apply_delivery(RateLimitedDelivery(0.1), 100.0, st2, ctx)
        @test u3 ≈ 1.0
        # Downward slew cannot go negative.
        u4, _ = apply_delivery(RateLimitedDelivery(10.0), 0.0, RateLimitState(1.0), ctx)
        @test u4 >= 0.0
    end
end

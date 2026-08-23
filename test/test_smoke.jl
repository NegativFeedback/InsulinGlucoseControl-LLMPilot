# test/test_smoke.jl — staged MVP path validation (mirrors scripts/mvp_example.jl).

using Test
using InsulinGlucoseControl
using LinearAlgebra
using Random

const PATIENT_PARAMS = (BW = 70.0,)

@testset "1. model constructs" begin
    # Baked Hovorka is the default runtime; live HovorkaModel is gen-only.
    model = baked_hovorka(PATIENT_PARAMS)
    @test model isa AbstractModel
    @test model isa BakedModel
    @test is_simulator_capable(model)
    @test is_design_capable(model)

    # Live symbolic still constructs (gen input), but is not the plant.
    live = symbolic_model(:hovorka, PATIENT_PARAMS)
    @test live isa AbstractModel
    @test state_names(live) == state_names(model)

    # Baked Bergman is also a valid baked runtime model (design-capable)
    berg = baked_bergman()
    @test berg isa BakedModel
    @test !isempty(state_names(berg))

    names = state_names(model)
    @test model isa AbstractModel
    @test is_simulator_capable(model)
    @test is_design_capable(model)

    names = state_names(model)
    @test !isempty(names)
    @test all(n -> n isa Symbol, names)
    @test length(unique(names)) == length(names)

    # VERIFY LOCALLY (state_trace.jl / hovorka.jl): var_symbol must strip
    # the `(t)` call wrapper. If it did not, these would read :|Q1(t)|.
    @test !any(n -> occursin("(", String(n)), names)
    @info "post-structural_simplify states" names
end

@testset "2. advance runs and is finite" begin
    model = baked_hovorka(PATIENT_PARAMS)
    names = state_names(model)
    defaults = Dict(:Q1 => 100.0, :Q2 => 100.0, :x1 => 0.0, :x2 => 0.0, :x3 => 0.0,
                    :s1 => 0.0, :s2 => 0.0, :I_t => 5.0, :G1 => 0.0, :G2 => 0.0)
    @test all(n -> haskey(defaults, n), names)   # catches an unexpected state set

    x0 = [defaults[n] for n in names]
    x1 = advance(model, x0, 0.0, 0.0, 0.0, 5.0)

    # VERIFY LOCALLY (hovorka.jl advance): sol[end] is assumed to come back
    # in post_simplify_states order and with that length.
    @test length(x1) == length(x0)
    @test all(isfinite, x1)
    @test x1 != x0                                # something actually moved
end

@testset "2b. bound parameters resolve from their bindings" begin
    # kb1/kb2/kb3 are declared `@parameters kb1 = (ka1*S_IT)`, i.e. bound.
    # _hovorka_param_map used to assign them explicitly as a hedge against
    # not knowing whether MTK recomputes them from an overridden S_IT.
    # That hedge broke on modern MTK. This checks the property the hedge
    # was standing in for: overriding insulin sensitivity must change the
    # insulin-action dynamics. P0.2: exercised on baked_hovorka (default
    # runtime); the live path is covered in test_baked_equivalence.
    names = state_names(baked_hovorka(PATIENT_PARAMS))
    x0 = [n === :Q1 ? 100.0 : n === :I_t ? 5.0 : 0.0 for n in names]

    lo = advance(baked_hovorka((BW = 70.0, S_IT = 0.00512)), x0, 0.0, 0.0, 0.0, 30.0)
    hi = advance(baked_hovorka((BW = 70.0, S_IT = 0.05120)), x0, 0.0, 0.0, 0.0, 30.0)

    i = findfirst(==(:x1), names)
    @test i !== nothing
    # x1 is driven by kb1*I_t with kb1 = ka1*S_IT: a 10x S_IT must show up.
    @test !isapprox(lo[i], hi[i]; rtol = 1e-6)
    @test abs(hi[i]) > abs(lo[i])
end

@testset "3. observables resolve" begin
    model = baked_hovorka(PATIENT_PARAMS)
    names = state_names(model)
    x0 = [n === :Q1 ? 100.0 : n === :I_t ? 5.0 : 0.0 for n in names]

    g = observable_value(model, :G_t, x0)
    @test isfinite(g)
    @test g > 0
    @test :G_t in observable_names(model)
    @test_throws ArgumentError observable_value(model, :not_a_variable, x0)
end

@testset "4. sensor sample-and-hold reports freshness (C1)" begin
    model = baked_hovorka(PATIENT_PARAMS)
    names = state_names(model)
    x0 = [n === :Q1 ? 100.0 : n === :I_t ? 5.0 : 0.0 for n in names]

    # sample_period 15 against dt 5 => ticks 2 and 3 must be STALE. This is
    # the configuration that silently corrupted the estimators before
    # SensorReading existed.
    sensor = SensorModel(model, [StateSensorConfig(:G_t, 15.0; noise_model = GaussianNoise(0.1))])
    states = Dict(sym => SensorState(-Inf, 0.0, nothing) for sym in sensed_names(sensor))
    rng = MersenneTwister(1)

    freshness = Bool[]
    for k in 0:3
        ctx = TickContext(5.0 * k, 5.0, t -> [0.0]; rng = rng)
        reading, states = measure(sensor, states, model, x0, ctx, NamedTuple())
        @test reading isa SensorReading
        @test haskey(reading, :G_t)              # held values always present
        @test isfinite(reading[:G_t])
        push!(freshness, has_fresh(reading))
    end

    @test freshness == [true, false, false, true]
end

@testset "5. actuator" begin
    model = baked_hovorka(PATIENT_PARAMS)
    actuator = ActuatorModel(model, [ChannelActuatorConfig(:U_i)])
    @test :U_i in channel_names(actuator)
end

@testset "6. estimator steps" begin
    model = baked_hovorka(PATIENT_PARAMS)
    names = state_names(model)
    n = length(names)
    x0 = [n_ === :Q1 ? 100.0 : n_ === :I_t ? 5.0 : 0.0 for n_ in names]

    sensor = SensorModel(model, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    # SCALED, not isotropic — see the block comment in testset 8.
    est = UKFConfig(model, sensor,
                    scaled_covariance(model, 0.01),
                    reshape([0.01], 1, 1))
    est_state = UKFState(copy(x0), scaled_covariance(model, 0.1))

    rng = MersenneTwister(2)
    sensor_states = Dict(sym => SensorState(-Inf, 0.0, nothing) for sym in sensed_names(sensor))
    ctx = TickContext(0.0, 5.0, t -> [0.0]; rng = rng)
    reading, _ = measure(sensor, sensor_states, model, x0, ctx, NamedTuple())

    x̂, new_state = step_estimator(est, est_state, Dict(:U_i => 0.0), reading, ctx)
    @test length(x̂) == n
    @test all(isfinite, x̂)

    # Predict-only path: an empty reading must not run a correction.
    stale = SensorReading(Dict(:G_t => reading[:G_t]), Symbol[])
    @test !has_fresh(stale)
    x̂2, _ = step_estimator(est, new_state, Dict(:U_i => 0.0), stale, ctx)
    @test all(isfinite, x̂2)
end

@testset "7. validation layer" begin
    model = baked_hovorka(PATIENT_PARAMS)
    n = length(state_names(model))
    @test_throws ValidationError validate_state_vector(fill(1.0, n - 1), model)
    @test_throws ValidationError validate_timestep(0.0)
    @test_throws ValidationError validate_insulin_rate(-0.1)
    @test_throws ValidationError validate_insulin_rate(1000.0)
    @test_throws ValidationError validate_horizon(0)
    @test validate_timestep(5.0) == 5.0
end

@testset "8. full simulate (30 min)" begin
    model = baked_hovorka(PATIENT_PARAMS)
    names = state_names(model)
    n = length(names)
    defaults = Dict(:Q1 => 100.0, :Q2 => 100.0, :x1 => 0.0, :x2 => 0.0, :x3 => 0.0,
                    :s1 => 0.0, :s2 => 0.0, :I_t => 5.0, :G1 => 0.0, :G2 => 0.0)
    x0 = [defaults[s] for s in names]

    patient   = Patient(:smoke, PATIENT_PARAMS, x0, :synthetic)
    sensor    = SensorModel(model, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    actuator  = ActuatorModel(model, [ChannelActuatorConfig(:U_i)])

    # ── P₀ AND Q ARE SCALED PER STATE, NOT ISOTROPIC ────────────────────
    # This used to be `Matrix(1.0*I, n, n)` / `Matrix(0.01*I, n, n)`, and that
    # made this testset fail with `PosDefException` from the UKF's Cholesky.
    #
    # These states span five orders of magnitude — Q1 ~ 1e2 mmol, x1 ~ 1e-3
    # min⁻¹ — so an isotropic P₀ asserts wildly different relative uncertainty
    # for each. The UKF turns P into state vectors it actually evaluates the
    # model at: with α=1, κ=0, n=10 the sigma points are x̂ ± chol(10·P), i.e.
    # ±3.1623 ABSOLUTE in every coordinate. For x1 that is ~3000x
    # physiological and NEGATIVE, which flips `-(F01c/(VG·G_t) + x1)·Q1` from
    # glucose removal to glucose production proportional to Q1. Measured: that
    # one sigma point sends Q1 from 100 to 4.29e8 over a single 5-min tick
    # (a well-behaved point gives 129.85). P_pred sums OUTER PRODUCTS, so the
    # deviation enters squared, the covariance stops being positive definite,
    # and the next Cholesky throws — inside step_estimator, naming nothing
    # that points back to the covariance.
    #
    # Scaling fixes it: the same sigma point lands at x1 = -3.18e-4 and
    # propagates to Q1 = 130.007. The fractions (10% initial belief, 1%
    # process noise) are a deliberate choice, not tuned against data.
    # Scales live in HOVORKA_STATE_SCALES; the architectural home for them is
    # ModelSpec, which does not carry per-state metadata yet.
    est       = UKFConfig(model, sensor,
                          scaled_covariance(model, 0.01),
                          reshape([0.01], 1, 1))
    est_state = UKFState(copy(x0),
                         scaled_covariance(model, 0.1))
    ctrl      = NMPCController(model, 3, 5.0, 6.0)     # short horizon: this is a smoke test
    ctrl_state = NMPCState(ctrl.horizon)
    # P1.5: scenario canonicalization — no literal DisturbanceProfile
    sc = scenario(:single_meal)
    res = resolve(sc, model)
    profile = res.profile

    trace = simulate(model, ctrl, ctrl_state, sensor, actuator, est, est_state,
                     patient, profile, (0.0, 30.0), 5.0;
                     rng = MersenneTwister(20260731), label = "smoke")

    @test trace isa SimulationTrace
    @test length(trace.t) == 7                        # 0,5,...,30
    # C2: u_commanded must survive into the trace, otherwise saturation and
    # windup are undiagnosable after a run.
    @test trace.u_commanded !== nothing
    @test haskey(trace.u_commanded, :U_i)
    @test length(trace.u_commanded[:U_i]) == 7
    @test all(isfinite, trace.u_commanded[:U_i])
    @test all(>=(0.0), trace.u_commanded[:U_i])

    @test haskey(trace.y, :G_t)
    @test length(trace.y[:G_t]) == 7
    @test all(isfinite, trace.y[:G_t])
    @test all(g -> g > 0, trace.y[:G_t])
end

@testset "9. naive APID smoke (estimator === nothing, uses y)" begin
    # P0.3: simulate(model, apid, nothing, sensor, actuator, ...) runs naive
    # Single-channel scalar u only — step_control returns Float64
    model = baked_hovorka(PATIENT_PARAMS)
    names = state_names(model)
    defaults = Dict(:Q1 => 100.0, :Q2 => 100.0, :x1 => 0.0, :x2 => 0.0, :x3 => 0.0,
                    :s1 => 0.0, :s2 => 0.0, :I_t => 5.0, :G1 => 0.0, :G2 => 0.0)
    x0 = [defaults[s] for s in names]
    patient = Patient(:smoke_naive, PATIENT_PARAMS, x0, :synthetic)
    sensor = SensorModel(model, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    actuator = ActuatorModel(model, [ChannelActuatorConfig(:U_i)])
    ctrl = APIDController(model, 6.0, 5.0)
    ctrl_state = APIDState()
    sc2 = scenario(:single_meal)
    res2 = resolve(sc2, model)
    profile = res2.profile

    trace = simulate(model, ctrl, ctrl_state, sensor, actuator, nothing, nothing,
                     patient, profile, (0.0, 30.0), 5.0;
                     rng = MersenneTwister(20260731), label = "smoke-naive")

    @test trace isa SimulationTrace
    @test trace.x̂ === nothing
    @test trace.P === nothing
    @test length(trace.t) == size(trace.x, 2)
    @test length(trace.t) == 7
    @test all(isfinite, trace.t)
    @test all(isfinite, trace.x)
    @test haskey(trace.y, :G_t)
    @test all(isfinite, trace.y[:G_t])
    @test haskey(trace.u_commanded, :U_i)
    @test all(isfinite, trace.u_commanded[:U_i])
    # No MethodError on dispatch — paired vs naive is explicit
    # Naive with non-APID controller must throw ArgumentError, not MethodError
    nmpc = NMPCController(model, 3, 5.0, 6.0)
    nmpc_state = NMPCState(nmpc.horizon)
    @test_throws ArgumentError simulate(model, nmpc, nmpc_state, sensor, actuator, nothing, nothing,
                                        patient, profile, (0.0, 30.0), 5.0;
                                        rng = MersenneTwister(1))
    # step_control naive vs paired dispatches both exist and are distinct
    rng2 = MersenneTwister(1)
    sensor_states = initial_sensor_states(sensor)
    ctx = TickContext(0.0, 5.0, t -> 0.0; rng = rng2)
    reading, _ = measure(sensor, sensor_states, model, x0, ctx, NamedTuple())
    u_naive, _ = step_control(ctrl, APIDState(), nothing, x0, zeros(length(x0)), reading, ctx)
    @test isa(u_naive, Real)
    # Paired dispatch uses x̂, not y
    est = UKFConfig(model, sensor, scaled_covariance(model, 0.01), reshape([0.01], 1, 1))
    x̂ = copy(x0)
    u_paired, _ = step_control(ctrl, APIDState(), est, x0, x̂, reading, ctx)
    @test isa(u_paired, Real)
end

@testset "10. determinism: same (model, seed, StandardScenario) -> bit-identical" begin
    model = baked_hovorka(PATIENT_PARAMS)
    sc = scenario(:single_meal)
    resolved = resolve(sc, model)
    # Determinism must hold for adaptive APID as well — adaptation is the point.
    # Gains evolve deterministically from the same sensor noise sequence.
    for law in (NoAdaptation(), MITRuleAdaptation())
        ctrl = APIDController(model, 0.05, 1e-4, 0.5, resolved.target, resolved.dt;
                              adapt_rate = law isa MITRuleAdaptation ? 0.01 : 0.0, law = law)
        # Use same APID for both runs to isolate backbone determinism
        for estimator_mode in (:paired, :naive)
        sensor = SensorModel(model, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
        actuator = ActuatorModel(model, [ChannelActuatorConfig(:U_i)])
        patient = Patient(:det, PATIENT_PARAMS, resolved.x0, :synthetic)
        if estimator_mode === :paired
            est = UKFConfig(model, sensor, scaled_covariance(model, 0.01), reshape([0.01], 1, 1))
            run = (seed) -> begin
                est_state = UKFState(copy(resolved.x0), scaled_covariance(model, 0.1))
                cstate = APIDState()
                simulate(model, ctrl, cstate, sensor, actuator, est, est_state,
                         patient, resolved.profile, resolved.tspan, resolved.dt;
                         rng = MersenneTwister(seed), label = "det")
            end
        else
            run = (seed) -> simulate(model, ctrl, APIDState(), sensor, actuator, nothing, nothing,
                                     patient, resolved.profile, resolved.tspan, resolved.dt;
                                     rng = MersenneTwister(seed), label = "det-naive")
        end
        t1 = run(20260807)
        t2 = run(20260807)
        @test t1.t == t2.t
        @test t1.y == t2.y
        @test t1.x == t2.x
        @test t1.u_actual == t2.u_actual
        # Different seed should differ (probabilistic check, not bit-identical requirement)
        t3 = run(20260808)
        @test t1.y != t3.y || t1.x != t3.x
        end
    end
end

# test/test_tuning.jl — autotuning and metric vocabulary.

using Test
using InsulinGlucoseControl
using LinearAlgebra
using Random

const TU_M = baked_hovorka((BW = 70.0,))
const TU_NAMES = state_names(TU_M)
const TU_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                    :s1=>0.0,:s2=>0.0,:I_t=>5.0,:G1=>0.0,:G2=>0.0)[s] for s in TU_NAMES]
tu_sensor() = SensorModel(TU_M, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
tu_actuator() = ActuatorModel(TU_M, [ChannelActuatorConfig(:U_i)])
tu_patient() = Patient(:tune, (BW = 70.0,), TU_X0, :synthetic)
tu_profile() = scenario(:single_meal).profile

@testset "metric vocabulary" begin
    v = available_metrics(TU_M)
    @test !isempty(v)
    # The vocabulary must span consensus, variability and control-error
    # families — a tuner restricted to time-in-range cannot see the
    # difference between controllers when TIR saturates.
    for k in (:TIR, :out_of_range, :iae, :itae, :total_insulin, :mage, :lbgi, :hbgi)
        @test k in v
    end
    @test issorted(v)

    @testset "numeric_metrics drops context and non-finite entries" begin
        rep = Dict{Symbol,Any}(:units => :mmoll, :band => (3.9, 10.0),
                                :TIR => 0.5, :rise_time => Inf, :iae => 12.0)
        m = numeric_metrics(rep)
        @test m == Dict(:TIR => 0.5, :iae => 12.0)
        # Inf is dropped rather than passed on: one Inf flattens the whole
        # search surface for a gradient-free optimizer.
        @test !haskey(m, :rise_time)
        @test !haskey(m, :units)
    end

    @testset "trace_metrics resolves units from the model" begin
        mk(m, g) = SimulationTrace(collect(0.0:5.0:(5.0*(length(g)-1))),
                                    Dict(:G_t => collect(g)), nothing, nothing,
                                    nothing, nothing, nothing, "t", :sim, m)
        # 6.0 is in range for mmol/L and profoundly hypo for mg/dL. The same
        # number must score differently against the two models, or the unit
        # metadata is not being used.
        mmol = trace_metrics(mk(baked_hovorka((BW=70.0,)), fill(6.0, 12)))
        mgdl = trace_metrics(mk(baked_uva_padova(), fill(6.0, 12)))
        @test mmol[:TIR] == 1.0
        @test mgdl[:TIR] == 0.0
        @test mgdl[:TBR] == 1.0
    end
end

@testset "BatchRun default covariance" begin
    # REGRESSION: this defaulted to Matrix(1.0*I, n, n).
    est = UKFConfig(TU_M, tu_sensor(), scaled_covariance(TU_M, 0.01), reshape([0.01],1,1))
    run = BatchRun(tu_patient(), tu_profile(), NMPCController(TU_M, 4, 5.0, 6.0),
                   est, UInt32(1), "r")
    P = run.estimator_state.P
    @test !isapprox(P, Matrix(1.0I, length(TU_NAMES), length(TU_NAMES)))
    @test isapprox(P, scaled_covariance(TU_M, 0.1))

    # And a batch run must actually SUCCEED, not come back as an error.
    res = run_batch(TU_M, tu_sensor(), tu_actuator(), [run], (0.0, 30.0), 5.0;
                    on_error = :collect)
    @test all(r -> r isa SimulationTrace, res)
end

@testset "autotune" begin
    build(p) = (NMPCController(TU_M, 3, 5.0, 6.0; Q_cost = abs(p[1]), R_cost = abs(p[2])),
                UKFConfig(TU_M, tu_sensor(), scaled_covariance(TU_M, 0.01), reshape([0.01],1,1)))
    w = Dict(:out_of_range => 10.0, :iae => 1e-4)

    common = (model = TU_M, sensor = tu_sensor(), actuator = tu_actuator(),
              patient = tu_patient(), profile = tu_profile())

    @testset "rejects an unknown metric name" begin
        # A weight on a name nothing computes contributes silently zero, so
        # the objective would look like it was working.
        @test_throws ArgumentError autotune(; common..., build = build, x0 = [1.0, 0.01],
                                             weights = Dict(:not_a_metric => 1.0), n_runs = 1)
        @test_throws ArgumentError autotune(; common..., build = build, x0 = [1.0, 0.01],
                                             weights = Dict{Symbol,Float64}(), n_runs = 1)
    end

    @testset "rejects an unknown method and a non-simulator plant" begin
        @test_throws ArgumentError autotune(; common..., build = build, x0 = [1.0, 0.01],
                                             weights = w, n_runs = 1, method = :nope)
        bad = merge(common, (model = baked_bergman(),))
        @test_throws ArgumentError autotune(; bad..., build = build, x0 = [1.0, 0.01],
                                             weights = w, n_runs = 1)
    end

    @testset "produces a real score, not the failure penalty" begin
        res = autotune(; common..., build = build, x0 = [1.0, 0.01], weights = w,
                        n_runs = 1, method = :nelder_mead, tspan = (0.0, 60.0),
                        lower = [1e-3, 1e-6], upper = [1e3, 1.0], iterations = 4)
        @test res isa TuningResult
        @test length(res.params) == 2
        @test isfinite(res.score)
        # 1e6 is `failure_penalty`; anything at or above it means every run
        # errored and the "tuning" is meaningless.
        @test res.score < 1e5
        @test res.method === :nelder_mead
    end

    @testset "scenarios share fixed seeds across evaluations" begin
        # Common random numbers: two calls with the same rng must produce
        # identical seeds, or every candidate is scored on different noise.
        a = tuning_scenarios(tu_patient(), 3; profile = tu_profile(), rng = MersenneTwister(1))
        b = tuning_scenarios(tu_patient(), 3; profile = tu_profile(), rng = MersenneTwister(1))
        @test [s.seed for s in a] == [s.seed for s in b]
        @test length(unique([s.seed for s in a])) == 3
        @test_throws ArgumentError tuning_scenarios(tu_patient(), 0; profile = tu_profile())
    end

    @testset "stage costs sweep as a categorical, sorted best-first" begin
        # Deliberately an OUTER loop rather than a coordinate in x0: every
        # method in TUNING_METHODS assumes a continuous domain, and encoding
        # a category as a rounded coordinate creates plateaus that strand a
        # simplex method inside one category.
        build2(p, sc) = (NMPCController(TU_M, 3, 5.0, 6.0; stage_cost = sc),
                         UKFConfig(TU_M, tu_sensor(), scaled_covariance(TU_M, 0.01),
                                    reshape([0.01],1,1)))
        costs = [QuadraticTracking(6.0, 1.0, 0.01), QuadraticTracking(6.0, 5.0, 0.001)]
        rs = autotune(; common..., build = build2, x0 = [1.0], weights = w, n_runs = 1,
                       stage_costs = costs, tspan = (0.0, 60.0), iterations = 2)
        @test rs isa Vector
        @test length(rs) == length(costs)
        @test issorted([r.score for r in rs])
        @test all(r -> r.score < 1e5, rs)
    end
end

@testset "every controller and estimator is batch-runnable" begin
    # REGRESSION: LinearMPCController and DualController were added without
    # an `initial_state` method, so both were silently unusable from
    # run_batch / evaluate_config / autotune. The failure surfaced as a
    # MethodError deep inside the tuner, pointing at nothing.
    #
    # This asserts the coupling directly, so the next controller added
    # without registering fails HERE with an obvious message.
    m = TU_M
    lin = build_linearization(m; points = [OperatingPoint(:mid, TU_X0)], dt = 5.0)
    lib = random_waveform_library(m; n_waveforms = 2, len = 2, rng = MersenneTwister(1),
                                   informs_per_waveform = 1)
    iv = InformationValue(m, Dict(s => 1.0 for s in TU_NAMES))
    inner = NMPCController(m, 3, 5.0, 6.0)

    controllers = Any[
        NMPCController(m, 3, 5.0, 6.0),
        TubeMPCController(m, 3, 5.0, 6.0),
        SMPCController(m, 3, 5.0, 6.0),
        APIDController(m, 0.05, 1e-4, 0.5, 6.0, 5.0),
        LinearMPCController(lin, 3, 5.0, 6.0),
        DualController(inner, m, lib, iv),
    ]
    for c in controllers
        @test InsulinGlucoseControl.initial_state(c) !== nothing
    end

    sensor = tu_sensor()
    Q = scaled_covariance(m, 0.01); R = reshape([0.01], 1, 1)
    ests = Any[UKFConfig(m, sensor, Q, R), EKFConfig(m, sensor, Q, R),
               KalmanConfig(lin, sensor, Q, R)]
    for e in ests
        st = InsulinGlucoseControl.initial_state(e, copy(TU_X0), scaled_covariance(m, 0.1))
        @test belief_mean(st) ≈ TU_X0
    end
end

@testset "estimator metrics" begin
    m = TU_M
    sensor = tu_sensor()
    est = UKFConfig(m, sensor, scaled_covariance(m, 0.01), reshape([0.01],1,1))
    tr = simulate(m, NMPCController(m, 3, 5.0, 6.0), NMPCState(3), sensor, tu_actuator(),
                  est, UKFState(copy(TU_X0), scaled_covariance(m, 0.1)),
                  tu_patient(), tu_profile(), (0.0, 120.0), 5.0;
                  rng = MersenneTwister(3), label = "est")

    @testset "errors are per-state and scaled" begin
        e = state_errors(tr)
        @test size(e) == size(tr.x)
        r = state_rmse(tr)
        @test Set(keys(r)) == Set(state_names(m))
        @test all(>=(0), values(r))
        # SCALING is what makes an aggregate meaningful: unscaled, Q1 (~1e2)
        # would swamp x1 (~1e-3) and the norm would report on Q1 alone.
        raw = state_rmse(tr; scaled = false)
        @test raw[:Q1] != r[:Q1]
    end

    @testset "bias is distinct from RMSE" begin
        # A noisy-but-unbiased filter and a systematically-wrong one differ
        # here and only here; RMSE cannot separate them.
        b = state_bias(tr)
        r = state_rmse(tr)
        @test Set(keys(b)) == Set(keys(r))
        @test all(abs(b[k]) <= r[k] + 1e-9 for k in keys(b))   # |mean| <= rms
    end

    @testset "convergence requires the error to STAY below tolerance" begin
        # A filter crossing the threshold on its way past has not converged;
        # the hold requirement is what encodes that.
        @test convergence_time(tr; tol = 1e6, hold = 1) == 0.0
        @test convergence_time(tr; tol = -1.0) == Inf
        @test isfinite(convergence_time(tr; tol = 1e6, hold = 3))
    end

    @testset "report carries context and states what it cannot compute" begin
        rep = estimator_report(tr)
        @test rep[:n_states] == length(state_names(m))
        @test rep[:scaled] === true
        @test haskey(rep, :rmse_by_state) && haskey(rep, :bias_by_state)
        @test rep[:worst_state] in state_names(m)
        # NEES is now available: the trace records a covariance series when
        # the estimator carries one. This assertion used to be the opposite,
        # documenting the gap; it is kept inverted rather than deleted so the
        # capability is pinned.
        @test rep[:nees_available] === true
        @test haskey(rep, :nees_mean) && isfinite(rep[:nees_mean])
        # E[NEES] = n for a consistent filter, so the ratio is the reading.
        @test rep[:nees_ratio] > 0
    end

    @testset "undefined for real data, and says why" begin
        nogt = SimulationTrace(tr.t, tr.y, nothing, tr.x̂, nothing, nothing, nothing,
                                "real", :ohiot1dm, m)
        @test_throws ArgumentError state_rmse(nogt)
        @test_throws ArgumentError estimator_report(nogt)
    end
end

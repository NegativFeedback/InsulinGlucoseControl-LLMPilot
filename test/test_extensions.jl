# test/test_extensions.jl — four additive capabilities (2026-08-03): covariance/NEES, FIM reward, L-BFGS-B, model-consistency.

using Test
using InsulinGlucoseControl
using LinearAlgebra
using Random

const EX_M = baked_hovorka((BW = 70.0,))
const EX_NAMES = state_names(EX_M)
const EX_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                    :s1=>0.0,:s2=>0.0,:I_t=>5.0,:G1=>0.0,:G2=>0.0)[s] for s in EX_NAMES]
ex_sensor() = SensorModel(EX_M, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
ex_lin() = build_linearization(EX_M; points = [OperatingPoint(:mid, EX_X0)], dt = 5.0)

@testset "1. covariance in the trace" begin
    Q = scaled_covariance(EX_M, 0.01); R = reshape([0.01], 1, 1)

    @testset "belief_covariance is nullable, not required" begin
        # MHE/FIE carry no covariance.
        @test belief_covariance(UKFState(copy(EX_X0), scaled_covariance(EX_M, 0.1))) !== nothing
        @test belief_covariance(MHEState(copy(EX_X0))) === nothing
        @test belief_covariance(FIEState(copy(EX_X0))) === nothing
    end

    @testset "recorded when available, absent when not" begin
        run(est, st) = simulate(EX_M, NMPCController(EX_M, 3, 5.0, 6.0), NMPCState(3),
                                ex_sensor(), ActuatorModel(EX_M, [ChannelActuatorConfig(:U_i)]),
                                est, st, Patient(:e, (BW=70.0,), EX_X0, :synthetic),
                                scenario(:single_meal).profile, (0.0, 60.0), 5.0;
                                rng = MersenneTwister(5), label = "e")
        tr = run(UKFConfig(EX_M, ex_sensor(), Q, R),
                 UKFState(copy(EX_X0), scaled_covariance(EX_M, 0.1)))
        @test tr.P !== nothing
        @test length(tr.P) >= 1
        @test all(P -> size(P) == (length(EX_NAMES), length(EX_NAMES)), tr.P)

        trm = run(MHEConfig(EX_M, ex_sensor(), Q, R, 5), MHEState(copy(EX_X0)))
        @test trm.P === nothing
        @test estimator_report(trm)[:nees_available] === false
    end

    @testset "NEES reads consistency, and old constructors still work" begin
        tr = simulate(EX_M, NMPCController(EX_M, 3, 5.0, 6.0), NMPCState(3), ex_sensor(),
                      ActuatorModel(EX_M, [ChannelActuatorConfig(:U_i)]),
                      UKFConfig(EX_M, ex_sensor(), Q, R),
                      UKFState(copy(EX_X0), scaled_covariance(EX_M, 0.1)),
                      Patient(:e, (BW=70.0,), EX_X0, :synthetic),
                      scenario(:single_meal).profile, (0.0, 60.0), 5.0;
                      rng = MersenneTwister(5), label = "e")
        v = nees(tr)
        @test v !== nothing && all(x -> isfinite(x) || isnan(x), v)
        @test estimator_report(tr)[:nees_ratio] > 0

        # BACKWARD COMPATIBILITY: the 9- and 10-argument constructors still
        # build a trace, leaving P nothing. Adding the field must not have
        # broken every existing call site.
        t9 = SimulationTrace([0.0,5.0], Dict(:G_t=>[6.0,6.0]), nothing, nothing,
                              nothing, nothing, nothing, "t", :synthetic)
        @test t9.P === nothing && t9.model === nothing
        t10 = SimulationTrace([0.0,5.0], Dict(:G_t=>[6.0,6.0]), nothing, nothing,
                               nothing, nothing, nothing, "t", :synthetic, EX_M)
        @test t10.P === nothing && t10.model === EX_M
        @test nees(t10) === nothing
    end
end

@testset "2. FIM alongside value-of-information" begin
    lib = random_waveform_library(EX_M; n_waveforms = 4, len = 4, rng = MersenneTwister(3),
                                   scales = (1,2,4), base_amplitude = 2.0,
                                   informs_per_waveform = 2)
    iv = InformationValue(EX_M, Dict(s => 1.0 for s in EX_NAMES))
    age = fill(20.0, length(EX_NAMES))

    @testset "both rewards select, and VoI is unchanged" begin
        w1, _, _, r1, _ = select_probe(EX_M, lib, iv, age, EX_X0, 5.0, [0.0], 0.0, 5.0)
        @test r1 > 0                       # staleness drives VoI
        fr = FisherInformationReward([:S_IT, :ka1])
        w2, _, _, r2, _ = select_probe(EX_M, lib, fr, age, EX_X0, 5.0, [0.0], 0.0, 5.0)
        @test isfinite(r2)
        # An InformationValue is accepted directly and wrapped, so every
        # existing call site keeps working.
        @test ValueOfInformationReward(iv) isa AbstractProbeReward
        @test DualController(NMPCController(EX_M,3,5.0,6.0), EX_M, lib, iv).reward isa
              ValueOfInformationReward
        @test DualController(NMPCController(EX_M,3,5.0,6.0), EX_M, lib, fr).reward isa
              FisherInformationReward
    end

    @testset "FIM machinery is well-formed" begin
        pidx = [findfirst(==(s), EX_M.params) for s in (:S_IT, :ka1)]
        H = zeros(1, length(EX_NAMES)); H[1, findfirst(==(:Q1), EX_NAMES)] = 1.0
        Rinv = Matrix(1.0I, 1, 1)
        S = sensitivity_rollout(EX_M, EX_X0, fill(10.0, 6), [0.0], 0.0, 5.0, pidx)
        @test size(S) == (length(EX_NAMES), 2)
        F = fisher_information(EX_M, EX_X0, fill(10.0, 6), [0.0], 0.0, 5.0, pidx, H, Rinv)
        @test size(F) == (2, 2)
        @test issymmetric(F)
        # The ridge is what keeps a singular FIM from collapsing every
        # uninformative probe to -Inf and flattening the comparison.
        @test isfinite(d_optimality(zeros(2,2)))
        @test isfinite(a_optimality(zeros(2,2)))
    end

    @testset "FIM rejects an empty or unknown parameter set" begin
        @test_throws ArgumentError FisherInformationReward(Symbol[])
        @test_throws ArgumentError FisherInformationReward([:S_IT]; criterion = :nope)
    end
end

@testset "3. L-BFGS-B alongside Fminbox" begin
    @testset "reaches a bound that Fminbox only approaches" begin
        # THE reason for the change: the insulin optimum is frequently exactly
        # on a bound (u = 0 is "suspend delivery"), and an interior-point
        # method structurally cannot return one.
        cost(u) = sum(abs2, u)
        r_lb = InsulinGlucoseControl.solve_box_mpc(cost, [5.0,5.0,5.0], 100.0, 50;
                                                    solver = :lbfgsb)
        r_fb = InsulinGlucoseControl.solve_box_mpc(cost, [5.0,5.0,5.0], 100.0, 50;
                                                    solver = :fminbox)
        @test all(iszero, r_lb)
        @test !all(iszero, r_fb)
        @test all(r_fb .> 0)          # strictly interior, as a barrier must be
    end

    @testset "both remain selectable and bounds are respected" begin
        @test Set(MPC_SOLVERS) == Set((:lbfgsb, :fminbox))
        @test NMPCController(EX_M, 3, 5.0, 6.0).solver === :lbfgsb
        @test NMPCController(EX_M, 3, 5.0, 6.0; solver = :fminbox).solver === :fminbox
        @test_throws ArgumentError InsulinGlucoseControl.solve_box_mpc(
            sum, [1.0], 10.0, 5; solver = :nope)
        # REGRESSION: Fminbox returned 10.000058 against u_max = 10.0 — its
        # own box was never enforced on the returned minimizer. u_max is a
        # hard actuator limit, so an infeasible return means the cost was
        # optimized for an action that cannot be delivered.
        for s in MPC_SOLVERS
            r = InsulinGlucoseControl.solve_box_mpc(u -> sum(abs2, u .- 200.0),
                                                     [5.0], 10.0, 30; solver = s)
            @test all(0.0 .<= r .<= 10.0)
        end
    end
end

@testset "4. optional model-consistency enforcement" begin
    Q = scaled_covariance(EX_M, 0.01); R = reshape([0.01], 1, 1)
    ctrl = NMPCController(EX_M, 3, 5.0, 6.0)
    ukf  = UKFConfig(EX_M, ex_sensor(), Q, R)
    kf   = KalmanConfig(ex_lin(), ex_sensor(), Q, R)

    @testset "off by default — a mismatch is normal for dual control" begin
        @test check_model_consistency(EX_M, ctrl, kf) === nothing
        @test check_model_consistency(EX_M, ctrl, kf, :off) === nothing
    end

    @testset "matching pair passes under :error" begin
        @test check_model_consistency(EX_M, ctrl, ukf, :error) === nothing
    end

    @testset "a different REPRESENTATION is flagged" begin
        # NMPC (nonlinear) + KF (a linearization of the same plant) is what
        # made that sweep row a confounded comparison: the filter AND its
        # model changed. Resolving the linearization to its source would call
        # this consistent and defeat the check.
        @test_throws ArgumentError check_model_consistency(EX_M, ctrl, kf, :error)
        @test_throws ArgumentError check_model_consistency(EX_M, ctrl, kf, :nope)
    end

    @testset "simulate accepts the policy and defaults to off" begin
        common = (ex_sensor(), ActuatorModel(EX_M, [ChannelActuatorConfig(:U_i)]),
                  kf, KalmanState(copy(EX_X0), scaled_covariance(EX_M, 0.1)),
                  Patient(:e, (BW=70.0,), EX_X0, :synthetic),
                  scenario(:single_meal).profile, (0.0, 30.0), 5.0)
        tr = simulate(EX_M, ctrl, NMPCState(3), common...; rng = MersenneTwister(1),
                      label = "off")
        @test tr isa SimulationTrace
        @test_throws ArgumentError simulate(EX_M, ctrl, NMPCState(3), common...;
                                             rng = MersenneTwister(1), label = "strict",
                                             model_consistency = :error)
    end
end

@testset "5. EKF conditioning and APID adaptation" begin
    @testset "EKF regularizes its innovation covariance like the others" begin
        # REGRESSION: the EKF was the only filter inverting S = H*P*H' + R
        # bare. It works while R is well-conditioned; a nearly unobservable
        # direction makes S ill-conditioned and the solve returns a huge gain
        # rather than failing loudly — the quiet form of the PosDefException
        # the UKF and KF are guarded against.
        Q = scaled_covariance(EX_M, 0.01); R = reshape([0.01], 1, 1)
        e = EKFConfig(EX_M, ex_sensor(), Q, R)
        @test e.jitter > 0
        @test e.jitter == UKFConfig(EX_M, ex_sensor(), Q, R).jitter
        @test EKFConfig(EX_M, ex_sensor(), Q, R; jitter = 1e-6).jitter == 1e-6
    end

    @testset "APID adaptation is pluggable and defaults to none" begin
        # `adapt_rate` used to be stored and ignored, so the "A" named
        # nothing. NoAdaptation reproduces that exactly, so prior results
        # stand.
        c = APIDController(EX_M, 0.05, 1e-4, 0.5, 6.0, 5.0)
        @test c.law isa NoAdaptation
        st = APIDState()
        @test InsulinGlucoseControl.adapt_gains(NoAdaptation(), (1.0,2.0,3.0,0.5),
                                                 st, 5.0, 5.0, 100.0) == (1.0, 2.0, 3.0)
    end

    @testset "MIT rule moves gains and is bounded" begin
        # The MIT rule has no stability guarantee and grows monotonically
        # while the error keeps a sign — which for an unresolved post-meal
        # excursion is the whole run. Bounds are not optional.
        st = APIDState()
        mit = MITRuleAdaptation(; kp_bounds = (0.0, 1.0))
        @test InsulinGlucoseControl.adapt_gains(mit, (0.5,0.0,0.0,0.01), st,
                                                 5.0, 5.0, 100.0)[1] > 0.5
        @test InsulinGlucoseControl.adapt_gains(mit, (0.99,0.0,0.0,10.0), st,
                                                 50.0, 5.0, 100.0)[1] <= 1.0
        # zero adapt_rate is a no-op even under an adaptive law
        @test InsulinGlucoseControl.adapt_gains(mit, (0.5,0.1,0.2,0.0), st,
                                                 5.0, 5.0, 100.0) == (0.5, 0.1, 0.2)
    end

    @testset "unimplemented laws refuse and say what they need" begin
        st = APIDState()
        for T in (LyapunovAdaptation, ZoneGainScheduling, ExtremumSeekingAdaptation)
            @test_throws ArgumentError InsulinGlucoseControl.adapt_gains(
                T(), (1.0,1.0,1.0,1.0), st, 1.0, 1.0, 1.0)
        end
    end

    @testset "an adaptive APID still runs closed loop" begin
        c = APIDController(EX_M, 0.05, 1e-4, 0.5, 6.0, 5.0;
                            adapt_rate = 1e-5, law = MITRuleAdaptation(; kp_bounds = (0.0, 1.0)))
        tr = simulate(EX_M, c, APIDState(), ex_sensor(),
                      ActuatorModel(EX_M, [ChannelActuatorConfig(:U_i)]),
                      UKFConfig(EX_M, ex_sensor(), scaled_covariance(EX_M, 0.01),
                                 reshape([0.01],1,1)),
                      UKFState(copy(EX_X0), scaled_covariance(EX_M, 0.1)),
                      Patient(:a, (BW=70.0,), EX_X0, :synthetic),
                      scenario(:single_meal).profile, (0.0, 120.0), 5.0;
                      rng = MersenneTwister(6), label = "adaptive")
        @test all(isfinite, tr.y[:G_t])
        @test all(0.0 .<= tr.u_actual[:U_i] .<= 100.0)
    end
end

@testset "full-state estimator objective composes per model and estimator" begin
    # The weighting must NEVER depend on how many states a model has or
    # what order they are in: it is keyed by state NAME. Asserted across
    # two models with different state sets so a positional implementation
    # cannot pass.
    hov = baked_hovorka()
    ber = baked_bergman()
    @test Set(keys(state_importance(hov))) == Set(state_names(hov))
    @test Set(keys(state_importance(ber))) == Set(state_names(ber))
    @test length(state_importance(hov)) != length(state_importance(ber))
    @test all(==(1.0), values(state_importance(hov)))       # uniform default

    # Per-(model, estimator) dispatch falls back to the model's own map.
    @test state_importance(hov, nothing) == state_importance(hov)

    # A subset weighting selects exactly what it names.
    w = state_weights(hov, :Q1 => 3.0, :Q2 => 1.0)
    @test w == Dict(:Q1 => 3.0, :Q2 => 1.0)

    # AN UNKNOWN STATE THROWS rather than weighting 0.0 silently. Without
    # this a typo drops the state you meant to target and the tuner
    # optimises a different objective than the one written — the same
    # silent-zero shape as the `:D_g` meal channel that gave two models no
    # disturbance at all.
    @test_throws ArgumentError state_weights(hov, :not_a_state => 1.0)
    @test_throws ArgumentError state_weights(hov)   # selects nothing

    # A weighting written for one model must not silently apply to another
    # whose states differ.
    @test_throws ArgumentError state_weights(ber, :Q1 => 1.0)

    # Both full-state objectives are in the tuner's vocabulary. They were
    # computed and reachable via the `est_` prefix loop but ABSENT here,
    # so `autotune` rejected them as unknown metrics — registered but not
    # wired. A metric is only usable when it is in both places.
    voc = available_metrics(hov; include_estimator = true)
    @test :est_weighted_state_rmse in voc
    @test :est_worst_state_rmse in voc
end

@testset "meta-tuner rejects a circular outer objective" begin
    # The outer loop scores CONTROL. Weighting an `est_` metric there would
    # reward whichever state weighting names the states that were already
    # easiest to estimate, and report a strong result that means nothing.
    # Rejected loudly rather than allowed to run for hours and mislead.
    m = baked_hovorka()
    @test_throws ArgumentError InsulinGlucoseControl.meta_tune_state_weights(;
        model = m,
        sensor = SensorModel(m, [StateSensorConfig(:G_t, 5.0)]),
        actuator = ActuatorModel(m, [ChannelActuatorConfig(:U_i)]),
        patient = Patient(:e, (BW = 70.0,), EX_X0, :synthetic),
        profile = DisturbanceProfile(Float64[], Float64[]),
        build = p -> (nothing, nothing), x0 = [1.0],
        control_weights = Dict(:est_weighted_state_rmse => 1.0))

    # A weighting drawn for one model must be sized to THAT model — the
    # search must not assume a state count or ordering anywhere.
    wh = InsulinGlucoseControl.random_state_weights(m, MersenneTwister(1))
    wb = InsulinGlucoseControl.random_state_weights(baked_bergman(), MersenneTwister(1))
    @test Set(keys(wh)) == Set(state_names(m))
    @test Set(keys(wb)) == Set(state_names(baked_bergman()))
    @test length(wh) != length(wb)
    @test isapprox(sum(values(wh)), 1.0; atol = 1e-12)
    @test isapprox(sum(values(wb)), 1.0; atol = 1e-12)
end

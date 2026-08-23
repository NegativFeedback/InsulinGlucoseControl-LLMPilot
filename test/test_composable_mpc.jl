# test/test_composable_mpc.jl — composable MPC (must reproduce hand-written variants; enables new combinations).

using Test
using InsulinGlucoseControl
using LinearAlgebra
using Random

const CM_M  = baked_hovorka((BW = 70.0,))
const CM_NM = state_names(CM_M)
const CM_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                    :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[s] for s in CM_NM]

cm_sensor()  = SensorModel(CM_M, [StateSensorConfig(:G_t, 5.0;
                                   noise_model = GaussianNoise(0.1))])
cm_act()     = ActuatorModel(CM_M, [ChannelActuatorConfig(:U_i)])
cm_est(s)    = UKFConfig(CM_M, s, scaled_covariance(CM_M, 0.01), reshape([0.01],1,1))
cm_ukf()     = UKFState(copy(CM_X0), scaled_covariance(CM_M, 0.1))
cm_patient() = Patient(:cm, (BW = 70.0,), CM_X0, :synthetic)
cm_profile() = scenario(:single_meal).profile

# Run a controller for a fixed span under a fixed seed.
function cm_run(ctrl, cstate; tspan = (0.0, 180.0))
    s = cm_sensor()
    return simulate(CM_M, ctrl, cstate, s, cm_act(), cm_est(s), cm_ukf(),
                    cm_patient(), cm_profile(), tspan, 5.0;
                    rng = MersenneTwister(99), label = "cm")
end

@testset "composable MPC" begin

    @testset "EQUIVALENCE: composed == NMPCController, exactly" begin
        # Same model, horizon, dt, target, stage cost, solver; nominal
        # prediction and no path cost. Any difference means the composition
        # is not faithful and no migration could be trusted.
        h, dt, tgt = 4, 5.0, 6.0
        sc = QuadraticTracking(tgt)
        a = cm_run(NMPCController(CM_M, h, dt, tgt; stage_cost = sc), NMPCState(h))
        b = cm_run(MPCController(CM_M, h, dt, tgt; stage_cost = sc,
                                  prediction = NominalPrediction(),
                                  path_cost  = NoPathCost()), MPCState(h))
        @test a.y[:G_t] == b.y[:G_t]                    # bit-for-bit
        @test a.u_actual[:U_i] == b.u_actual[:U_i]
        @test a.x == b.x
    end

    @testset "EQUIVALENCE: composed == TubeMPCController, exactly" begin
        h, dt, tgt = 4, 5.0, 6.0
        sc = QuadraticTracking(tgt)
        gmin, gmax, margin, w = 3.9, 10.0, 0.5, 10.0
        a = cm_run(TubeMPCController(CM_M, h, dt, tgt; stage_cost = sc,
                                      g_min = gmin, g_max = gmax,
                                      margin = margin, constraint_weight = w),
                    TubeMPCState(h))
        b = cm_run(MPCController(CM_M, h, dt, tgt; stage_cost = sc,
                                  path_cost = TightenedBand(gmin, gmax;
                                                margin = margin, weight = w)),
                    MPCState(h))
        @test a.y[:G_t] == b.y[:G_t]
        @test a.u_actual[:U_i] == b.u_actual[:U_i]
    end

    @testset "path costs compose without touching the stage cost" begin
        # The two are separable: sweeping one must not move the other.
        @test path_cost(NoPathCost(), 6.0, 1) == 0.0
        tb = TightenedBand(3.9, 10.0; margin = 0.5, weight = 2.0)
        @test path_cost(tb, 6.0, 1) == 0.0              # inside the band
        @test path_cost(tb, 4.0, 1) > 0.0               # below lo = 4.4
        @test path_cost(tb, 12.0, 1) > 0.0              # above hi = 9.5
        @test path_cost(tb, 4.4, 1) == 0.0              # exactly on the edge
        # Quadratic, and scaled by weight.
        @test path_cost(tb, 3.4, 1) ≈ 2.0 * 1.0^2
        @test path_cost(TightenedBand(3.9, 10.0; margin = 0.5, weight = 4.0),
                        3.4, 1) ≈ 2 * path_cost(tb, 3.4, 1)
        @test_throws ArgumentError TightenedBand(10.0, 3.9)
        @test_throws ArgumentError TightenedBand(3.9, 10.0; margin = 5.0)
        @test_throws ArgumentError TightenedBand(3.9, 10.0; weight = -1.0)
    end

    @testset "NEW: scenario prediction + tightened band (stochastic tube MPC)" begin
        # Previously inexpressible — it needed a fifth controller type
        # duplicating the same five-step structure a fourth time.
        sampler = (rng, t, d) -> d .* (1 .+ 0.1 .* randn(rng, length(d)))
        c = MPCController(CM_M, 4, 5.0, 6.0;
                           prediction = ScenarioPrediction(5, sampler),
                           path_cost  = TightenedBand(3.9, 10.0; margin = 0.5,
                                                       weight = 10.0))
        tr = cm_run(c, MPCState(4))
        @test all(isfinite, tr.y[:G_t])
        @test all(u -> 0 <= u <= c.u_max, tr.u_actual[:U_i])
        m = metrics_report(tr; target = 6.0)
        @test isfinite(m[:mean_glucose])
    end

    @testset "scenario draws are fixed within a tick" begin
        # If the seed were redrawn per cost evaluation the objective would
        # differ between gradient evaluations and the solve would be
        # comparing different functions. Two identical runs must agree.
        sampler = (rng, t, d) -> d .* (1 .+ 0.1 .* randn(rng, length(d)))
        mk() = MPCController(CM_M, 4, 5.0, 6.0;
                              prediction = ScenarioPrediction(4, sampler))
        @test cm_run(mk(), MPCState(4)).y[:G_t] == cm_run(mk(), MPCState(4)).y[:G_t]
    end

    @testset "prediction strategies return the documented shape" begin
        c = MPCController(CM_M, 3, 5.0, 6.0)
        ctx = TickContext(0.0, 5.0, _ -> [0.0], MersenneTwister(1), ensemble_algorithm(SerialExecution()))
        u = [1.0, 1.0, 1.0]
        nom = predict_trajectories(NominalPrediction(), c, CM_X0, u, ctx)
        @test length(nom) == 1
        @test length(nom[1]) >= length(u)
        sampler = (rng, t, d) -> d
        sc = MPCController(CM_M, 3, 5.0, 6.0;
                            prediction = ScenarioPrediction(7, sampler))
        @test length(predict_trajectories(sc.prediction, sc, CM_X0, u, ctx)) == 7
        # The gain-scheduled path is a declared stub, not a silent fallback.
        @test_throws ArgumentError predict_trajectories(
            ScheduledPrediction(nothing), c, CM_X0, u, ctx)
        @test_throws ArgumentError ScenarioPrediction(0, sampler)
    end

    @testset "construction validation matches the hand-written variants" begin
        @test_throws ArgumentError MPCController(CM_M, 0, 5.0, 6.0)
        @test_throws ArgumentError MPCController(CM_M, 4, 0.0, 6.0)
        @test_throws ArgumentError MPCController(CM_M, 4, 5.0, 6.0; solver = :nope)
        @test MPCController(CM_M, 4, 5.0, 6.0; solver = :fminbox).solver === :fminbox
        @test controller_observable(MPCController(CM_M, 4, 5.0, 6.0)) === :G_t
        # dt mismatch is caught rather than silently predicting off-grid.
        c = MPCController(CM_M, 4, 7.0, 6.0)
        @test_throws ArgumentError cm_run(c, MPCState(4))
    end
end

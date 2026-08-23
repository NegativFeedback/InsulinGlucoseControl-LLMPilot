# test/test_linearization.jl — linearization, gain scheduling, KF, capability metadata.

using Test
using InsulinGlucoseControl
using LinearAlgebra
using Random

const LT_M = baked_hovorka((BW = 70.0,))
const LT_NAMES = state_names(LT_M)
const LT_X0D = Dict(:Q1 => 100.0, :Q2 => 100.0, :x1 => 0.0, :x2 => 0.0, :x3 => 0.0,
                    :s1 => 0.0, :s2 => 0.0, :I_t => 5.0, :G1 => 0.0, :G2 => 0.0)
lt_x0() = [LT_X0D[s] for s in LT_NAMES]
lt_point(label, q1) = OperatingPoint(label, [s === :Q1 ? q1 : LT_X0D[s] for s in LT_NAMES])
const LT_IQ1 = findfirst(==(:Q1), LT_NAMES)

@testset "linearization subtool" begin
    @testset "artifact is built before any run and carries its points" begin
        lin = build_linearization(LT_M; points = [lt_point(:a, 100.0), lt_point(:b, 250.0)], dt = 5.0)
        @test length(lin.points) == 2
        @test [p.label for p in lin.points] == [:a, :b]
        @test size(lin.A[1]) == (length(LT_NAMES), length(LT_NAMES))
        @test size(lin.B[1]) == (length(LT_NAMES), 1)
        @test all(all(isfinite, M) for M in lin.A)
        @test all(all(isfinite, M) for M in lin.Ad)
        # Insulin enters Hovorka only through D(s1), so B is a unit vector.
        @test isapprox(norm(lin.B[1]), 1.0; rtol = 1e-6)
    end

    @testset "points accepts any iterable, not just Vector" begin
        # `map` over a tuple returns a Tuple; demanding Vector{OperatingPoint}
        # rejected the natural call with a TypeError naming the kwarg but not
        # the cause.
        pts = map((100.0, 250.0)) do q1
            lt_point(Symbol("g", round(Int, q1)), q1)
        end
        @test pts isa Tuple
        @test length(build_linearization(LT_M; points = pts, dt = 5.0).points) == 2
    end

    @testset "n_points refuses to invent a spread" begin
        @test length(build_linearization(LT_M; n_points = 1, dt = 5.0).points) == 1
        @test_throws ArgumentError build_linearization(LT_M; n_points = 4, dt = 5.0)
    end

    @testset "linear advance tracks the nonlinear model near its point" begin
        lin = build_linearization(LT_M; points = [lt_point(:mid, 100.0)], dt = 5.0)
        x = lt_x0()
        xn = advance(LT_M, x, [10.0], [0.0], 0.0, 5.0)
        xl = advance(lin,  x, [10.0], [0.0], 0.0, 5.0)
        gn = observable_value(LT_M, :G_t, xn)
        gl = observable_value(lin,  :G_t, xl)
        @test isfinite(gl)
        @test abs(gn - gl) < 1.0      # loose: this IS an approximation
    end

    @testset ":expm and :euler differ, and expm is the default" begin
        pts = [lt_point(:mid, 100.0)]
        le = build_linearization(LT_M; points = pts, dt = 5.0, method = :euler)
        lx = build_linearization(LT_M; points = pts, dt = 5.0, method = :expm)
        @test !isapprox(le.Ad[1], lx.Ad[1]; rtol = 1e-3)
        @test_throws ArgumentError build_linearization(LT_M; points = pts, method = :nope)
    end
end

@testset "equilibrium checker" begin
    @testset "residual is scaled and reports non-equilibrium honestly" begin
        r = equilibrium_residual(LT_M, lt_x0(), [0.0], [0.0])
        @test isfinite(r) && r > 0
        @test !is_equilibrium(LT_M, lt_x0(), [0.0], [0.0])
    end

    @testset "converges with states pinned — the free-block residual" begin
        # REGRESSION: the residual used to be measured over EVERY state, so
        # with Q1 held fixed convergence was unachievable by construction —
        # dQ1/dt is never zero when glucose is genuinely rising. The reported
        # residual must be over the FREE block only.
        free = [s for s in LT_NAMES if s !== :Q1]
        _, ok, res = find_equilibrium(LT_M, lt_x0(), [10.0], [0.0];
                                       free_states = free, atol = 1e-10)
        @test ok
        @test res < 1e-10
    end

    @testset "unforced Hovorka has no equilibrium, and that is reported" begin
        # EGP exceeds F01 clearance, so Q1 grows without bound. A solver that
        # claimed convergence here would be wrong.
        _, ok, _ = find_equilibrium(LT_M, lt_x0(), [0.0], [0.0]; atol = 1e-10)
        @test !ok
    end

    @testset "unknown free state is rejected by name" begin
        @test_throws ArgumentError find_equilibrium(LT_M, lt_x0(), [0.0], [0.0];
                                                     free_states = [:not_a_state])
    end

    @testset "equilibrium_report covers every point" begin
        lin = build_linearization(LT_M; points = [lt_point(:a, 80.0), lt_point(:b, 200.0)], dt = 5.0)
        rep = equilibrium_report(lin)
        @test length(rep) == 2
        @test [r.label for r in rep] == [:a, :b]
        @test all(isfinite(r.residual) for r in rep)
        # These points are not equilibria, so f0 carries real weight — which
        # is exactly why the affine term is retained in the prediction.
        @test all(r.f0_norm > 0 for r in rep)
    end
end

@testset "gain scheduling" begin
    lin3 = build_linearization(LT_M;
                     points = [lt_point(:low, 50.0), lt_point(:mid, 120.0),
                               lt_point(:high, 300.0)], dt = 5.0)

    function sweep(sched, values)
        out = Int[]; prev = 0
        for q1 in values
            x = lt_x0(); x[LT_IQ1] = q1
            prev = scheduled_point(lin3, sched, x, prev)
            push!(out, prev)
        end
        return out
    end

    @testset "a deadband makes switching path-dependent" begin
        sched = GainSchedule([:Q1], 20.0)
        up   = sweep(sched, 40.0:20.0:320.0)
        down = reverse(sweep(sched, 320.0:-20.0:40.0))
        @test up != down          # hysteresis is the whole point
        @test up[1] == down[1]    # ends agree; only the middle differs
        @test up[end] == down[end]
    end

    @testset "deadband = 0 means NO hysteresis" begin
        # REGRESSION: the deadband was used as the distance NORMALIZER, with a
        # fallback to the state scale when it was zero — so `deadband = 0`
        # silently meant "hysteresis one full state-scale wide", the opposite
        # of what it says. Distance metric and switching threshold are
        # separate quantities.
        s0 = GainSchedule([:Q1], 0.0)
        @test sweep(s0, 40.0:20.0:320.0) == reverse(sweep(s0, 320.0:-20.0:40.0))
    end

    @testset "selects the nearest point when there is no incumbent" begin
        sched = GainSchedule([:Q1], 20.0)
        for (q1, want) in ((40.0, :low), (110.0, :mid), (400.0, :high))
            x = lt_x0(); x[LT_IQ1] = q1
            @test lin3.points[scheduled_point(lin3, sched, x, 0)].label === want
        end
    end

    @testset "multi-variable scheduling and validation" begin
        s2 = GainSchedule([:Q1, :x1], [20.0, 5e-4])
        @test length(schedule_indices(lin3, s2)) == 2
        x = lt_x0(); x[LT_IQ1] = 150.0
        @test scheduled_point(lin3, s2, x, 0) in 1:3
        @test_throws ArgumentError GainSchedule([:not_a_state], 1.0) |>
                                   s -> schedule_indices(lin3, s)
        @test_throws DimensionMismatch GainSchedule([:Q1, :x1], [1.0])
        @test_throws ArgumentError GainSchedule([:Q1], -1.0)
        @test_throws ArgumentError GainSchedule([:Q1], 1.0; mode = :blended)
    end

    @testset "linear_blend gives graded, convex weights" begin
        # REGRESSION: the tent radius was the DEADBAND, so with a 40 mmol
        # deadband against points 100 mmol apart the tents never overlapped and
        # :linear_blend produced one-hot weights — silently identical to
        # :stepwise. The radius must come from point geometry.
        bl = GainSchedule([:Q1], 40.0; mode = :linear_blend)
        # BETWEEN two operating points, not ON one. At a point exactly on an
        # operating point the tent correctly collapses to one-hot, so testing
        # there proves nothing about blending.
        x = lt_x0(); x[LT_IQ1] = 85.0     # between :low (50) and :mid (120)
        w, _ = blend_weights(lin3, bl, x, 0)
        @test count(>(0), w) >= 2                 # genuinely blended
        # ...and ON a point it must collapse to that point alone.
        xon = lt_x0(); xon[LT_IQ1] = 120.0
        won, _ = blend_weights(lin3, bl, xon, 0)
        @test count(>(0), won) == 1
        @test isapprox(sum(w), 1.0; atol = 1e-12) # convex
        @test all(>=(0), w)
        for q1 in 20.0:20.0:400.0
            xx = lt_x0(); xx[LT_IQ1] = q1
            ww, _ = blend_weights(lin3, bl, xx, 0)
            @test isapprox(sum(ww), 1.0; atol = 1e-12)
            @test all(>=(0), ww)
        end
    end

    @testset "stepwise weights stay one-hot" begin
        st = GainSchedule([:Q1], 40.0)
        for q1 in (60.0, 120.0, 260.0)
            x = lt_x0(); x[LT_IQ1] = q1
            w, act = blend_weights(lin3, st, x, 0)
            @test count(>(0), w) == 1
            @test w[act] == 1.0
        end
    end

    @testset "blending is smoother than switching" begin
        # The reason to blend at all: a discrete jump in Ad puts a
        # discontinuity into the prediction and, for a filter, the covariance.
        function max_jump(sched)
            prev = nothing; mx = 0.0
            for q1 in 40.0:2.0:320.0
                x = lt_x0(); x[LT_IQ1] = q1
                Ad, Bd, cd, _ = scheduled_dynamics(lin3, sched, x, 0, 5.0)
                g = observable_value(LT_M, :G_t, Ad * x .+ Bd * [10.0] .+ cd)
                prev !== nothing && (mx = max(mx, abs(g - prev)))
                prev = g
            end
            return mx
        end
        @test max_jump(GainSchedule([:Q1], 40.0; mode = :linear_blend)) <
              max_jump(GainSchedule([:Q1], 40.0))
    end

    @testset "blended affine model is affine, in absolute coordinates" begin
        # A convex combination of affine models is affine — that is the
        # guarantee :linear_blend keeps and :nonlinear_blend would give up.
        w = [0.3, 0.5, 0.2]
        A, B, c = blended_affine(lin3, w)
        @test size(A) == (length(LT_NAMES), length(LT_NAMES))
        @test all(isfinite, A) && all(isfinite, B) && all(isfinite, c)
        Ad, Bd, cd = discretize_affine(A, B, c, 5.0)
        @test all(isfinite, Ad) && all(isfinite, cd)
        # One-hot blend must reproduce that point's own dynamics.
        A1, B1, _ = blended_affine(lin3, [1.0, 0.0, 0.0])
        @test isapprox(A1, lin3.A[1]; rtol = 1e-12)
        @test isapprox(B1, lin3.B[1]; rtol = 1e-12)
    end

    @testset "unimplemented modes refuse and say what they need" begin
        @test_throws ArgumentError GainSchedule([:Q1], 40.0; mode = :fuzzy)
        @test_throws ArgumentError GainSchedule([:Q1], 40.0; mode = :nonlinear_blend)
        @test_throws ArgumentError GainSchedule([:Q1], 40.0; mode = :not_a_mode)
        @test :linear_blend in SCHEDULE_MODES && :fuzzy in SCHEDULE_MODES
    end

    @testset "multi-point artifact refuses to run unscheduled" begin
        # Falling back to the artifact's own selector would switch with no
        # hysteresis — the chatter case. Refuse rather than choose a deadband
        # on the user's behalf.
        @test_throws ArgumentError LinearMPCController(lin3, 4, 5.0, 6.0)
        sensor = SensorModel(LT_M, [StateSensorConfig(:G_t, 5.0;
                                     noise_model = GaussianNoise(0.1))])
        @test_throws ArgumentError KalmanConfig(lin3, sensor,
                                                scaled_covariance(LT_M, 0.01),
                                                reshape([0.01], 1, 1))
    end
end

@testset "plain Kalman filter" begin
    sensor = SensorModel(LT_M, [StateSensorConfig(:G_t, 5.0;
                                 noise_model = GaussianNoise(0.1))])
    Q = scaled_covariance(LT_M, 0.01)
    R = reshape([0.01], 1, 1)
    lin1 = build_linearization(LT_M; points = [lt_point(:mid, 100.0)], dt = 5.0)

    @testset "requires a LinearizedModel and says why" begin
        # Not linearizing is what distinguishes a KF from an EKF, so a
        # nonlinear model is a category error rather than a missing feature.
        @test_throws ArgumentError KalmanConfig(LT_M, sensor, Q, R)
        @test KalmanConfig(lin1, sensor, Q, R) isa KalmanConfig
    end

    @testset "predict/update runs and stays finite" begin
        # REGRESSION: `H*P*H' .+ R .+ jitter*I` broadcast over a
        # UniformScaling, which is not a defined operation in Julia and threw
        # MethodError(length, UniformScaling). The UKF documents this exact
        # mistake; the KF reproduced it.
        cfg = KalmanConfig(lin1, sensor, Q, R)
        st = KalmanState(lt_x0(), scaled_covariance(LT_M, 0.1))
        rng = MersenneTwister(4)
        ctx = TickContext(0.0, 5.0, t -> [0.0]; rng = rng)
        sstates = Dict(s => SensorState(-Inf, 0.0, nothing) for s in sensed_names(sensor))
        reading, _ = measure(sensor, sstates, LT_M, lt_x0(), ctx, NamedTuple())

        x̂, st2 = step_estimator(cfg, st, Dict(:U_i => 0.0), reading, ctx)
        @test length(x̂) == length(LT_NAMES)
        @test all(isfinite, x̂)
        @test issymmetric(st2.P)
        @test isposdef(st2.P + 1e-12I)

        # Predict-only when nothing is fresh.
        stale = SensorReading(Dict(:G_t => reading[:G_t]), Symbol[])
        x̂2, _ = step_estimator(cfg, st2, Dict(:U_i => 0.0), stale, ctx)
        @test all(isfinite, x̂2)
    end
end

@testset "estimators take multiple linearizations, same as controllers" begin
    sensor = SensorModel(LT_M, [StateSensorConfig(:G_t, 5.0;
                                 noise_model = GaussianNoise(0.1))])
    Q = scaled_covariance(LT_M, 0.01); R = reshape([0.01], 1, 1)
    lin3 = build_linearization(LT_M;
                points = [lt_point(:low, 50.0), lt_point(:mid, 150.0),
                          lt_point(:high, 300.0)], dt = 5.0)

    for mode in (:stepwise, :linear_blend)
        sched = GainSchedule([:Q1], 40.0; mode = mode)
        kf = KalmanConfig(lin3, sensor, Q, R; schedule = sched)
        ct = LinearMPCController(lin3, 4, 5.0, 6.0; schedule = sched)
        @test length(operating_points(kf)) == 3
        @test length(operating_points(ct)) == 3
        # SAME artifact object: a pair sharing it cannot end up predicting
        # about different linearizations of the same plant.
        @test kf.model === ct.model

        st = KalmanState(lt_x0(), scaled_covariance(LT_M, 0.1))
        rng = MersenneTwister(7)
        ctx = TickContext(0.0, 5.0, t -> [0.0]; rng = rng)
        ss = Dict(s => SensorState(-Inf, 0.0, nothing) for s in sensed_names(sensor))
        reading, _ = measure(sensor, ss, LT_M, lt_x0(), ctx, NamedTuple())
        x̂, st2 = step_estimator(kf, st, Dict(:U_i => 0.0), reading, ctx)
        @test all(isfinite, x̂)
        @test issymmetric(st2.P)
        @test st2.active_point in 1:3
    end
end

@testset "capability + fidelity metadata survive baking" begin
    @testset "capability traits are carried, not hardcoded" begin
        # REGRESSION: is_simulator_capable(::BakedModel) was hardcoded `true`,
        # so baking silently PROMOTED design-only Bergman to a plant.
        @test is_simulator_capable(symbolic_model(:bergman)) == is_simulator_capable(baked_bergman())
        @test is_design_capable(symbolic_model(:bergman)) == is_design_capable(baked_bergman())
        @test !is_simulator_capable(baked_bergman())
        @test is_design_capable(baked_bergman())
        @test is_simulator_capable(baked_hovorka((BW = 70.0,)))
    end

    @testset "simulate refuses a non-simulator-capable plant" begin
        # This assertion did not exist, so the trait was decorative on the
        # plant side and Bergman ran as ground truth undetected.
        b = baked_bergman()
        nm = state_names(b)
        x0 = [s === :G ? 180.0 : s === :I_p ? 10.0 : 0.0 for s in nm]
        sensor = SensorModel(b, [StateSensorConfig(:G, 5.0; noise_model = GaussianNoise(1.0))])
        act = ActuatorModel(b, [ChannelActuatorConfig(:U_i_b)])
        est = UKFConfig(b, sensor, scaled_covariance(b, 0.01), reshape([1.0], 1, 1))
        ctrl = APIDController(b, 0.01, 0.0, 0.0, 110.0, 5.0; u_max = 30.0, observable = :G)
        @test_throws ArgumentError simulate(
            b, ctrl, APIDState(0.0, 0.0, false), sensor, act, est,
            UKFState(copy(x0), scaled_covariance(b, 0.1)),
            Patient(:t, NamedTuple(), x0, :synthetic),
            STRESS_MEAL_PROFILE, (0.0, 10.0), 5.0)
    end

    @testset "every registered model declares a known fidelity" begin
        for spec in InsulinGlucoseControl.MODEL_REGISTRY
            @test spec.fidelity in MODEL_FIDELITIES
        end
        @test InsulinGlucoseControl.registry_model(:uva_padova).fidelity === :approximate
        @test InsulinGlucoseControl.registry_model(:bergman).fidelity === :faithful
    end

    @testset "models do not share names by coincidence" begin
        # The point of having three models: nothing may bind to another
        # model's state, input, or observable names.
        h, b, u = baked_hovorka((BW = 70.0,)), baked_bergman(), baked_uva_padova()
        @test isempty(intersect(state_names(h), state_names(b)))
        @test isempty(intersect(control_input_names(h), control_input_names(b)))
        @test isempty(intersect(control_input_names(h), control_input_names(u)))
        @test :G_t in observable_names(h)
        @test :G in observable_names(b)
        @test :G_u in observable_names(u)
    end
end

@testset "symbolic/baked metadata parity — closes a RECURRING bug class" begin
    # BakedModel must carry all MODEL_REGISTRY metadata (inputs, scales, domain, capability).
    pairs_to_check = [
        (:hovorka,    () -> symbolic_model(:hovorka, (BW = 70.0,)), () -> baked_hovorka((BW = 70.0,))),
        (:bergman,    () -> symbolic_model(:bergman),             () -> baked_bergman()),
        (:uva_padova, () -> symbolic_model(:uva_padova),           () -> baked_uva_padova()),
    ]
    for (name, mk_sym, mk_baked) in pairs_to_check
        sym, bak = mk_sym(), mk_baked()
        @testset "$name" begin
            @test state_names(sym) == state_names(bak)
            @test control_input_names(sym) == control_input_names(bak)
            @test disturbance_input_names(sym) == disturbance_input_names(bak)
            @test is_simulator_capable(sym) == is_simulator_capable(bak)
            @test is_design_capable(sym) == is_design_capable(bak)
            @test state_scales(sym) == state_scales(bak)
            @test glucose_units(sym) == glucose_units(bak)
            @test Set(nonnegative_states(sym)) == Set(nonnegative_states(bak))
            # Observables may legitimately differ in ORDER, not in content.
            @test Set(observable_names(sym)) == Set(observable_names(bak))
            # And the registry is the single source both are supposed to read.
            spec = InsulinGlucoseControl.registry_model(name)
            @test control_input_names(bak) == spec.control_inputs
            @test disturbance_input_names(bak) == spec.disturbance_inputs
            @test state_scales(bak) == spec.state_scales
            @test is_simulator_capable(bak) == spec.simulator_capable
            @test glucose_units(bak) == spec.glucose_units
        end
    end
end

@testset "glucose_state distinguishes the state from the observable" begin
    # THE OBSERVABLE IS OFTEN NOT A STATE. Hovorka's :G_t is Q1/V_G, so
    # anything that must NAME a state — GainSchedule, OperatingPoint —
    # cannot use the observable name. Matching the two by name is what made
    # `observed_states` report that a CGM trace observed nothing at all.
    for (m, want_state, want_obs) in
            ((baked_hovorka((BW = 70.0,)), :Q1, :G_t),
             (baked_bergman(),             :G,  :G),
             (baked_uva_padova(),          :Gp, :G_u))
        @test glucose_state(m) === want_state
        @test glucose_observable(m) === want_obs
        # The state it names is a real state, which is the property every
        # consumer depends on.
        @test glucose_state(m) in state_names(m)
    end
    # Hovorka is the case where they genuinely differ; the others coincide
    # or nearly so, and a test that only used Bergman would pass on a
    # name-matching implementation.
    @test glucose_state(baked_hovorka((BW = 70.0,))) !==
          glucose_observable(baked_hovorka((BW = 70.0,)))
end

@testset "glucose_operating_points hits the requested concentrations" begin
    for (m, levels) in ((baked_hovorka((BW = 70.0,)), [4.0, 7.0, 14.0]),
                        (baked_bergman(),             [72.0, 126.0, 252.0]),
                        (baked_uva_padova(),          [72.0, 126.0, 252.0]))
        pts = glucose_operating_points(m, levels)
        @test length(pts) == length(levels)
        obs = glucose_observable(m)
        # THE REQUESTED LEVEL IS A CONCENTRATION, THE PINNED QUANTITY A
        # STATE, and for Hovorka they differ by V_G. Checking the achieved
        # OBSERVABLE rather than the state value is what catches a missing
        # rescale — pinning Q1 = 14 for "14 mmol/L" produces a perfectly
        # plausible-looking linearization about the wrong glucose.
        for (p, want) in zip(pts, levels)
            @test observable_value(m, obs, p.x) ≈ want rtol = 1e-6
        end
        # Every point is a full state vector of the right length.
        @test all(length(p.x) == length(state_names(m)) for p in pts)
        # DO THE NON-GLUCOSE STATES MOVE? Only where they are coupled to
        # glucose, and BERGMAN IS THE CASE WHERE THEY ARE NOT: its remote
        # insulin action X and plasma insulin I obey
        #     dX/dt = -p2 X + p3 (I - Ib),   dI/dt = -n I + u/V
        # neither of which involves G. So their equilibria are identical at
        # 72 and at 252 mg/dL, and asserting movement there would be
        # asserting that a correct solve is wrong.
        #
        # The check is kept for the two models where glucose does feed
        # back, because an implementation that wrote the glucose entry and
        # left everything else at nominal would otherwise pass.
        gi = findfirst(==(glucose_state(m)), state_names(m))
        others = [i for i in eachindex(state_names(m)) if i != gi]
        if glucose_state(m) !== :G      # i.e. not the Bergman minimal model
            @test any(pts[1].x[others] .!= pts[3].x[others])
        else
            @test pts[1].x[others] == pts[3].x[others]
        end

        lin = build_linearization(m; points = pts, dt = 5.0)
        @test length(lin.points) == length(levels)
    end
    @test_throws ArgumentError glucose_operating_points(baked_bergman(), Float64[])
    @test_throws DimensionMismatch glucose_operating_points(
        baked_bergman(), [72.0, 126.0]; labels = [:only_one])
end

@testset "the linearization's two consumers read tuned defaults" begin
    # `build_linearization` has exactly two consumers in this package, and
    # both carried hardcoded gains while the tuned registry sat unread —
    # the same defect the NMPC/APID constructors had. LinearMPCController
    # used the literals 1.79/0.00246; KalmanConfig had no two-argument form
    # at all, so it was the only estimator still demanding four.
    m = baked_hovorka((BW = 70.0,))
    lin = build_linearization(m; n_points = 1, dt = 5.0)
    s = SensorModel(m, [StateSensorConfig(:G_t, 5.0)])

    c = LinearMPCController(lin, 6, 5.0, 6.0)
    e = tuned_defaults(:linear_mpc, m)
    if e === nothing
        # Untuned: the literal fallback, honestly.
        @test c.stage_cost.Q_cost == 1.79
    else
        @test c.stage_cost.Q_cost == e.params.Q_cost
    end
    # An explicit argument still wins over either.
    @test LinearMPCController(lin, 6, 5.0, 6.0; Q_cost = 3.5).stage_cost.Q_cost == 3.5

    # The two-argument Kalman form now exists and is scaled, not isotropic.
    k = KalmanConfig(lin, s)
    @test k isa AbstractEstimator
    @test size(k.Q) == (length(state_names(m)), length(state_names(m)))
    @test k.Q ≈ scaled_covariance(lin, tuned_or(:kalman, m, :Q_scale, 0.01))
    # A LinearizedModel keys to its SOURCE model, so the lookup finds the
    # entry tuned against the model the artifact was built from.
    @test model_key(lin) === model_key(m)
end

# Constant-input controller for tests that need a plant to run without
# paying for an optimiser. See the non-convergence testset below.
struct HoldController{M<:AbstractModel} <: AbstractController
    model::M; u::Float64; obs::Symbol
end
struct HoldControllerState end
InsulinGlucoseControl.initial_state(::HoldController) = HoldControllerState()
InsulinGlucoseControl.controller_observable(c::HoldController) = c.obs
InsulinGlucoseControl.step_control(c::HoldController, st::HoldControllerState,
    ::Any, x, x̂, y, ctx) = (c.u, st)

@testset "a non-converging filter is penalised, not dropped" begin
    # `convergence_time` is `Inf` when the scaled aggregate error never
    # settles. That used to be filtered out by `isfinite`, so an objective
    # weighting :est_convergence_time threw a KeyError and lost the whole
    # tuning combination — which is exactly what killed `kalman/hovorka`.
    # And had the objective tolerated the gap, a filter that never
    # converged would have outscored one that converged slowly.
    m = baked_hovorka((BW = 70.0,))
    s = SensorModel(m, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    a = ActuatorModel(m, [ChannelActuatorConfig(:U_i)])
    nm = state_names(m)
    f = InsulinGlucoseControl.FASTING_STATE_MMOL
    x0 = [Float64(f[st]) for st in nm]
    # A CONSTANT-INPUT CONTROLLER, NOT NMPC.
    #
    # This testset used `NMPCController` with a near-singular initial
    # covariance (`scaled_covariance(m, 1e-6)`) and an 8x error on Q1. That
    # combination cost 25m58s of a 34m suite -- 76% of the total run time
    # for one assertion. The UKF's sigma-point square root fights a
    # near-singular P while NMPC re-solves an optimisation against a wild
    # estimate at every one of 36 steps, and neither converges.
    #
    # Nothing in the property under test needs a controller that optimises:
    # the claim is about what `estimator_metrics_numeric` reports when a
    # filter does NOT converge. A fixed basal input produces a
    # non-converging filter just as well, at a fraction of the cost, and
    # keeps this an integration test on a real filter rather than a
    # hand-built trace.
    c = HoldController(m, equilibrium_basal(m), glucose_observable(m))
    # A DELIBERATELY BAD INITIAL ESTIMATE with a tight covariance, so the
    # filter cannot recover inside the window and convergence_time is Inf.
    e = UKFConfig(m, s, scaled_covariance(m, 0.01), reshape([0.01], 1, 1))
    bad = copy(x0); bad[findfirst(==(:Q1), nm)] *= 8.0
    tr = simulate(m, c, initial_state(c), s, a, e,
                  initial_state(e, bad, scaled_covariance(m, 1e-4)),
                  Patient(:t, (BW = 70.0,), x0, :synthetic),
                  scenario(:single_meal).profile,
                  (0.0, 120.0), 5.0; rng = MersenneTwister(3),
                  patient_params_policy = :off)

    mets = InsulinGlucoseControl.estimator_metrics_numeric(tr)
    # The metric is PRESENT and FINITE either way — that is the property
    # the objective depends on.
    @test haskey(mets, :est_convergence_time)
    @test isfinite(mets[:est_convergence_time])
    # If it genuinely did not converge, the substituted value is the run
    # duration, which is a lower bound and orders correctly against any
    # filter that did converge.
    @test mets[:est_convergence_time] <= tr.t[end] - tr.t[1]

    # And the objective can now be evaluated rather than throwing.
    obj = LinearWeightedObjective(Dict(:est_convergence_time => 1.0))
    @test obj(trace_metrics(tr; include_estimator = true)) isa Real
end

@testset "equilibrium_basal is in the model's own input units" begin
    # `default_therapy` returns mU/min from a weight rule, and
    # `unit_system` only ASSUMES every model takes mU/min. This asks the
    # model instead, so the answer is on whatever scale the model uses.
    h = baked_hovorka((BW = 70.0,))
    eh = equilibrium_basal(h)
    @test eh > 0 && isfinite(eh)
    # It is the DEFINING property: at this input the model holds still.
    x = collect(float.(nominal_state(h)))
    xe, _, _ = find_equilibrium(h, x, [eh], [0.0], 0.0; atol = 1e-9)
    @test observable_value(h, glucose_observable(h), xe) ≈
          observable_value(h, glucose_observable(h), x) rtol = 1e-3

    # ZERO IS CORRECT FOR BERGMAN, not a solver failure: it folds basal
    # insulin into Ib, so dG/dt = -(p1 + X) G + p1 Gb already rests at Gb
    # with no exogenous input.
    @test equilibrium_basal(baked_bergman()) == 0.0

    # UVA/Padova is on a different scale entirely — this is the mismatch
    # that made its basal-bolus row 99% below range.
    eu = equilibrium_basal(baked_uva_padova())
    @test eu > 0
    # AGAINST THE RAW WEIGHT RULE, not against `default_therapy`. The rule
    # is what is unit-blind; `default_therapy` now multiplies it by a tuned
    # `:basal_scale`, and on UVA/Padova the tuner duly found ~1/57 -- which
    # is the correction, so comparing the corrected value would assert the
    # bug is present after it has been worked around.
    rule_basal = 0.5 * (0.55 * 70.0) / 1440.0 * 1000.0
    @test rule_basal / eu > 10.0
end

@testset "check_basal_scale flags a units mismatch and stays quiet otherwise" begin
    h = baked_hovorka((BW = 70.0,))
    # Hovorka's weight rule is within clinical variation of its own
    # equilibrium, so no warning: being somewhat off the heuristic is
    # legitimate, being orders off is a unit error.
    r = check_basal_scale(h, default_therapy(h).basal_rate)
    @test isfinite(r) && 1/10 < r < 10

    # UVA/Padova is flagged when handed the RAW weight-rule rate. (Handing
    # it `default_therapy`'s output would not flag, because the tuned
    # `:basal_scale` has already corrected the magnitude -- which is the
    # guard doing its job, not failing to.)
    u = baked_uva_padova()
    rule_basal = 0.5 * (0.55 * 70.0) / 1440.0 * 1000.0
    @test check_basal_scale(u, rule_basal) > 10.0
    @test check_basal_scale(u, default_therapy(u).basal_rate) < 10.0

    # Bergman has no exogenous basal requirement, so the ratio is undefined
    # rather than infinite — the guard declines to judge.
    @test isnan(check_basal_scale(baked_bergman(), 13.368))
end

# test/test_offset_free.jl — offset-free MPC, terminal cost, MHE arrival cost.

using Test
using InsulinGlucoseControl
using LinearAlgebra, Random
const IGC = InsulinGlucoseControl

const OF_M  = baked_hovorka((BW = 70.0,))
const OF_NM = state_names(OF_M)
const OF_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                    :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[s] for s in OF_NM]
of_sensor() = SensorModel(OF_M, [StateSensorConfig(:G_t, 5.0;
                                  noise_model = GaussianNoise(0.05))])

@testset "offset-free: the rank condition is checked, not assumed" begin
    s = of_sensor()
    ok, r, need = disturbance_rank_ok(OF_M, OutputDisturbance(), s,
                                       OF_X0, [0.0], [0.0], 0.0, 5.0)
    # RMD (1.44): rank condition reduces to rank(I-A)=n when Bd=0, Cd=I.
    @test need == length(OF_NM) + length(sensed_names(s))
    @test r == need
    @test ok
    # The stub refuses rather than silently checking the wrong matrix.
    @test_throws ArgumentError disturbance_rank_ok(OF_M, InputDisturbance(), s,
                                                    OF_X0, [0.0], [0.0], 0.0, 5.0)
end

@testset "offset-free: nd = p is enforced, not merely documented" begin
    s = of_sensor()
    inner = NMPCController(OF_M, 4, 5.0, 6.0)
    @test OffsetFreeController(inner, OF_M, s; Ld = 0.2) isa AbstractController
    # One gain per MEASUREMENT. Two gains for one CGM is nd > p.
    @test_throws DimensionMismatch OffsetFreeController(inner, OF_M, s;
                                                         Ld = [0.2, 0.2])
    # A zero gain is nd < p in disguise: that disturbance never moves, so
    # Ld acquires the nullspace Lemma 1.10 rules out.
    @test_throws ArgumentError OffsetFreeController(inner, OF_M, s; Ld = 0.0)
end

@testset "offset-free: retargeting is a translation in output space" begin
    q = QuadraticTracking(6.0, 1.9, 0.0024)
    q2 = retarget(q, 0.5)
    @test q2.target == 5.5                    # r - d̂
    @test (q2.Q_cost, q2.R_cost) == (q.Q_cost, q.R_cost)   # weights untouched

    a = AsymmetricQuadratic(6.0, 10.0, 1.0, 0.01)
    @test retarget(a, -0.25).target == 6.25   # a negative bias raises the target

    # THE ZONE MOVES, IT DOES NOT STRETCH. A widened zone would be a
    # different control objective, not a corrected one.
    z = ZoneCost(3.9, 10.0, 10.0, 1.0, 0.01)
    z2 = retarget(z, 0.5)
    @test (z2.lo, z2.hi) == (3.4, 9.5)
    @test z2.hi - z2.lo == z.hi - z.lo

    # A cost whose operating point is not a caller-chosen setpoint cannot
    # be shifted, and says so instead of ignoring the correction.
    @test_throws ArgumentError retarget(RiskSpaceCost(), 0.5)

    # Controller-level retargeting keeps the setpoint and the stage cost
    # in agreement — the two disagreeing is the bug the method exists for.
    c = NMPCController(OF_M, 4, 5.0, 6.0)
    c2 = retarget_controller(c, 0.4)
    @test c2.target_glucose ≈ 5.6
    @test c2.stage_cost.target ≈ 5.6
    # A PID law has no stage cost to retarget, so it refuses rather than
    # being silently wrapped and producing an uncorrected loop.
    @test_throws ArgumentError retarget_controller(
        APIDController(OF_M, 0.05, 1e-4, 0.5, 6.0, 5.0), 0.1)
end

@testset "offset-free: the disturbance estimate integrates the residual" begin
    s = of_sensor()
    inner = NMPCController(OF_M, 4, 5.0, 6.0)
    of = OffsetFreeController(inner, OF_M, s; Ld = 0.2)
    est = EKFConfig(OF_M, s, scaled_covariance(OF_M, 0.01), 0.01 * Matrix(I, 1, 1))
    ctx = TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(4))

    st0 = initial_state(of)
    @test st0.d̂ == [0.0]
    @test st0.x_prev === nothing              # nothing to predict from yet

    # NO PRIOR ESTIMATE, NO INNOVATION. The first tick cannot form a
    # one-step-ahead prediction, so it must not invent one.
    any_y = SensorReading(Dict(:G_t => 99.0), [:G_t], Symbol[])
    _, s_first = step_control(of, st0, est, OF_X0, copy(OF_X0), any_y, ctx)
    @test s_first.d̂ == [0.0]
    @test s_first.x_prev !== nothing           # but it seeds the next one

    # From here the innovation is measured against the model's prediction
    # from the carried posterior, NOT against h(x̂) — see the docstring for
    # why the posterior residual is the wrong signal.
    seeded = OffsetFreeState(initial_state(inner), [0.0], copy(OF_X0), 0.0)
    x_pred = advance(OF_M, OF_X0, [0.0], [0.0], -5.0, 5.0)
    g_pred = observable_value(OF_M, :G_t, x_pred)

    high = SensorReading(Dict(:G_t => g_pred + 2.0), [:G_t], Symbol[])
    _, s_hi = step_control(of, seeded, est, OF_X0, copy(OF_X0), high, ctx)
    @test s_hi.d̂[1] > 0                        # plant reads high -> target down
    low = SensorReading(Dict(:G_t => g_pred - 2.0), [:G_t], Symbol[])
    _, s_lo = step_control(of, seeded, est, OF_X0, copy(OF_X0), low, ctx)
    @test s_lo.d̂[1] < 0
    @test s_hi.d̂[1] ≈ -s_lo.d̂[1]               # symmetric in the innovation

    # STALE SAMPLES DO NOT INTEGRATE. A held CGM value repeats an
    # innovation already absorbed; integrating it again would make d̂ move
    # at the tick rate instead of the sample rate.
    held = SensorReading(Dict(:G_t => g_pred + 2.0), Symbol[], Symbol[])
    _, s_held = step_control(of, seeded, est, OF_X0, copy(OF_X0), held, ctx)
    @test s_held.d̂ == [0.0]
end

@testset "offset-free: the mismatch case is NOT yet corrected" begin
    # THE CLAIM THE FEATURE IS FOR, AND IT DOES NOT HOLD YET.
    #
    # Plant at BW = 95, design model at BW = 70 — a genuine plant-model
    # mismatch, not a matched plant that would pass vacuously. Lemma 1.10
    # explicitly does not require the plant to be generated by the model,
    # so this is the case that matters.
    #
    # `@test_broken` rather than a weakened assertion: the decoupled
    # wrapper cannot correct this (see the OffsetFreeController docstring
    # for the measurement and the reason — the state estimator absorbs the
    # residual before d̂ sees it). Asserting something weaker that passes
    # would hide a known gap behind a green suite.
    design = OF_M
    plant  = baked_hovorka((BW = 95.0,))
    s = SensorModel(design, [StateSensorConfig(:G_t, 5.0; noise_model = NoNoise())])
    est = EKFConfig(design, s, scaled_covariance(design, 0.01), 0.01 * Matrix(I, 1, 1))
    target = 6.0

    function settle(ctrl, st; n = 144)
        x = copy(OF_X0)
        estate = EKFState(copy(OF_X0), scaled_covariance(design, 0.1))
        rng = MersenneTwister(11); u = 0.0; g = observable_value(plant, :G_t, x)
        for k in 0:(n - 1)
            t = 5.0 * k
            ctx = TickContext(t, 5.0, tt -> [0.0]; rng = rng)
            g = observable_value(plant, :G_t, x)
            rd = SensorReading(Dict(:G_t => g), [:G_t], Symbol[])
            x̂, estate = step_estimator(est, estate, Dict(:U_i => u), rd, ctx)
            u, st = step_control(ctrl, st, est, x, x̂, rd, ctx)
            u = clamp(u, 0.0, 100.0)
            x = advance(plant, x, [u], [0.0], t, 5.0)
        end
        return abs(g - target), st
    end

    plain = NMPCController(design, 6, 5.0, target)
    corrected = OffsetFreeController(plain, design, s; Ld = 0.3)
    e_plain, _ = settle(plain, initial_state(plain))
    e_corr, st_c = settle(corrected, initial_state(corrected))

    # What IS true: the mismatch produces a large persistent offset, and
    # the wrapper runs without disturbing the loop.
    @test e_plain > 3.0
    @test isfinite(e_corr)
    # d̂ moves, but by far too little to matter — this is the diagnostic
    # that explains the broken test below rather than leaving it mysterious.
    @test abs(st_c.d̂[1]) < 0.5 * e_plain

    # What is NOT yet true, and is the point of the feature.
    @test_broken e_corr < 0.5 * e_plain
    @info "offset-free under BW mismatch (known gap)" uncorrected=e_plain corrected=e_corr d̂=st_c.d̂[1]
end

@testset "offset-free: the integrator converges to a constant bias" begin
    # ISOLATES THE INTEGRATOR from the estimator that defeats it above.
    # The state estimate is held fixed and the measurement is constructed
    # so the one-step innovation is exactly `bias` on every tick. Then the
    # update d̂ <- d̂ + Ld*(bias - d̂) is a first-order lag with fixed point
    # d̂ = bias, and that is what must be observed: the algebra is right,
    # only the signal reaching it is wrong in the closed loop.
    s = of_sensor()
    inner = NMPCController(OF_M, 4, 5.0, 6.0)
    Ld = 0.3
    of = OffsetFreeController(inner, OF_M, s; Ld = Ld)
    est = EKFConfig(OF_M, s, scaled_covariance(OF_M, 0.01), 0.01 * Matrix(I, 1, 1))
    bias = 1.25

    x̂ = copy(OF_X0)
    st = OffsetFreeState(initial_state(inner), [0.0], copy(x̂), 0.0)
    ds = Float64[]
    for k in 1:40
        ctx = TickContext(5.0 * k, 5.0, t -> [0.0]; rng = MersenneTwister(7))
        # What the model predicts from the carried posterior, plus the bias.
        x_pred = advance(OF_M, st.x_prev, [st.u_prev], [0.0], 5.0 * k - 5.0, 5.0)
        g_pred = observable_value(OF_M, :G_t, x_pred)
        rd = SensorReading(Dict(:G_t => g_pred + bias), [:G_t], Symbol[])
        _, st = step_control(of, st, est, OF_X0, x̂, rd, ctx)
        push!(ds, st.d̂[1])
        # Hold the carried posterior fixed so the innovation stays `bias`.
        st = OffsetFreeState(st.inner, st.d̂, copy(x̂), st.u_prev)
    end
    @test ds[1] ≈ Ld * bias                  # first step of the lag
    @test issorted(ds)                       # monotone approach, no overshoot
    @test ds[end] ≈ bias atol = 1e-3         # fixed point is the bias itself
end

@testset "terminal cost: the ingredient Algorithm 2.43 assumes" begin
    # Default is NoTerminal, and NoTerminal is a true no-op — the composed
    # controller must stay bit-identical to the hand-written variants,
    # which assert `==` rather than `≈`.
    c = MPCController(OF_M, 4, 5.0, 6.0)
    @test c.terminal_cost isa NoTerminal
    @test add_terminal(NoTerminal(), 1.25, 9.9) === 1.25
    @test add_terminal(NoTerminal(), -0.0, 9.9) === -0.0    # not even + 0.0

    vf = QuadraticTerminal(6.0, 2.0)
    @test add_terminal(vf, 0.0, 8.0) == 8.0                # 2*(8-6)^2
    @test add_terminal(vf, 0.0, 6.0) == 0.0                # free at target
    @test QuadraticTerminal(6.0).weight == 10.0
    @test_throws ArgumentError QuadraticTerminal(6.0, -1.0)

    # A terminal cost must actually change the solve, or the axis is
    # decorative. Same state, same seed, different terminal weight.
    x̂ = copy(OF_X0)
    ctx = TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(2))
    est = EKFConfig(OF_M, of_sensor(), scaled_covariance(OF_M, 0.01),
                     0.01 * Matrix(I, 1, 1))
    rd = SensorReading(Dict(:G_t => observable_value(OF_M, :G_t, OF_X0)),
                        [:G_t], Symbol[])
    u0, _ = step_control(c, MPCState(4), est, OF_X0, x̂, rd, ctx)
    ct = MPCController(OF_M, 4, 5.0, 6.0;
                        terminal_cost = QuadraticTerminal(6.0; weight = 500.0))
    ut, _ = step_control(ct, MPCState(4), est, OF_X0, x̂,
                          rd, TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(2)))
    @test isfinite(u0) && isfinite(ut)
    @test u0 != ut
end

@testset "MHE arrival cost: the filtering recursion" begin
    s = of_sensor()
    Q = scaled_covariance(OF_M, 0.01); R = 0.01 * Matrix(I, 1, 1)
    P0 = scaled_covariance(OF_M, 0.1)

    e = HorizonEstimator(OF_M, s, Q, R; window = FixedHorizon(3),
                          arrival = FilteringArrival(P0),
                          constraint = NonnegativeStates())
    st = HorizonEstimatorState(copy(OF_X0))
    @test st.arrival_cov === nothing              # nothing discarded yet
    @test arrival_weight(e.arrival, st) ≈ inv(Symmetric(P0) + 1e-9I)

    sst = initial_sensor_states(s); x = copy(OF_X0); rng = MersenneTwister(3)
    for k in 0:9
        ctx = TickContext(5.0 * k, 5.0, t -> [0.0]; rng = rng)
        rd, sst = measure(s, sst, OF_M, x, ctx, NamedTuple())
        _, st = step_estimator(e, st, Dict(:U_i => 0.0), rd, ctx)
        x = advance(OF_M, x, [0.0], [0.0], 5.0 * k, 5.0)
    end
    P = st.arrival_cov
    @test P !== nothing                            # the window slid; P advanced
    @test P ≈ transpose(P)                         # Joseph form stays symmetric
    @test isposdef(Symmetric(P))
    # Each discarded measurement is information gained about the window
    # start, so the arrival covariance must not grow without bound.
    @test det(Symmetric(P)) < det(Symmetric(P0))

    # A frozen weight keeps no covariance — storing one would imply it
    # adapted.
    ef = HorizonEstimator(OF_M, s, Q, R; window = FixedHorizon(3),
                           arrival = FixedArrival(Matrix(inv(Symmetric(P0)))))
    stf = HorizonEstimatorState(copy(OF_X0))
    ctx = TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1))
    rd, _ = measure(s, initial_sensor_states(s), OF_M, OF_X0, ctx, NamedTuple())
    _, stf = step_estimator(ef, stf, Dict(:U_i => 0.0), rd, ctx)
    @test stf.arrival_cov === nothing

    # The smoothing update refuses rather than approximating: omitting its
    # double-counting correction would over-count the discarded data and
    # break the underbound (RMD Assumption 4.22) MHE stability rests on.
    @test_throws ArgumentError arrival_weight(SmoothingArrival(P0), st)

    # Dimension validation goes through the dispatched accessor, so a new
    # strategy cannot slip past an `isa` chain.
    @test arrival_matrix(FilteringArrival(P0)) == P0
    @test_throws DimensionMismatch HorizonEstimator(OF_M, s, Q, R;
        arrival = FilteringArrival(Matrix{Float64}(I, 3, 3)))
end

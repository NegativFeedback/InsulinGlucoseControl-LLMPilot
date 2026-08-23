# test/test_dual_control.jl — dual-control probe layer (wiring/selection only; information measure is stubbed).

using Test
using InsulinGlucoseControl
using LinearAlgebra
using Random

const DC_M = baked_hovorka((BW = 70.0,))
const DC_NAMES = state_names(DC_M)
const DC_X0D = Dict(:Q1 => 100.0, :Q2 => 100.0, :x1 => 0.0, :x2 => 0.0, :x3 => 0.0,
                    :s1 => 0.0, :s2 => 0.0, :I_t => 5.0, :G1 => 0.0, :G2 => 0.0)
dc_x0() = [DC_X0D[s] for s in DC_NAMES]
dc_lib(seed = 3) = random_waveform_library(DC_M; n_waveforms = 6, len = 4,
                                            rng = MersenneTwister(seed),
                                            scales = (1, 2, 4), base_amplitude = 2.0,
                                            informs_per_waveform = 2)
dc_iv() = InformationValue(DC_M, Dict(s => (s in (:Q1, :x1, :I_t) ? 1.0 : 0.1)
                                       for s in DC_NAMES))

@testset "waveform library" begin
    lib = dc_lib()

    @testset "passthrough is present and is the boundary element" begin
        # Without it the controller cannot choose NOT to probe, and a dual
        # controller that must always inject is not one.
        pt = lib.waveforms[findfirst(w -> w.label === PASSTHROUGH_LABEL, lib.waveforms)]
        @test all(iszero, pt.shape)
        @test isempty(pt.informs)
        @test information_reward(pt, 4, fill(99.0, length(DC_NAMES)), dc_iv(), DC_NAMES) == 0.0
        @test output_deviation_cost(DC_M, lib, pt, 4, dc_x0(), 5.0, [0.0], 0.0, 5.0,
                                     :G_t, 100.0) == 0.0
    end

    @testset "shapes are normalized and informs are real states" begin
        for w in lib.waveforms
            w.label === PASSTHROUGH_LABEL && continue
            @test isapprox(maximum(abs, w.shape), 1.0; rtol = 1e-12)
            @test all(s -> s in DC_NAMES, w.informs)
            @test length(unique(w.informs)) == length(w.informs)
        end
    end

    @testset "options enumerate waveform x scale, passthrough once" begin
        opts = library_options(lib)
        n_real = count(w -> w.label !== PASSTHROUGH_LABEL, lib.waveforms)
        @test length(opts) == n_real * length(lib.scales) + 1
        @test count(o -> o[1].label === PASSTHROUGH_LABEL, opts) == 1
    end

    @testset "amplitude is base x scale x shape" begin
        w = lib.waveforms[2]
        @test probe_amplitude(lib, w, 2, 1) ≈ lib.base_amplitude * 2 * w.shape[1]
        # Index beyond the shape clamps rather than erroring.
        @test isfinite(probe_amplitude(lib, w, 1, length(w.shape) + 5))
    end

    @testset "construction validates" begin
        @test_throws ArgumentError random_waveform_library(DC_M; n_waveforms = 0)
        @test_throws ArgumentError random_waveform_library(DC_M; len = 0)
        @test_throws ArgumentError random_waveform_library(DC_M; informs_per_waveform = 99)
        @test_throws ArgumentError random_waveform_library(DC_M; scales = (0, 1))
    end
end

@testset "information value and reward" begin
    @testset "a missing state value is an error, not a silent zero" begin
        # Defaulting would read as "never worth probing for", which is a
        # decision rather than a default.
        partial = Dict(s => 1.0 for s in DC_NAMES[1:end-1])
        @test_throws ArgumentError InformationValue(DC_M, partial)
        @test_throws ArgumentError InformationValue(DC_M, Dict(s => -1.0 for s in DC_NAMES))
    end

    @testset "reward is age x value over the informed states" begin
        iv = dc_iv()
        w = ProbeWaveform(:probe, [1.0], [:Q1])
        age = zeros(length(DC_NAMES))
        age[findfirst(==(:Q1), DC_NAMES)] = 50.0
        # value(:Q1) = 1.0, sqrt(scale=4) = 2  =>  50 * 1 * 2 = 100
        @test information_reward(w, 4, age, iv, DC_NAMES) ≈ 100.0
        @test information_reward(w, 1, age, iv, DC_NAMES) ≈ 50.0
        # A state this waveform does not inform contributes nothing.
        age2 = zeros(length(DC_NAMES))
        age2[findfirst(==(:G2), DC_NAMES)] = 50.0
        @test information_reward(w, 1, age2, iv, DC_NAMES) == 0.0
    end

    @testset "reward is concave in scale" begin
        # sqrt, not linear: a linear factor would make the largest scale win
        # almost always and the scale grid would be decorative.
        iv = dc_iv()
        w = ProbeWaveform(:probe, [1.0], [:Q1])
        age = fill(10.0, length(DC_NAMES))
        r1, r2, r4 = (information_reward(w, s, age, iv, DC_NAMES) for s in (1, 2, 4))
        @test r1 < r2 < r4
        @test r2 / r1 < 2.0        # doubling the scale does not double reward
    end
end

@testset "probe selection" begin
    lib, iv = dc_lib(), dc_iv()
    x0 = dc_x0()

    @testset "declines to probe when nothing is stale" begin
        w, sc, _, r, c = select_probe(DC_M, lib, iv, zeros(length(DC_NAMES)),
                                       x0, 5.0, [0.0], 0.0, 5.0;
                                       observable = :G_t, lambda = 1.0, u_max = 100.0)
        @test w.label === PASSTHROUGH_LABEL
        @test r == 0.0 && c == 0.0
    end

    @testset "probes when information is stale" begin
        w, _, _, r, _ = select_probe(DC_M, lib, iv, fill(20.0, length(DC_NAMES)),
                                      x0, 5.0, [0.0], 0.0, 5.0;
                                      observable = :G_t, lambda = 1.0, u_max = 100.0)
        @test w.label !== PASSTHROUGH_LABEL
        @test r > 0
    end

    @testset "targets the waveform that informs the stale state" begin
        # Only one library member informs :Q1 in this seed; a selector that
        # ignored the mapping would not reliably find it.
        age = zeros(length(DC_NAMES))
        age[findfirst(==(:Q1), DC_NAMES)] = 50.0
        w, _, _, _, _ = select_probe(DC_M, lib, iv, age, x0, 5.0, [0.0], 0.0, 5.0;
                                      observable = :G_t, lambda = 1.0, u_max = 100.0)
        @test :Q1 in w.informs
    end

    @testset "large lambda suppresses the probe" begin
        # The cost term is the design model's predicted output deviation, so a
        # large enough lambda must make probing not worth it.
        age = fill(20.0, length(DC_NAMES))
        _, sc_small, _, _, _ = select_probe(DC_M, lib, iv, age, x0, 5.0, [0.0], 0.0, 5.0;
                                             observable = :G_t, lambda = 0.0, u_max = 100.0)
        w_big, sc_big, _, _, _ = select_probe(DC_M, lib, iv, age, x0, 5.0, [0.0], 0.0, 5.0;
                                               observable = :G_t, lambda = 1e9, u_max = 100.0)
        @test w_big.label === PASSTHROUGH_LABEL || sc_big <= sc_small
    end

    @testset "cost is zero for passthrough and positive for a real probe" begin
        real_w = lib.waveforms[findfirst(w -> w.label !== PASSTHROUGH_LABEL, lib.waveforms)]
        c = output_deviation_cost(DC_M, lib, real_w, 4, x0, 5.0, [0.0], 0.0, 5.0,
                                   :G_t, 100.0)
        @test c > 0
    end
end

@testset "DualController" begin
    lib, iv = dc_lib(), dc_iv()
    x0 = dc_x0()
    inner = NMPCController(DC_M, 4, 5.0, 6.0)

    @testset "construction validates its preconditions" begin
        @test DualController(inner, DC_M, lib, iv) isa DualController
        # A library with no passthrough cannot express "do not probe".
        bad = WaveformLibrary([w for w in lib.waveforms if w.label !== PASSTHROUGH_LABEL],
                              lib.scales, lib.base_amplitude)
        @test_throws ArgumentError DualController(inner, DC_M, bad, iv)
        @test_throws ArgumentError DualController(inner, DC_M, lib, iv; observable = :nope)
    end

    @testset "runs closed loop and changes the trajectory" begin
        sensor = SensorModel(DC_M, [StateSensorConfig(:G_t, 5.0;
                                     noise_model = GaussianNoise(0.1))])
        act = ActuatorModel(DC_M, [ChannelActuatorConfig(:U_i)])
        mkest() = (UKFConfig(DC_M, sensor, scaled_covariance(DC_M, 0.01), reshape([0.01],1,1)),
                   UKFState(copy(x0), scaled_covariance(DC_M, 0.1)))
        patient = Patient(:dc, (BW = 70.0,), x0, :synthetic)
        prof = scenario(:single_meal).profile

        e1, es1 = mkest()
        dc = DualController(inner, DC_M, lib, iv; lambda = 1.0, u_max = 100.0)
        tr = simulate(DC_M, dc, DualControlState(NMPCState(4), length(DC_NAMES)),
                      sensor, act, e1, es1, patient, prof, (0.0, 60.0), 5.0;
                      rng = MersenneTwister(9), label = "dual")

        e2, es2 = mkest()
        tr0 = simulate(DC_M, inner, NMPCState(4), sensor, act, e2, es2,
                       patient, prof, (0.0, 60.0), 5.0;
                       rng = MersenneTwister(9), label = "nominal")

        @test all(isfinite, tr.y[:G_t])
        @test length(tr.t) == length(tr0.t)
        # The probe layer must actually do something, or none of the above is
        # being exercised.
        @test tr.u_actual[:U_i] != tr0.u_actual[:U_i]
        # ...and it must stay inside the actuator box; the probe is clamped
        # before the actuator sees it so prediction and command agree.
        @test all(0.0 .<= tr.u_actual[:U_i] .<= 100.0)
    end

    @testset "totalized budget: never delivers more than was commanded" begin
        # THE INVARIANT. Insulin actuation is one-directional, so a probe may
        # only REDISTRIBUTE what the nominal controller asked for. Two effects
        # broke this before the budget existed:
        #   * rectification — clamp(u_nom + probe, 0, u_max) destroys the
        #     negative half of an excursion, biasing the mean upward;
        #   * first-sample-only application — shape[1] is positive for most of
        #     the library, so applying only element 1 discards every
        #     compensating negative sample.
        # Together they nearly doubled mean insulin (5.07 -> 9.44) at
        # unchanged TIR. Neither is fixable by picking nicer waveforms.
        sensor = SensorModel(DC_M, [StateSensorConfig(:G_t, 5.0;
                                     noise_model = GaussianNoise(0.1))])
        est = UKFConfig(DC_M, sensor, scaled_covariance(DC_M, 0.01), reshape([0.01],1,1))
        estate = UKFState(copy(x0), scaled_covariance(DC_M, 0.1))
        prof = scenario(:single_meal).profile
        dfore = tt -> [meal_rate(prof, tt)]
        dc = DualController(inner, DC_M, lib, iv; lambda = 1.0, u_max = 100.0)

        st = DualControlState(NMPCState(4), length(DC_NAMES))
        sst = Dict(sy => SensorState(-Inf, 0.0, nothing) for sy in sensed_names(sensor))
        x = copy(x0); rng = MersenneTwister(9)
        worst_excess = -Inf
        for k in 0:11
            t = 5.0 * k
            ctx = TickContext(t, 5.0, dfore; rng = rng)
            rd, sst = measure(sensor, sst, DC_M, x, ctx, NamedTuple())
            x̂, estate = step_estimator(est, estate, Dict(:U_i => 0.0), rd,
                                        TickContext(t - 5.0, 5.0, dfore; rng = rng))
            u, st = step_control(dc, st, est, x, x̂, rd, ctx)
            ps = probe_summary(st)

            @test u >= 0.0                      # one-directional actuator
            @test ps.budget >= 0.0              # allowance never goes negative
            @test ps.excess <= 1e-9             # THE invariant
            worst_excess = max(worst_excess, ps.excess)

            x = advance(DC_M, x, [u], dfore(t), t, 5.0)
        end
        @test worst_excess <= 1e-9
        final = probe_summary(st)
        @test final.total_delivered <= final.total_commanded + 1e-9
    end

    @testset "budget gates the scale: no allowance means no upward probe" begin
        # With an empty budget the selector may not offer any option whose
        # first sample exceeds nominal — it is filtered out before scoring,
        # not selected and then clamped, so the score always describes a probe
        # that can actually be delivered.
        age = fill(50.0, length(DC_NAMES))
        w_free, sc_free, _, _, _ = select_probe(DC_M, lib, iv, age, x0, 5.0, [0.0], 0.0, 5.0;
                                                 observable = :G_t, lambda = 1.0,
                                                 u_max = 100.0, u_cap = Inf)
        w_broke, sc_broke, _, _, _ = select_probe(DC_M, lib, iv, age, x0, 5.0, [0.0], 0.0, 5.0;
                                                   observable = :G_t, lambda = 1.0,
                                                   u_max = 100.0, u_cap = 5.0)
        # Under a hard cap at nominal, whatever is chosen must not exceed it.
        @test 5.0 + probe_amplitude(lib, w_broke, sc_broke, 1) <= 5.0 + 1e-9
        # ...and the unconstrained choice was allowed to exceed it, or the
        # test proves nothing.
        @test sc_free >= sc_broke
    end

    @testset "state carries age and reports what was chosen" begin
        st = DualControlState(NMPCState(4), length(DC_NAMES))
        @test length(st.age) == length(DC_NAMES)
        @test all(iszero, st.age)
        s = probe_summary(st)
        @test s.label === PASSTHROUGH_LABEL
        @test haskey(pairs(s), :reward) && haskey(pairs(s), :cost)
        @test s.budget == 0.0 && s.total_commanded == 0.0 && s.excess == 0.0
    end
end

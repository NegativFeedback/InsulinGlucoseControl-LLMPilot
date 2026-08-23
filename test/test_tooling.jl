# test/test_tooling.jl — reproducibility (StableRNGs), allocations, doctests.

using Test
using InsulinGlucoseControl
using LinearAlgebra, Random
using StableRNGs
using AllocCheck

const TL_M  = baked_hovorka((BW = 70.0,))
const TL_NM = state_names(TL_M)
const TL_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                    :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[s] for s in TL_NM]

@testset "reproducibility with a version-stable RNG" begin
    s = SensorModel(TL_M, [StateSensorConfig(:G_t, 5.0;
                            noise_model = GaussianNoise(0.1))])
    a = ActuatorModel(TL_M, [ChannelActuatorConfig(:U_i)])
    c = NMPCController(TL_M, 4, 5.0, 6.0)
    e = UKFConfig(TL_M, s, scaled_covariance(TL_M, 0.01), 0.01 * Matrix(I, 1, 1))
    run(rng) = simulate(TL_M, c, NMPCState(4), s, a, e,
                        UKFState(copy(TL_X0), scaled_covariance(TL_M, 0.1)),
                        Patient(:tl, (BW = 70.0,), TL_X0, :synthetic),
                        scenario(:single_meal).profile,
                        (0.0, 120.0), 5.0; rng = rng)

    # Same seed, same stream, same trace — the strong claim.
    @test run(StableRNG(42)).y[:G_t] == run(StableRNG(42)).y[:G_t]
    @test run(StableRNG(42)).y[:G_t] != run(StableRNG(43)).y[:G_t]

    # Sensor noise is where the stream actually enters, so check it directly.
    draw(rng) = [sample_noise(GaussianNoise(1.0), nothing,
                              TickContext(0.0, 5.0, t -> [0.0]; rng = rng))[1]
                 for _ in 1:8]
    @test draw(StableRNG(7)) == draw(StableRNG(7))
    @test draw(StableRNG(7)) != draw(StableRNG(8))
end

@testset "allocation behaviour on the hot path" begin
    # `advance` runs once per tick per horizon step per cost evaluation —
    # tens of thousands of times in a single MPC solve. It is the one
    # function where allocation is a design property rather than a detail,
    # and the baked path exists precisely to keep it predictable.
    #
    # NOT `@check_allocs`, which demands provably zero allocation: `advance`
    # returns a fresh state vector by contract, so it allocates by design
    # and always will. What matters is that the amount is BOUNDED and does
    # not grow — a regression here means something started boxing.
    u = [0.0]; d = [0.0]
    advance(TL_M, TL_X0, u, d, 0.0, 5.0)              # compile first
    bytes = @allocated advance(TL_M, TL_X0, u, d, 0.0, 5.0)
    @test bytes > 0                                    # it does allocate: the result
    @test bytes < 4096                                 # bounded, and small
    @info "advance allocation" bytes

    # Ten calls should allocate ~10x one call, NOT more. Super-linear growth
    # is the signature of accumulating state or a type instability that
    # only shows up under repetition.
    ten = @allocated (for _ in 1:10; advance(TL_M, TL_X0, u, d, 0.0, 5.0); end)
    @test ten < 12 * bytes

    # AllocCheck's static analysis, applied where zero allocation IS the
    # claim: `iob_fraction` is scalar arithmetic on immutable inputs.
    @test isempty(AllocCheck.check_allocs(iob_fraction, (LinearIOB, Float64)))
    @test isempty(AllocCheck.check_allocs(iob_fraction, (ExponentialIOB, Float64)))
    # And where it is NOT the claim, say so rather than pretend: `iob` sums
    # over a history vector and is expected to be allocation-free only
    # because the sum is over a concrete vector — assert it, since a boxed
    # element type would silently make every dose slower.
    @test isempty(AllocCheck.check_allocs(iob,
        (LinearIOB, Vector{Tuple{Float64,Float64}}, Float64)))
end

@testset "documentation examples in docstrings execute" begin
    # DOCTESTS, run through Documenter against the live module. A docstring
    # example that has never run is the same failure class the 23 wrong
    # signatures in the usage guide were: documentation asserting something
    # about an API without checking.
    #
    # Gated on Documenter being loadable rather than made a hard test
    # dependency: it pulls a large tree, and this machine is memory-bound.
    doc = Base.identify_package("Documenter")
    if doc === nothing
        @info "Documenter not available; doctests skipped"
        @test true
    else
        Documenter = Base.require(doc)
        # `doctest` throws on failure, so a clean return is the assertion.
        Documenter.doctest(InsulinGlucoseControl; manual = false)
        @test true
    end
end

@testset "constructors consult the tuned-defaults registry" begin
    # THE REGISTRY HAD FIVE POPULATED ENTRIES AND NOTHING READ THEM. Every
    # constructor used its own literal, so the tuning results committed to
    # this repository had no effect unless a caller looked them up by hand.
    # These assertions are what make "tuned default" mean something.
    m = TL_M
    s = SensorModel(m, [StateSensorConfig(:G_t, 5.0)])

    e = tuned_defaults(:apid, m)
    @test e !== nothing
    @test APIDController(m, 6.0, 5.0).Kp == e.params.Kp     # 3-arg form
    @test APIDController(m, 6.0, 5.0).Ki == e.params.Ki
    # An explicit argument still wins — a default that cannot be overridden
    # is a constant.
    @test APIDController(m, 0.9, 0.1, 0.2, 6.0, 5.0).Kp == 0.9

    en = tuned_defaults(:nmpc, m)
    @test NMPCController(m, 6, 5.0, 6.0).stage_cost.Q_cost == en.params.Q_cost
    @test NMPCController(m, 6, 5.0, 6.0; Q_cost = 7.0).stage_cost.Q_cost == 7.0

    # Two-argument filters: Q and R from the tuned scales.
    @test UKFConfig(m, s) isa AbstractEstimator
    @test EKFConfig(m, s) isa AbstractEstimator
    eu = tuned_defaults(:ukf, m)
    @test UKFConfig(m, s).Q ≈ scaled_covariance(m, eu.params.Q_scale)

    # `tuned_or` falls back rather than substituting another model's gains.
    @test tuned_or(:apid, m, :not_a_key, 42.0) == 42.0
    @test tuned_or(:no_such_component, m, :Kp, 42.0) == 42.0
end

@testset "therapy defaults are rule-derived and declare their provenance" begin
    t = default_therapy(TL_M)
    # PROVENANCE TRACKS THE REGISTRY, and this used to assert
    # `:weight_based_rule` unconditionally -- true only while no
    # `:basal_bolus` entry existed. Tying it to the lookup keeps the
    # assertion meaningful whether or not the component has been tuned,
    # which is the property that actually matters: a caller must be able to
    # tell which one it got.
    @test t.provenance === (tuned_defaults(:basal_bolus, TL_M) === nothing ?
                            :weight_based_rule : :tuned)
    # 0.55 U/kg/day for a 70 kg subject.
    @test t.total_daily_dose ≈ 0.55 * 70.0
    # The 500 and 1800 rules, and the basal half of TDD.
    # The 500 and 1800 rules, and the basal half of TDD -- up to whatever
    # multiplier the registry holds, which is 1.0 when untuned.
    bs = tuned_or(:basal_bolus, TL_M, :basal_scale, 1.0)
    cs = tuned_or(:basal_bolus, TL_M, :carb_scale, 1.0)
    fs = tuned_or(:basal_bolus, TL_M, :correction_scale, 1.0)
    @test t.carb_ratio ≈ (500.0 / t.total_daily_dose) * cs
    @test t.correction_factor ≈ mgdl_to_mmol(1800.0 / t.total_daily_dose) * fs
    @test t.basal_rate ≈ 0.5 * t.total_daily_dose / 1440.0 * 1000.0 * bs

    # SCALES WITH BODY WEIGHT, and this is the assertion that caught the
    # regression. `default_therapy` consults the tuned registry, and
    # `model_key` deliberately excludes patient parameters -- so when the
    # registry briefly held ABSOLUTE tuned settings, every body weight got
    # the same basal rate and these three comparisons collapsed to
    # equalities. Tuning now supplies dimensionless MULTIPLIERS, which
    # compose with the rules instead of replacing them.
    h = default_therapy(baked_hovorka((BW = 100.0,)))
    @test h.basal_rate > t.basal_rate          # bigger person, more insulin
    @test h.carb_ratio < t.carb_ratio          # fewer grams covered per unit
    @test h.correction_factor < t.correction_factor
    # The ratios are exactly the weight ratio, tuned or not: a multiplier
    # cancels. An absolute override would not cancel, which is what makes
    # this the sharp form of the check.
    @test h.basal_rate / t.basal_rate ≈ 100.0 / 70.0
    @test h.carb_ratio / t.carb_ratio ≈ 70.0 / 100.0
    @test h.correction_factor / t.correction_factor ≈ 70.0 / 100.0

    # An explicit TDD overrides the weight estimate.
    @test default_therapy(TL_M; total_daily_dose = 50.0).total_daily_dose == 50.0
    @test_throws ArgumentError default_therapy(TL_M; total_daily_dose = 0.0)

    # One-argument construction now works, and explicit still wins.
    @test BasalBolusController(TL_M) isa AbstractController
    @test BasalBolusController(TL_M; basal_rate = 99.0).basal_rate == 99.0
end

@testset "AllocCheck on the therapy-defaults path" begin
    # `iob_fraction` is called once per bolus per tick inside the dosing
    # law, so it is on the hot path in the same sense `advance` is.
    @test isempty(AllocCheck.check_allocs(iob_fraction, (BiexponentialIOB, Float64)))
    # `announced_carbs` runs every tick of every basal-bolus run.
    p = AnnouncementProfile([MealAnnouncement(60.0, 40.0)])
    announced_carbs(p, 0.0, 5.0)
    @test (@allocated announced_carbs(p, 0.0, 5.0)) < 256
end

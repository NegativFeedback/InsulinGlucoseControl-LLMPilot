# test/test_basal_bolus.jl — clinical baseline, IOB, and meal announcement.

using Test
using InsulinGlucoseControl
using LinearAlgebra, Random

const BB_M  = baked_hovorka((BW = 70.0,))
const BB_NM = state_names(BB_M)
const BB_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                    :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[s] for s in BB_NM]
bb_sensor() = SensorModel(BB_M, [StateSensorConfig(:G_t, 5.0;
                           noise_model = GaussianNoise(0.1))])

@testset "IOB curves" begin
    for m in (LinearIOB(240.0), ExponentialIOB(55.0), BiexponentialIOB(20.0, 70.0))
        @test iob_fraction(m, -5.0) == 0.0        # a future bolus is not on board
        @test iob_fraction(m, 1e6) == 0.0         # everything decays
        @test all(0.0 <= iob_fraction(m, e) <= 1.0 for e in 0.0:5.0:600.0)
    end
    # Monotone decay for the two decaying curves.
    for m in (LinearIOB(240.0), ExponentialIOB(55.0))
        vals = [iob_fraction(m, e) for e in 0.0:5.0:300.0]
        @test issorted(vals; rev = true)
        @test iob_fraction(m, 0.0) == 1.0
    end
    # The biexponential RISES then falls, which is its whole point, so it
    # starts at zero and peaks at exactly 1 — the normalisation is what
    # makes "fraction" mean something.
    bx = BiexponentialIOB(20.0, 70.0)
    @test iob_fraction(bx, 0.0) == 0.0
    @test maximum(iob_fraction(bx, e) for e in 0.0:0.1:400.0) ≈ 1.0 atol = 1e-4

    @test_throws ArgumentError LinearIOB(0.0)
    @test_throws ArgumentError ExponentialIOB(-1.0)
    # Equal time constants give an identically zero curve, which would
    # disable IOB accounting while looking like a configuration choice.
    @test_throws ArgumentError BiexponentialIOB(50.0, 50.0)
    @test_throws ArgumentError BiexponentialIOB(70.0, 20.0)

    # Superposition: two boluses on board sum.
    m = LinearIOB(240.0)
    @test iob(m, Tuple{Float64,Float64}[], 0.0) == 0.0
    @test iob(m, [(0.0, 2.0)], 120.0) ≈ 1.0
    @test iob(m, [(0.0, 2.0), (120.0, 2.0)], 120.0) ≈ 3.0
end

@testset "meal announcement is separate from the meal" begin
    p = AnnouncementProfile([MealAnnouncement(60.0, 40.0)])
    # HALF-OPEN: counted once, in the tick it lands in, never twice.
    @test announced_carbs(p, 60.0, 5.0) == 40.0
    @test announced_carbs(p, 55.0, 5.0) == 0.0
    @test announced_carbs(p, 65.0, 5.0) == 0.0
    @test announced_carbs(AnnouncementProfile(), 60.0, 5.0) == 0.0
    @test_throws ArgumentError MealAnnouncement(60.0, -1.0)

    # The announcement and the disturbance are allowed to disagree — that
    # is the capability this type exists for.
    ate  = STANDARD_SCENARIOS[:small_meal].profile
    said = AnnouncementProfile([MealAnnouncement(60.0, 40.0)])
    @test announced_carbs(said, 60.0, 5.0) != ate.meals[1].carb_mass
end

@testset "basal-bolus dosing" begin
    s = bb_sensor()
    mk(; kw...) = BasalBolusController(BB_M; basal_rate = 10.0, carb_ratio = 10.0,
                                        correction_factor = 2.0,
                                        target_glucose = 6.0, kw...)
    @test mk() isa AbstractController
    # CHANGED 2026-08-09: therapy settings were REQUIRED, on the argument
    # that a plausible default would silently become the "standard care"
    # arm. The concern was real, the remedy wrong — the answer is defaults
    # whose PROVENANCE IS RECOVERABLE. They now come from the tuned registry
    # or the published weight-based rules, and `default_therapy` says which.
    @test BasalBolusController(BB_M) isa AbstractController
    @test BasalBolusController(BB_M; basal_rate = 10.0) isa AbstractController
    @test default_therapy(BB_M).provenance in (:tuned, :weight_based_rule)
    @test_throws ArgumentError BasalBolusController(BB_M; basal_rate = -1.0,
        carb_ratio = 10.0, correction_factor = 2.0, target_glucose = 6.0)
    @test_throws ArgumentError BasalBolusController(BB_M; basal_rate = 10.0,
        carb_ratio = 0.0, correction_factor = 2.0, target_glucose = 6.0)

    est = EKFConfig(BB_M, s, scaled_covariance(BB_M, 0.01), 0.01 * Matrix(I, 1, 1))
    g0  = observable_value(BB_M, :G_t, BB_X0)
    y   = SensorReading(Dict(:G_t => g0), [:G_t], Symbol[])

    # With nothing announced, output is exactly the basal rate.
    c = mk()
    u, st = step_control(c, initial_state(c), est, BB_X0, copy(BB_X0), y,
                          TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1)))
    @test u == 10.0
    @test isempty(st.bolus_history)

    # On an announced meal the dose exceeds basal, and the bolus is recorded.
    # u_max IS RAISED DELIBERATELY. A 4 U bolus spread over a 5-minute tick
    # is 800 mU/min, so the default u_max of 100 clips it to a third of the
    # basal-plus-bolus dose without saying so. See the controller docstring.
    ca = mk(announcements = AnnouncementProfile([MealAnnouncement(0.0, 40.0)]),
            u_max = 1e6)
    ua, sa = step_control(ca, initial_state(ca), est, BB_X0, copy(BB_X0), y,
                           TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1)))
    @test ua > 10.0
    @test length(sa.bolus_history) == 1

    # UNITS. carb_ratio is in international units; the channel is mU/min.
    # 40 g at 10 g/U is 4 U = 4000 mU over a 5-minute tick = 800 mU/min on
    # top of basal. Without the conversion this was 0.8, i.e. 1000x too
    # small, and the controller looked like it was barely dosing.
    @test ua ≈ 10.0 + 4000.0 / 5.0 + max(0.0, g0 - 6.0) / 2.0 * 1000.0 / 5.0
    # units_per_U = 1.0 for a model whose channel is already in U/min.
    c1 = mk(announcements = AnnouncementProfile([MealAnnouncement(0.0, 40.0)]),
            units_per_U = 1.0, u_max = 1e6)
    u1, _ = step_control(c1, initial_state(c1), est, BB_X0, copy(BB_X0), y,
                          TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1)))
    @test (ua - 10.0) ≈ 1000.0 * (u1 - 10.0)

    # IOB SUPPRESSES A SECOND DOSE. This is the stacking guard.
    seeded = BasalBolusState([(0.0, 100.0)])        # a huge bolus just given
    u2, _ = step_control(ca, seeded, est, BB_X0, copy(BB_X0), y,
                          TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1)))
    @test u2 == 10.0                                 # bolus fully suppressed
    @test current_iob(ca, seeded, 0.0) ≈ 100.0

    # THE DEFAULT u_max CLIPS BOLUSES, and silently. Asserted so the trap
    # is recorded rather than rediscovered: with u_max at its default the
    # same announced meal saturates instead of dosing its arithmetic value.
    cdef = mk(announcements = AnnouncementProfile([MealAnnouncement(0.0, 40.0)]))
    udef, _ = step_control(cdef, initial_state(cdef), est, BB_X0, copy(BB_X0), y,
                            TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1)))
    @test udef == 100.0          # saturated, not the arithmetic dose
    @test udef < ua

    # Output is clamped to the actuator box.
    csmall = mk(announcements = AnnouncementProfile([MealAnnouncement(0.0, 500.0)]),
                u_max = 50.0)
    u3, _ = step_control(csmall, initial_state(csmall), est, BB_X0, copy(BB_X0), y,
                          TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1)))
    @test u3 == 50.0
end

@testset "announcing a meal beats not announcing it" begin
    # THE BASELINE'S REASON TO EXIST. If announcement made no measurable
    # difference the channel would be decorative — and it silently was,
    # until the unit conversion was fixed.
    s = bb_sensor()
    est = UKFConfig(BB_M, s, scaled_covariance(BB_M, 0.01), 0.01 * Matrix(I, 1, 1))
    a = ActuatorModel(BB_M, [ChannelActuatorConfig(:U_i)])
    ate = STANDARD_SCENARIOS[:small_meal].profile
    run(c) = simulate(BB_M, c, initial_state(c), s, a, est,
                      UKFState(copy(BB_X0), scaled_covariance(BB_M, 0.1)),
                      Patient(:bb, (BW = 70.0,), BB_X0, :synthetic), ate,
                      (0.0, 480.0), 5.0; rng = MersenneTwister(1))
    base(; kw...) = BasalBolusController(BB_M; basal_rate = 10.0, carb_ratio = 10.0,
                                          correction_factor = 2.0,
                                          target_glucose = 6.0, kw...)
    tr_un  = run(base())
    tr_ann = run(base(announcements =
                      AnnouncementProfile([MealAnnouncement(60.0, 60.0)])))
    m_un  = metrics_report(tr_un;  target = 6.0)[:mean_glucose]
    m_ann = metrics_report(tr_ann; target = 6.0)[:mean_glucose]
    @test isfinite(m_un) && isfinite(m_ann)
    @test m_ann < m_un
    @test total_insulin(tr_ann) > total_insulin(tr_un)
    @info "basal-bolus: announced vs unannounced" unannounced=m_un announced=m_ann
end

@testset "fault taxonomy: truncate and offset, on any signal" begin
    ctx = TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1))
    # Truncate forces zero; offset shifts by a CONSTANT (never accumulating).
    @test apply_fault(TruncateFault(), 7.5, nothing, ctx)[1] == 0.0
    @test apply_fault(OffsetFault(2.0), 7.5, nothing, ctx)[1] == 9.5
    @test apply_fault(OffsetFault(-2.0), 7.5, nothing, ctx)[1] == 5.5
    # An offset does NOT accumulate — that is what distinguishes it from a
    # drift, and reporting one as the other misstates how long the fault
    # has been present.
    v, st = 7.5, nothing
    for _ in 1:5; v, st = apply_fault(OffsetFault(1.0), v, st, ctx); end
    @test v == 7.5 + 5.0                       # five applications, five offsets
    d, ds = 7.5, initial_fault_state(DriftFault(1.0))
    d1, ds = apply_fault(DriftFault(1.0), d, ds, ctx)
    d2, _  = apply_fault(DriftFault(1.0), d, ds, ctx)
    @test (d2 - d) > (d1 - d)                   # drift accumulates

    @test_throws ArgumentError TruncateFault(probability = 1.5)
    @test_throws ArgumentError OffsetFault(Inf)
    # A probabilistic truncation sometimes passes the value through.
    kept = count(_ -> apply_fault(TruncateFault(0.5), 7.5, nothing, ctx)[1] == 7.5,
                 1:400)
    @test 0 < kept < 400

    # THE ACTUATOR SLOT IS NOW READ. `delivery_fault` existed on
    # ChannelActuatorConfig and was never applied: a channel configured with
    # a TruncateFault delivered its full commanded rate. This is the
    # regression test for that.
    m = baked_hovorka((BW = 70.0,))
    mk(f) = (ActuatorModel(m, [ChannelActuatorConfig(:U_i; delivery_fault = f)]),
             Dict{Symbol,ActuatorState}(:U_i => ActuatorState(nothing, nothing)))
    a0, s0 = mk(NoFault());      @test deliver(a0, s0, Dict(:U_i => 10.0), ctx)[1][:U_i] == 10.0
    a1, s1 = mk(TruncateFault()); @test deliver(a1, s1, Dict(:U_i => 10.0), ctx)[1][:U_i] == 0.0
    a2, s2 = mk(OffsetFault(-2.0)); @test deliver(a2, s2, Dict(:U_i => 10.0), ctx)[1][:U_i] == 8.0
end

@testset "missing models refuse, with citations" begin
    # A gap recorded only in prose is a gap nobody trips over. Each of
    # these throws naming the model, its source, and what filling it needs.
    stubs = (VisentinCircadianModel, RoyParkerExerciseModel, JacobsExerciseModel,
             DeichmannExerciseModel, KanderianMVPModel, UVAPadovaFullModel,
             OpenAPSController)
    for T in stubs
        err = try; T(); nothing; catch e; e end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("DECLARED STUB", msg)
        @test occursin("Source:", msg)      # who published it
        @test occursin("To fill:", msg)     # what it would take
    end
    # Every stub whose reference is present names a bib key; a stub whose
    # reference is absent says so instead of citing a key that does not
    # resolve. That distinction is the point of the register, and it is
    # checked by behaviour rather than by naming which stub is which --
    # `jacobsIncorporating2015` arrived in refs.bib on 2026-08-12 and this
    # test had hardcoded Jacobs as the absent one.
    for T in (JacobsExerciseModel, RoyParkerExerciseModel, DeichmannExerciseModel)
        @test occursin("[", sprint(showerror, try; T(); catch e; e end))
    end
    @test all(T -> T <: AbstractMissingModel, stubs)
end

@testset "missing architectures refuse, with citations" begin
    # RunToRunController was here until 2026-08-09 and is now IMPLEMENTED
    # (src/control/run_to_run.jl). Promoting a stub means removing it from
    # this list; the API conformance guard caught the half-done state.
    # MCMCTwinning was here until 2026-08-10 and is now IMPLEMENTED
    # (src/sysid/mcmc.jl), as RunToRunController was before it. Promoting a
    # stub means removing it from this list.
    arch = (SlidingModeController, FuzzyLogicController,
            HInfinityController, ReinforcementLearningController,
            ParticleMCMC, GymEnvironment, DigitalTwinReplay,
            PublishedVirtualCohort)
    for T in arch
        err = try; T(); nothing; catch e; e end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("DECLARED STUB", msg) && occursin("To fill:", msg)
    end
    @test all(T -> T <: AbstractMissingArchitecture, arch)
    # The two with NO reference selected say so rather than citing nothing.
    for T in (ParticleMCMC,)
        @test occursin("NOT IN docs/src/refs.bib",
                       sprint(showerror, try; T(); catch e; e end))
    end
    # Ones with references present name a key.
    for (T, key) in ((DigitalTwinReplay, "capponReplayBG2023"),
                     (GymEnvironment, "simglucose"),
                     (SlidingModeController, "khodaeiPhysiological2019"))
        @test occursin(key, sprint(showerror, try; T(); catch e; e end))
    end
end

@testset "every stub cited in the register names a real bib key" begin
    # Guards against the failure this register exists to prevent: a stub
    # advertising a citation the bibliography does not contain.
    bib = read(joinpath(dirname(@__DIR__), "docs", "src", "refs.bib"), String)
    for key in ("royDynamic2007", "deichmannModel2023", "visentinUVA2018d",
                "kanderianIdentification2009", "visentinUniversity2014",
                "openaps", "zhouDesign2022", "schmitzerEfficient2021",
                "loopinsight1", "glucosym", "capponReplayBG2023", "simglucose",
                "khodaeiPhysiological2019")
        @test occursin(key, bib) || error("refs.bib has no entry `$key`, but " *
                                          "a stub or document cites it")
    end
end

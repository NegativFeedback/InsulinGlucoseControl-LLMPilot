# test/test_scenarios.jl — standardised test conditions (resolve vs hand-written literal).

using Test
using InsulinGlucoseControl

const SC_MODELS = ("hovorka" => baked_hovorka((BW = 70.0,)),
                   "bergman" => baked_bergman(),
                   "uva_padova" => baked_uva_padova())

@testset "standard scenarios" begin

    @testset "EQUIVALENCE: resolve reproduces the CANONICAL table" begin
        # THIS COMPARED AGAINST A SECOND HAND-WRITTEN COPY of the fasting
        # state, which is the duplication `FASTING_STATE_MMOL` exists to
        # remove — the same values once lived in 13 separate test files.
        # The copy went stale the moment the table did: deriving the fasting
        # states from each model's own equilibrium (2026-08-15) changed
        # every value, and this test failed for all five scenarios while
        # asserting the OLD, non-equilibrium numbers were correct.
        #
        # The intent is worth keeping — `resolve` must not invent an initial
        # state — but it is checked against the single source rather than
        # against a duplicate that has to be maintained in lockstep.
        for (_, m) in SC_MODELS
            want = [Float64(FASTING_STATE_MMOL[s]) for s in state_names(m)]
            for name in scenario_names()
                @test resolve(scenario(name), m).x0 == want
            end
        end
    end

    @testset "every scenario resolves against every model" begin
        for (label, m) in SC_MODELS, name in scenario_names()
            r = resolve(scenario(name), m)
            @test length(r.x0) == length(state_names(m))
            @test all(isfinite, r.x0)
            @test r.tspan[2] > r.tspan[1]
            @test r.dt > 0
            @test r.seed == scenario(name).seed     # reproducible by name alone
        end
    end

    @testset "units are resolved per model, not assumed" begin
        h, b = baked_hovorka((BW = 70.0,)), baked_bergman()
        rh, rb = resolve(scenario(:single_meal), h), resolve(scenario(:single_meal), b)
        @test rh.target ≈ 6.0                       # mmol/L
        @test rb.target ≈ 6.0 * MGDL_PER_MMOL_GLUCOSE
        @test rh.band == (3.9, 10.0)
        @test rb.band[1] > 60 && rb.band[2] > 170   # mg/dL band
        # The SAME challenge, two unit systems — not two challenges.
        @test scenario(:single_meal).target_mmol == 6.0
    end

    @testset "an unmapped state is refused, not defaulted to zero" begin
        # Defaulting silently would put a glucose compartment at 0 and the
        # first integration step would divide by zero concentration.
        # The good path must NOT throw — asserted plainly rather than by
        # wrapping it in @test_throws, which is what this line did first
        # and which asserted the opposite of what was meant.
        @test resolve(scenario(:fasting), baked_hovorka((BW = 70.0,))) !== nothing
        saved = copy(FASTING_STATE_MMOL)
        try
            delete!(FASTING_STATE_MMOL, :Q1)
            err = try; resolve(scenario(:fasting), baked_hovorka((BW = 70.0,)))
                  catch e; e end
            @test err isa ArgumentError
            @test occursin("Q1", err.msg)
            @test occursin("FASTING_STATE_MMOL", err.msg)   # says how to fix it
        finally
            merge!(FASTING_STATE_MMOL, saved)
        end
    end

    @testset "hypo start lowers glucose only" begin
        h = baked_hovorka((BW = 70.0,))
        base = resolve(scenario(:hypo_recovery), h)
        low  = resolve(scenario(:hypo_recovery), h; hypo = true)
        gl = [i for (i,s) in pairs(state_names(h)) if s in (:Q1, :Q2)]
        # Two properties, two assertions — not one per state index.
        @test all(i -> low.x0[i] < base.x0[i], gl)          # glucose lowered
        rest = setdiff(eachindex(base.x0), gl)
        @test low.x0[rest] == base.x0[rest]                 # insulin untouched
    end

    @testset "the scenario set spans distinct challenges" begin
        @test length(scenario_names()) >= 5
        # Meal counts and spans genuinely differ — a set of near-identical
        # scenarios would give false confidence in coverage.
        counts = [length(scenario(n).profile.meals) for n in scenario_names()]
        spans  = [scenario(n).tspan[2] for n in scenario_names()]
        @test 0 in counts && maximum(counts) >= 3
        @test length(unique(spans)) >= 3
        for n in scenario_names()
            @test !isempty(scenario(n).description)   # each explains itself
            # Meal start times must be distinct from durations — the slot
            # confusion fixed three times in this codebase.
            for m in scenario(n).profile.meals
                @test m.start_time != m.duration || m.start_time == 0.0
            end
        end
    end

    @testset "PROVENANCE: every scenario declares where it came from" begin
        # Added after the question "are these from the literature?" was
        # asked and the answer was no. A result from an invented protocol
        # and one from a published protocol look identical in a table; the
        # provenance field is what keeps them distinguishable.
        for n in scenario_names()
            sc = scenario(n)
            @test sc.provenance in SCENARIO_PROVENANCES
            # ALL are currently :invented. When one is transcribed from
            # patekSilico2009 this assertion should be relaxed for it
            # DELIBERATELY, not incidentally.
            @test sc.provenance === :invented
            w = scenario_provenance_warning(sc)
            @test w !== nothing
            @test occursin("NOT a published protocol", w)
            @test occursin("patekSilico2009", w)     # names the standard
        end
    end

    @testset "a literature scenario would carry no warning" begin
        # The mechanism must actually distinguish, not warn unconditionally.
        lit = StandardScenario(:demo, DisturbanceProfile(MealSignal[]),
                                (0.0, 60.0), 5.0, 6.0, UInt32(1), :literature,
                                "hypothetical transcribed protocol")
        @test scenario_provenance_warning(lit) === nothing
        # The backward-compatible constructor defaults to :invented, which
        # is the honest default for anything constructed without saying.
        undeclared = StandardScenario(:demo2, DisturbanceProfile(MealSignal[]),
                                       (0.0, 60.0), 5.0, 6.0, UInt32(1), "no provenance given")
        @test undeclared.provenance === :invented
    end

    @testset "unknown names list the known ones" begin
        err = try; scenario(:not_a_scenario); nothing; catch e; e end
        @test err isa ArgumentError
        @test occursin("single_meal", err.msg)
    end

    @testset "meal_rate interpolates correctly at dt boundaries — P1.5" begin
        # DisturbanceProfile is a rate pulse ZOH: meal_rate should be carb_mass/duration
        # inside [start_time, start_time+duration) and 0.0 outside, stable at dt boundaries
        dt = 5.0
        for name in scenario_names()
            sc = scenario(name)
            prof = sc.profile
            # Check each meal's window
            for m in prof.meals
                # just before start
                @test meal_rate(prof, m.start_time - 1e-9) ≈ 0.0 atol=1e-9
                # at start
                @test meal_rate(prof, m.start_time) ≈ m.carb_mass / m.duration atol=1e-9
                # at dt boundary inside window
                @test meal_rate(prof, m.start_time + dt) ≈ m.carb_mass / m.duration atol=1e-9
                # just before end
                @test meal_rate(prof, m.start_time + m.duration - 1e-9) ≈ m.carb_mass / m.duration atol=1e-9
                # at end (exclusive)
                @test meal_rate(prof, m.start_time + m.duration) ≈ 0.0 atol=1e-9
                @test meal_rate(prof, m.start_time + m.duration + 1e-9) ≈ 0.0 atol=1e-9
            end
            # Outside any meal, rate is 0
            if isempty(prof.meals)
                @test meal_rate(prof, 0.0) ≈ 0.0 atol=1e-9
                @test meal_rate(prof, 100.0) ≈ 0.0 atol=1e-9
            end
        end
        # Also check resolve'd profile matches scenario profile
        h = baked_hovorka((BW=70.0,))
        r = resolve(scenario(:single_meal), h)
        @test r.profile.meals == scenario(:single_meal).profile.meals
        @test r.tspan == scenario(:single_meal).tspan
        @test r.dt == scenario(:single_meal).dt
    end
end

@testset "fasting states are equilibria at the stated glucose" begin
    # THE GUARD THAT WAS MISSING. `FASTING_STATE_MMOL` previously held
    # values written as though every glucose state were a concentration.
    # Two models store glucose as a MASS, so Hovorka opened every run at
    # 8.93 mmol/L (hyperglycaemic) and UVA/Padova at 58.5 mg/dL
    # (hypoglycaemic), with zero insulin on board. Nothing checked it, and
    # the resulting transient read as physiology.
    #
    # Asserting the RESIDUAL is what makes this meaningful: a state that
    # merely reports the right glucose can still be far from stationary in
    # its other coordinates, which produces the same misleading transient.
    for (mk, m, tol) in ((:hovorka,    baked_hovorka((BW = 70.0,)), 1e-6),
                         (:bergman,    baked_bergman(),             5e-3),
                         (:uva_padova, baked_uva_padova(),          1e-6))
        nm = state_names(m)
        x0 = [Float64(FASTING_STATE_MMOL[s]) for s in nm]
        want = convert_value(MmolPerL(), unit_system(m).glucose, GLUCOSE_FASTING_MMOL)

        # Glucose is at the stated fasting level, in the model's own units.
        @test observable_value(m, glucose_observable(m), x0) ≈ want rtol = 1e-3

        # And the state is STATIONARY under the basal that holds it there.
        b = equilibrium_basal(m; glucose = want)
        d = zeros(length(disturbance_input_names(m)))
        @test equilibrium_residual(m, x0, [b], d, 0.0) < tol

        # Physiological, not merely arithmetic: fasting glucose must sit
        # inside the euglycaemic band. This is the check that would have
        # rejected both of the previous values outright.
        lo, hi = glucose_target_band(m)
        @test lo < observable_value(m, glucose_observable(m), x0) < hi
    end

    # Bergman's tolerance is looser BY CONSTRUCTION, not by concession: the
    # minimal model folds basal into `Ib` and admits no exact equilibrium
    # at this glucose with zero exogenous insulin. Pinned so that a future
    # tightening is a deliberate act.
    @test equilibrium_basal(baked_bergman();
            glucose = convert_value(MmolPerL(), MgPerDl(), GLUCOSE_FASTING_MMOL)) == 0.0
end

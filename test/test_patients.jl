# test/test_patients.jl — OhioT1DM ingestion and virtual-patient generation.

using Test
using InsulinGlucoseControl
using Random

const OHIO_FIXTURE = """
<patient id="559" weight="93.0" insulin_type="Novolog">
<glucose_level>
<event ts="07-12-2021 01:17:00" value="101"/>
<event ts="07-12-2021 01:22:00" value="105"/>
<event ts="07-12-2021 01:12:00" value="98"/>
</glucose_level>
<finger_stick><event ts="07-12-2021 07:00:00" value="112"/></finger_stick>
<meal><event ts="07-12-2021 07:30:00" type="Breakfast" carbs="45"/></meal>
<basal><event ts="07-12-2021 00:00:00" value="0.9"/></basal>
<bolus><event ts_begin="07-12-2021 07:31:00" ts_end="07-12-2021 07:31:00" type="normal" dose="4.5"/></bolus>
<basis_heart_rate><event ts="07-12-2021 01:17:00" value="64"/></basis_heart_rate>
<some_future_block><event ts="07-12-2021 01:17:00" value="1"/></some_future_block>
</patient>
"""

@testset "OhioT1DM ingestion" begin
    rec = parse_ohio_xml(OHIO_FIXTURE)

    @testset "patient attributes and block discovery" begin
        @test rec.id == "559"
        @test rec.weight == 93.0
        @test rec.insulin_type == "Novolog"
        @test haskey(rec.blocks, "glucose_level")
        # An UNRECOGNISED block is kept, not rejected. The 2020 release
        # swapped the wearable; future releases may add more, and a parser
        # that refuses unknown blocks fails on data that is merely newer.
        @test "some_future_block" in rec.unknown_blocks
        @test haskey(rec.blocks, "some_future_block")
        @test !("basis_heart_rate" in rec.unknown_blocks)
    end

    @testset "timestamps are day-first and re-based" begin
        t, g = ohio_glucose_series(rec)
        # Fixture is deliberately out of order: sorting is the parser's job.
        @test t == [0.0, 5.0, 10.0]
        @test g == [98.0, 101.0, 105.0]
        @test parse_ohio_timestamp("07-12-2021 00:00:00") <
              parse_ohio_timestamp("08-12-2021 00:00:00")
        # Day-first matters: 07-12 is 7 December, not 12 July. A
        # month-first file would put these 5 months apart.
        @test parse_ohio_timestamp("08-12-2021 00:00:00") -
              parse_ohio_timestamp("07-12-2021 00:00:00") == 1440.0
        @test_throws ArgumentError parse_ohio_timestamp("not a timestamp")
        @test_throws Exception parse_ohio_timestamp("13-25-2021 01:00:00")
    end

    @testset "carbohydrate units are converted, not assumed" begin
        # OhioT1DM records GRAMS; MealSignal documents mmol. This mismatch
        # already caused a 10x error once in this project.
        prof = ohio_meals(rec)
        @test length(prof.meals) == 1
        @test isapprox(prof.meals[1].carb_mass, 45 * 1000 / 180.156; rtol = 1e-6)
        @test ohio_meals(rec; carb_to_mmol = 1.0).meals[1].carb_mass == 45.0
    end

    @testset "a real-data trace has no ground truth, and says so" begin
        tr = ohio_trace(rec)
        @test tr.source === :ohiot1dm
        @test tr.x === nothing && tr.x̂ === nothing && tr.P === nothing
        @test tr.model === nothing
        # Metrics that need truth must refuse — this is the case they were
        # written to refuse rather than return zero for.
        @test_throws ArgumentError InsulinGlucoseControl._glucose_series(tr, :x)
        @test_throws ArgumentError estimator_report(tr)
        # Sensor-side metrics still work, in mg/dL.
        @test time_in_range(tr, 70.0, 180.0) == 1.0
    end

    @testset "patient carries recorded weight; state is not invented" begin
        p = ohio_patient(rec, zeros(10))
        @test p.model_params.BW == 93.0
        @test p.source === :ohiot1dm
        @test p.id == "559"
    end

    @testset "validation reports rather than asserts" begin
        v = validate_ohio_record(rec)
        @test v.cohort === :ohio2018
        @test v.timestamp_parses
        @test isempty(v.missing_core_blocks)
        @test "some_future_block" in v.unknown_blocks
        # A record missing a core block is REPORTED, not thrown — the point
        # is a readable diff on first contact with real data.
        thin = parse_ohio_xml("""<patient id="999"><glucose_level></glucose_level></patient>""")
        vt = validate_ohio_record(thin)
        @test vt.cohort === :unrecognised
        @test "basal" in vt.missing_core_blocks
        @test "glucose_level" in vt.empty_blocks
    end
end

@testset "Patient.id normalizes to String" begin
    # `id` was Union{String,Symbol} until 2026-08-04. The union encoded
    # nothing — every use in src/ interpolates it into a message — and it
    # duplicated what `source` already states explicitly. Normalized to a
    # concrete String field with a permissive outer constructor, so both
    # call styles still work and produce IDENTICAL patients.
    x0 = [1.0, 2.0]
    sym = Patient(:ope, (BW = 70.0,), x0, :synthetic)
    str = Patient("ope", (BW = 70.0,), x0, :synthetic)
    @test sym.id === "ope"
    @test sym.id == str.id
    @test fieldtype(typeof(sym), :id) === String     # concrete, not a Union
    @test isconcretetype(fieldtype(typeof(sym), :id))
    # String(::Symbol) is lossless, so an id with punctuation survives.
    @test Patient("p-559_a", (BW = 70.0,), x0, :ohiot1dm).id == "p-559_a"
    # initial_state is collected, so an Int vector is accepted and converted.
    @test Patient(:i, (BW = 70.0,), [1, 2], :synthetic).initial_state == x0
    @test Patient(:i, (BW = 70.0,), [1, 2], :synthetic).initial_state isa Vector{Float64}
    # model_params stays parameterized — ITS type is load-bearing.
    @test typeof(sym).parameters[1] === typeof((BW = 70.0,))
end

@testset "synthetic cohort generation" begin
    x0d = Dict(:Q1=>100.0,:Q2=>100.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
               :s1=>0.0,:s2=>0.0,:I_t=>5.0,:G1=>0.0,:G2=>0.0)
    nm = state_names(baked_hovorka((BW = 70.0,)))
    x0 = [x0d[s] for s in nm]

    @testset "log-normal draws are positive and bounded" begin
        rng = MersenneTwister(3)
        spec = ParameterSpec(:S_IT, 0.00512, 1.5; lower = 1e-4, upper = 5e-2)
        vals = [sample_parameter(spec, rng) for _ in 1:200]
        @test all(v -> spec.lower <= v <= spec.upper, vals)
        @test all(>(0), vals)          # log-normal, not normal
        @test length(unique(vals)) > 190
        # Truncation is REJECTION, not clamping: an unreachable box is a
        # specification error and must not silently return the boundary.
        @test_throws ArgumentError sample_parameter(
            ParameterSpec(:x, 1.0, 1.1; lower = 100.0, upper = 200.0), rng; max_tries = 20)
    end

    @testset "generation is reproducible and produces spread" begin
        gen = HovorkaWilinskaCohort()
        @test gen.provenance === :approximate   # NOT the published tables
        a, ra = generate_cohort(gen, 8; model_ctor = baked_hovorka,
                                 initial_state = x0, rng = MersenneTwister(7))
        b, _  = generate_cohort(gen, 8; model_ctor = baked_hovorka,
                                 initial_state = x0, rng = MersenneTwister(7))
        @test length(a) == 8
        @test [p.model_params.BW for p in a] == [p.model_params.BW for p in b]
        @test all(p -> p.source === :synthetic, a)
        cs = cohort_summary(a)
        @test cs[:BW].min < cs[:BW].max        # actually varied
        @test cs[:S_IT].min > 0
    end

    @testset "the report exposes the rejection rate" begin
        # A generator quietly rejecting most draws yields a cohort from the
        # surviving tail, not the specified distribution. Counting is the
        # only way to notice.
        gen = HovorkaWilinskaCohort()
        _, rep = generate_cohort(gen, 5; model_ctor = baked_hovorka,
                                  initial_state = x0, rng = MersenneTwister(1))
        @test rep.requested == 5
        @test rep.attempts >= rep.generated
        @test rep.provenance === :approximate
        @test rep.generator === :HovorkaWilinskaCohort
    end

    @testset "screening needs a model, and says so" begin
        @test_throws ArgumentError generate_cohort(HovorkaWilinskaCohort(), 2)
        # Unscreened generation is allowed but explicit.
        p, _ = generate_cohort(HovorkaWilinskaCohort(), 2; screen = false,
                                rng = MersenneTwister(1))
        @test length(p) == 2
    end

    @testset "generated patients actually simulate" begin
        gen = HovorkaWilinskaCohort()
        pats, _ = generate_cohort(gen, 4; model_ctor = baked_hovorka,
                                   initial_state = x0, rng = MersenneTwister(11))
        for p in pats
            m = baked_hovorka(p.model_params)
            @test all(isfinite, advance(m, x0, [5.0], [0.0], 0.0, 5.0))
        end
    end

    @testset "alternative generators are declared stubs" begin
        for T in (BootstrapCohort, CopulaCohort, DallaManCohort)
            @test_throws ArgumentError sample_params(T(), MersenneTwister(1))
        end
    end
end

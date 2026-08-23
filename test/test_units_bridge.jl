# test/test_units_bridge.jl — unit systems and design/plant bridge.

using Test
using InsulinGlucoseControl
using LinearAlgebra, Random
# Explicit: the package `using`s these but does not re-export them, and the
# dimensional-check testset below reaches into both directly.
using ModelingToolkit, Unitful

const UB_D = baked_bergman()                # design: mg/dL, :U_i_b, :G
const UB_P = baked_hovorka((BW = 70.0,))    # plant:  mmol/L, :U_i,   :G_t

@testset "unit systems" begin
    @test glucose_unit(:mmoll) isa MmolPerL
    @test glucose_unit(:mgdl) isa MgPerDl
    @test_throws ArgumentError glucose_unit(:furlongs)
    @test unit_symbol(MmolPerL()) === :mmoll
    @test unit_label(MgPerDl()) == "mg/dL"
    @test unit_label(MilliUnitsPerMin()) == "mU/min"

    @test unit_system(UB_P).glucose isa MmolPerL
    @test unit_system(UB_D).glucose isa MgPerDl
    @test !same_units(UB_D, UB_P)
    @test same_units(UB_P, baked_hovorka((BW = 80.0,)))

    # Glucose conversion is identity within a system and exact across.
    @test convert_value(MmolPerL(), MmolPerL(), 6.0) == 6.0
    @test convert_value(MmolPerL(), MgPerDl(), 6.0) ≈ mmol_to_mgdl(6.0)
    @test convert_value(MgPerDl(), MmolPerL(), 108.0) ≈ mgdl_to_mmol(108.0)
    # Round trip.
    @test convert_value(MgPerDl(), MmolPerL(),
                        convert_value(MmolPerL(), MgPerDl(), 6.0)) ≈ 6.0

    # THE RATE/QUANTITY DISTINCTION. 4 U over 5 min is 800 mU/min — the
    # exact arithmetic that was wrong by 1000x in the bolus path.
    @test convert_value(InternationalUnits(), MilliUnitsPerMin(), 4.0; dt = 5.0) == 800.0
    @test convert_value(MilliUnitsPerMin(), InternationalUnits(), 800.0; dt = 5.0) ≈ 4.0
    @test convert_value(UnitsPerMin(), MilliUnitsPerMin(), 1.0) == 1000.0
    # And it REFUSES without the interval rather than guessing one.
    @test_throws ArgumentError convert_value(InternationalUnits(), MilliUnitsPerMin(), 4.0)
    @test_throws ArgumentError convert_value(MilliUnitsPerMin(), InternationalUnits(), 800.0)

    # A bare number does not say what it measures, so `kind` is required
    # and is not defaulted.
    a, b = unit_system(UB_D), unit_system(UB_P)
    @test convert_value(a, b, 108.0; kind = :glucose) ≈ mgdl_to_mmol(108.0)
    @test_throws ArgumentError convert_value(a, b, 1.0; kind = :mass)
end

@testset "design/plant bridge" begin
    b = DesignPlantBridge(UB_D, UB_P)
    # Inferred from each model's own metadata, single channel each side.
    @test b.control == Dict(:U_i_b => :U_i)
    @test b.observable == (:G => :G_t)

    # A plant reading crosses INTO the design model's units and name.
    y = SensorReading(Dict(:G_t => 6.0), [:G_t], Symbol[])
    by = bridge_reading(b, y)
    @test haskey(by.values, :G) && !haskey(by.values, :G_t)
    @test by.values[:G] ≈ mmol_to_mgdl(6.0)
    @test by.fresh == [:G]
    # Freshness and dropout survive the crossing.
    @test isempty(bridge_reading(b, SensorReading(Dict(:G_t => 6.0), Symbol[], [:G_t])).fresh)
    @test bridge_reading(b, SensorReading(Dict(:G_t => 6.0), Symbol[], [:G_t])).dropped == [:G]
    # An UNMAPPED channel is DROPPED, not passed through unconverted — a
    # value in the wrong units under a recognised name is the silent
    # failure this whole file exists to prevent.
    @test isempty(bridge_reading(b, SensorReading(Dict(:other => 1.0), [:other], Symbol[])).values)

    # A command crosses OUT onto the plant's channel.
    @test bridge_command(b, 10.0, 5.0) == Dict(:U_i => 10.0)

    # Refusals: a non-design design model, a non-simulator plant.
    @test_throws ArgumentError DesignPlantBridge(UB_P, UB_D)   # bergman as plant
    # An observable the model does not have.
    @test_throws ArgumentError DesignPlantBridge(UB_D, UB_P; observable = (:nope => :G_t))

    @test occursin("mg/dL", bridge_summary(b))
    @test occursin("mmol/L", bridge_summary(b))
end

@testset "a Bergman-design controller runs against a Hovorka plant" begin
    # THE CASE THAT PREVIOUSLY FAILED WITH `KeyError: :U_i_b`.
    b = DesignPlantBridge(UB_D, UB_P)
    # The controller's target is in the DESIGN model's units: 6 mmol/L is
    # ~108 mg/dL, and writing 6.0 here would target profound hypoglycaemia.
    target_design = to_design(b, 6.0)
    @test target_design > 100.0        # it really is a different number
    c = NMPCController(UB_D, 4, 5.0, target_design)
    @test c isa AbstractController
    @test controller_observable(c) === :G

    # Drive it by hand through the bridge, which is what a bridged loop does.
    nm_p = state_names(UB_P)
    x_p = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[q] for q in nm_p]
    x_d = zeros(length(state_names(UB_D)))
    est = UKFConfig(UB_D, SensorModel(UB_D, [StateSensorConfig(:G, 5.0;
                        noise_model = GaussianNoise(1.0))]))
    st, es = NMPCState(4), UKFState(copy(x_d), scaled_covariance(UB_D, 0.1))
    ctx = TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1))
    g_plant = observable_value(UB_P, :G_t, x_p)
    y_d = bridge_reading(b, SensorReading(Dict(:G_t => g_plant), [:G_t], Symbol[]))
    u_d, _ = step_control(c, st, est, x_d, x_d, y_d, ctx)
    cmd = bridge_command(b, u_d, 5.0)

    @test isfinite(u_d)
    @test haskey(cmd, :U_i)            # routed onto the PLANT's channel
    @test isfinite(cmd[:U_i])
    # The plant accepts it — the crossing produced a usable input.
    x_next = advance(UB_P, x_p, [clamp(cmd[:U_i], 0.0, 100.0)], [0.0], 0.0, 5.0)
    @test all(isfinite, x_next)
    @info "bergman-design over hovorka-plant" g_mmol=g_plant g_mgdl=y_d.values[:G] u=cmd[:U_i]
end

@testset "bridged wrappers satisfy the full component contract" begin
    b = DesignPlantBridge(UB_D, UB_P)
    c = BridgedController(b, NMPCController(UB_D, 4, 5.0, to_design(b, 6.0)))
    e = BridgedEstimator(b, UKFConfig(UB_D,
            SensorModel(UB_D, [StateSensorConfig(:G, 5.0)])))

    # A bridged controller IS a controller and speaks the PLANT's vocabulary
    # outward, so the loop needs to know nothing about bridges.
    @test c isa AbstractController
    @test e isa AbstractEstimator
    @test controller_observable(c) === :G_t          # the PLANT's name

    # THE ACCESSORS THE BATCH RUNNER AND TUNER NEED. Omitting either is not
    # a compile error — it surfaces as "BatchRun needs an initial
    # covariance P0", which is accurate and says nothing about the cause.
    @test component_model(c) === UB_D
    @test component_model(e) === UB_D
    @test !isempty(state_scales(component_model(e)))

    # THE INITIAL BELIEF IS IN DESIGN SPACE and cannot come from the plant:
    # ten Hovorka states do not map onto three Bergman ones. The runner
    # hands in a plant x0; a bridged estimator must discard it.
    P0 = scaled_covariance(UB_D, 0.1)
    x0_plant = zeros(length(state_names(UB_P)))
    st = initial_state(e, x0_plant, P0)
    @test length(belief_mean(st)) == length(state_names(UB_D))
    @test length(belief_mean(st)) != length(x0_plant)

    # A bridged pair runs inside the ORDINARY simulate — no bridged loop.
    s_p = SensorModel(UB_P, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    a_p = ActuatorModel(UB_P, [ChannelActuatorConfig(:U_i)])
    x0_p = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                 :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[q] for q in state_names(UB_P)]
    tr = simulate(UB_P, c, initial_state(c), s_p, a_p, e, st,
                  Patient(:b, NamedTuple(), x0_p, :synthetic),
                  STANDARD_SCENARIOS[:small_meal].profile, (0.0, 180.0), 5.0;
                  rng = MersenneTwister(1), patient_params_policy = :off)
    @test all(isfinite, tr.y[:G_t])
    @test isfinite(metrics_report(tr)[:mean_glucose])
end

@testset "MTK's dimensional check is a no-op; our annotations are not validated" begin
    # PINNED BEHAVIOUR, NOT AN ENDORSEMENT.
    #
    # `src/models/hovorka.jl` carries 37 `[unit=...]` annotations and it is
    # natural to assume they are checked. They are not, and this testset
    # exists so that assumption cannot be made silently — and so that an
    # MTK upgrade which RESTORES a real check shows up as a failure here
    # rather than going unnoticed.
    #
    # `check_units` returns `true` for any argument in ModelingToolkit
    # 11.37.1: ModelingToolkitBase's `unit_check.jl` defines
    # `check_units(_...) = true`. The working implementation lives in
    # `MTKDynamicQuantitiesExt` and loads only when DynamicQuantities is
    # imported, which this package does not do.
    @test ModelingToolkit.check_units(:total, :nonsense, 42) === true
    @test ModelingToolkit.check_units(nothing) === true
    @test ModelingToolkit.validate("garbage") === nothing

    # Our annotations are UNITFUL, and Unitful is not a dependency of
    # ModelingToolkit any more. Unitful is still load-bearing HERE, but for
    # stripping units off parameter defaults during baking
    # (`Unitful.ustrip` in gen/generate.jl), which is a conversion rather
    # than a check.
    @test Unitful.ustrip(70 * Unitful.u"kg") == 70.0
end

@testset "every metric is unit-correct across mmol/L and mg/dL" begin
    # ONE physiological trajectory, expressed in both unit systems. A
    # unit-free or canonicalising metric must return the SAME number; a
    # metric reporting in native units must differ by exactly the
    # conversion factor. Anything else is a threshold in one unit system
    # applied to values in the other.
    #
    # WHY THIS EXISTS. One-off 2.4 found three metrics that were neither:
    #   gmi   6.09  vs 53.48   — `* 18.0182` hardcoded, so an mg/dL trace
    #                            was converted to mg/dL a second time
    #   hbgi  0.800 vs 308.0   — raw series into an mmol/L transform
    #   lbgi  0.427 vs 0.0     — same; every sample read as hyperglycemic,
    #                            so nothing contributed low risk at all
    # Bergman and UVA/Padova are BOTH mg/dL, so this was wrong on two of
    # the three models — and `trace_metrics` is the vocabulary `autotune`
    # optimises against, so a weighting on `lbgi` was scoring a constant.
    F = InsulinGlucoseControl.MGDL_PER_MMOL_GLUCOSE
    t = collect(0.0:5.0:600.0)
    g_mmol = [5.5 + 3.5exp(-((x - 200) / 80)^2) - 1.0exp(-((x - 450) / 60)^2)
              for x in t]
    z = zeros(length(t))
    mk(g, model) = SimulationTrace(t, Dict(glucose_observable(model) => g),
                                   nothing, nothing,
                                   Dict(:u => z), Dict(:u => z), Dict(:u => z),
                                   "units", :synthetic, model)
    A = trace_metrics(mk(g_mmol, baked_hovorka()))
    B = trace_metrics(mk(g_mmol .* F, baked_bergman()))

    # The three that were broken. Canonicalising metrics, so they MATCH.
    for k in (:gmi, :lbgi, :hbgi)
        @test isapprox(A[k], B[k]; rtol = 1e-9)
    end
    # lbgi must be a real number here, not the 0.0 that the defect produced.
    @test A[:lbgi] > 0.0

    # Unit-free: identical by construction.
    for k in (:TIR, :TBR, :TAR, :cv_percent, :j_index, :m_value)
        @test isapprox(A[k], B[k]; rtol = 1e-9)
    end

    # Dimensional, reported natively: exactly one conversion factor.
    for k in (:mean_glucose, :peak_glucose, :sd, :iae)
        @test isapprox(B[k], A[k] * F; rtol = 1e-6)
    end

    # Quadratic in glucose, so exactly F^2 — NOT F. Asserted because a
    # linear-only check flags this as a defect when it is correct.
    @test isapprox(B[:ise], A[:ise] * F^2; rtol = 1e-6)
end

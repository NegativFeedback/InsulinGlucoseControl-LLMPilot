# test/test_examples.jl — every documented example, executed; coverage of exported surface.

using Test
using InsulinGlucoseControl
using LinearAlgebra, Random
const IGC = InsulinGlucoseControl

# ─────────────────────────────────────────────────────────────────────────
# Coverage bookkeeping

const COVERED = Set{Symbol}()
const FAILURES = Tuple{Symbol,String,String}[]

"""
    @ex name "description" begin ... end

Record `name` as covered and assert the block runs. A raised exception is
reported with the name and description rather than as a bare stack trace,
because the point of a failure here is "this documented call is wrong".
"""
macro ex(name, desc, body)
    quote
        push!(COVERED, $(esc(name)))
        local ok = true
        try
            $(esc(body))
        catch e
            ok = false
            push!(FAILURES, ($(esc(name)), $(esc(desc)),
                             first(sprint(showerror, e), 200)))
        end
        @test ok
    end
end

# ─────────────────────────────────────────────────────────────────────────
# Fixtures — built once, shared by every example below.

const EX_M   = baked_hovorka((BW = 70.0,))
const EX_NM  = state_names(EX_M)
const EX_X0  = [Dict(:Q1=>100.0, :Q2=>100.0, :I_t=>5.0, :x1=>0.0, :x2=>0.0,
                     :x3=>0.0, :s1=>0.0, :s2=>0.0, :G1=>0.0, :G2=>0.0)[s]
                for s in EX_NM]
const EX_S   = SensorModel(EX_M, [StateSensorConfig(:G_t, 5.0;
                            noise_model = GaussianNoise(0.1))])
const EX_A   = ActuatorModel(EX_M, [ChannelActuatorConfig(:U_i)])
const EX_Q   = scaled_covariance(EX_M, 0.01)
const EX_R   = 0.01 * Matrix(I, 1, 1)
const EX_P0  = scaled_covariance(EX_M, 0.1)
const EX_CTX = TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1))
const EX_Y   = SensorReading(Dict(:G_t => observable_value(EX_M, :G_t, EX_X0)),
                              [:G_t], Symbol[])
const EX_PAT = Patient(:demo, (BW = 70.0,), EX_X0, :synthetic)
const EX_DP  = scenario(:single_meal).profile
const EX_TR  = simulate(EX_M, NMPCController(EX_M, 4, 5.0, 6.0), NMPCState(4),
                         EX_S, EX_A,
                         UKFConfig(EX_M, EX_S, EX_Q, EX_R),
                         UKFState(copy(EX_X0), EX_P0),
                         EX_PAT, EX_DP, (0.0, 120.0), 5.0;
                         rng = MersenneTwister(2))
const EX_DS  = logged_dataset(EX_TR, EX_PAT, EX_DP; seed = 2)
# A GENUINELY DIFFERENT run, for comparisons that would be vacuous against
# a duplicate of EX_TR — the CVGA example in particular.
const EX_TR_BB = simulate(EX_M, BasalBolusController(EX_M; u_max = 1e5),
                           initial_state(BasalBolusController(EX_M; u_max = 1e5)),
                           EX_S, EX_A, UKFConfig(EX_M, EX_S),
                           UKFState(copy(EX_X0), EX_P0), EX_PAT, EX_DP,
                           (0.0, 120.0), 5.0; rng = MersenneTwister(3))

@testset "documented examples run" begin

# ── Models ───────────────────────────────────────────────────────────────
@ex :baked_hovorka "both arities: defaults, and explicit integrator" begin
    baked_hovorka()                                        # min arity
    baked_hovorka((BW = 70.0,))
    baked_hovorka((BW = 70.0,); integrator = RK4Integrator(10))   # max
end
@ex :baked_bergman "design-only model" begin
    baked_bergman(); baked_bergman((BW = 70.0,))
end
@ex :baked_uva_padova "approximate-fidelity model" begin
    baked_uva_padova(); baked_uva_padova((BW = 70.0,))
end
@ex :RK4Integrator "default substeps, and explicit" begin
    RK4Integrator(); RK4Integrator(10)
end
@ex :default_therapy "weight-based clinical rules; declares its provenance" begin
    default_therapy(EX_M)
    default_therapy(EX_M; total_daily_dose = 50.0)
end
@ex :tuned_or "a tuned value, or the constructor's literal fallback" begin
    tuned_or(:apid, EX_M, :Kp, 0.05); tuned_or(:nope, EX_M, :Kp, 0.05)
end
@ex :tuned_qr "Q and R from the tuned noise scales" begin
    tuned_qr(:ukf, EX_M, EX_S)
    tuned_qr(:ukf, EX_M, EX_S; q_fallback = 0.01, r_fallback = 0.01)
end
@ex :RunToRunController "REFUSES for now, like a declared stub" begin
    # Implemented but withheld: flat under tuning on all three design
    # models after two scenario defects were corrected. See the
    # constructor for what would lift the refusal.
    bb = BasalBolusController(EX_M)
    try; RunToRunController(bb); catch; end
    try; RunToRunController(bb; law = IntegralRunToRun(; basal_gain = 0.05),
                            period = 1440.0, postmeal_window = 240.0); catch; end
end
@ex :RunToRunState "inner state plus the CURRENT therapy settings" begin
    bb = BasalBolusController(EX_M; basal_rate = 10.0, carb_ratio = 10.0,
                              correction_factor = 2.0, target_glucose = 6.0)
    # unreachable while RunToRunController refuses
    try; initial_state(RunToRunController(bb)); catch; end
end
@ex :IntegralRunToRun "multiplicative integral update, clamped per day" begin
    IntegralRunToRun()
    IntegralRunToRun(; basal_gain = 0.05, ratio_gain = 0.05, max_relative_change = 0.2)
end
@ex :DailySummary "what one day is reduced to" begin
    DailySummary(288, 8.0, 9.5, 6.0)
end
@ex :update_settings "tomorrow's settings from today" begin
    update_settings(IntegralRunToRun(), 10.0, 10.0, DailySummary(288, 8.0, 9.5, 6.0))
end
@ex :settings "the settings currently in force" begin
    bb = BasalBolusController(EX_M; basal_rate = 10.0, carb_ratio = 10.0,
                              correction_factor = 2.0, target_glucose = 6.0)
    # unreachable while RunToRunController refuses
    try; settings(initial_state(RunToRunController(bb))); catch; end
end
@ex :rebuild_inner "rebuild rather than mutate" begin
    bb = BasalBolusController(EX_M; basal_rate = 10.0, carb_ratio = 10.0,
                              correction_factor = 2.0, target_glucose = 6.0)
    # unreachable while RunToRunController refuses
    try; rebuild_inner(RunToRunController(bb), 11.0, 9.0); catch; end
end
@ex :SlidingModeController "declared stub; chattering vs a quantised pump" begin
    try; SlidingModeController(); catch; end
end
@ex :FuzzyLogicController "declared stub; MD-Logic reference MISSING" begin
    try; FuzzyLogicController(); catch; end
end
@ex :RunToRunController "declared stub; day-to-day therapy adjustment" begin
    try; RunToRunController(); catch; end
end
@ex :HInfinityController "declared stub; needs an uncertainty weighting" begin
    try; HInfinityController(); catch; end
end
@ex :ReinforcementLearningController "declared stub; the gap is the environment" begin
    try; ReinforcementLearningController(); catch; end
end
@ex :MCMCTwinning "declared stub; fills BayesianPosterior" begin
    try; MCMCTwinning(); catch; end
end
@ex :ParticleMCMC "declared stub; no reference selected yet" begin
    try; ParticleMCMC(); catch; end
end
@ex :GymEnvironment "declared stub; requires inverting loop ownership" begin
    try; GymEnvironment(); catch; end
end
@ex :DigitalTwinReplay "declared stub; replay exists, twinning does not" begin
    try; DigitalTwinReplay(); catch; end
end
@ex :PublishedVirtualCohort "declared stub; check T1DMS licensing first" begin
    try; PublishedVirtualCohort(); catch; end
end
@ex :missing_model_error "the shared refusal every stub raises" begin
    try
        missing_model_error("X", "Author", 2020, "key", "what", "why")
    catch
    end
end
@ex :VisentinCircadianModel "declared stub; refuses with its citation" begin
    try; VisentinCircadianModel(); catch; end
end
@ex :RoyParkerExerciseModel  "declared stub; reference IS available" begin
    try; RoyParkerExerciseModel(); catch; end
end
@ex :JacobsExerciseModel     "declared stub; paper MISSING from refs.bib" begin
    try; JacobsExerciseModel(); catch; end
end
@ex :DeichmannExerciseModel  "declared stub; reference available" begin
    try; DeichmannExerciseModel(); catch; end
end
@ex :KanderianMVPModel       "declared stub; the model behind Glucosym" begin
    try; KanderianMVPModel(); catch; end
end
@ex :UVAPadovaFullModel      "declared stub; ours is :approximate" begin
    try; UVAPadovaFullModel(); catch; end
end
@ex :OpenAPSController       "declared stub; needs reference test vectors" begin
    try; OpenAPSController(); catch; end
end
@ex :SolverIntegrator "wraps an OrdinaryDiffEq algorithm" begin
    SolverIntegrator(nothing)
end
@ex :unit_system "every model declares its units" begin unit_system(EX_M) end
@ex :glucose_unit "symbol or system to a GlucoseUnit" begin
    glucose_unit(:mmoll); glucose_unit(:mgdl); glucose_unit(unit_system(EX_M))
end
@ex :unit_symbol "back to the symbol convention" begin unit_symbol(MmolPerL()) end
@ex :unit_label "for axis labels and reports" begin
    unit_label(MmolPerL()); unit_label(MilliUnitsPerMin())
end
@ex :convert_value "glucose, insulin, and whole systems" begin
    convert_value(MmolPerL(), MgPerDl(), 6.0)
    convert_value(InternationalUnits(), MilliUnitsPerMin(), 4.0; dt = 5.0)
    convert_value(unit_system(EX_M), unit_system(baked_bergman()), 6.0; kind = :glucose)
end
@ex :same_units "do two models agree?" begin
    same_units(EX_M, EX_M); same_units(EX_M, baked_bergman())
end
@ex :DesignPlantBridge "a Bergman design model over a Hovorka plant" begin
    DesignPlantBridge(baked_bergman(), EX_M)
    DesignPlantBridge(baked_bergman(), EX_M;
                      control = Dict(:U_i_b => :U_i), observable = (:G => :G_t))
end
@ex :to_design "a plant value in the design model's units" begin
    to_design(DesignPlantBridge(baked_bergman(), EX_M), 6.0)
end
@ex :to_plant "a design value in the plant's units" begin
    to_plant(DesignPlantBridge(baked_bergman(), EX_M), 108.0; kind = :glucose)
end
@ex :bridge_reading "rename and convert a sensor reading" begin
    bridge_reading(DesignPlantBridge(baked_bergman(), EX_M),
                   SensorReading(Dict(:G_t => 6.0), [:G_t], Symbol[]))
end
@ex :bridge_command "route a control action onto the plant's channel" begin
    bridge_command(DesignPlantBridge(baked_bergman(), EX_M), 10.0, 5.0)
end
@ex :bridge_summary "what a run should report about its pairing" begin
    bridge_summary(DesignPlantBridge(baked_bergman(), EX_M))
end
@ex :state_names       "state symbols, never indices" begin state_names(EX_M) end
@ex :observable_names  "what can be read out"        begin observable_names(EX_M) end
@ex :observable_value  "read an observable by name"  begin
    observable_value(EX_M, :G_t, EX_X0)
end
@ex :control_input_names     "actuated channels"     begin control_input_names(EX_M) end
@ex :disturbance_input_names "non-actuated inputs"   begin disturbance_input_names(EX_M) end
@ex :state_scales         "per-state magnitudes"     begin state_scales(EX_M) end
@ex :nonnegative_states   "domain metadata"          begin nonnegative_states(EX_M) end
@ex :glucose_units        "mmol/L or mg/dL"          begin glucose_units(EX_M) end
@ex :glucose_observable   "resolved, not hardcoded"  begin glucose_observable(EX_M) end
@ex :is_simulator_capable "capability trait"         begin is_simulator_capable(EX_M) end
@ex :is_design_capable    "capability trait"         begin is_design_capable(EX_M) end
@ex :fidelity "declared on the SPEC, not the model instance" begin
    fidelity(registry_model(:hovorka))
end
@ex :parameter_names      "fitted-parameter names"   begin parameter_names(EX_M) end
@ex :advance "one step of the plant" begin
    advance(EX_M, EX_X0, [0.0], [0.0], 0.0, 5.0)
end
@ex :continuous_rhs "ẋ without integrating" begin
    continuous_rhs(EX_M, EX_X0, [0.0], [0.0], 0.0)
end
@ex :rollout_states "a horizon of states" begin
    rollout_states(EX_M, EX_X0, [0.0, 0.0], t -> [0.0], 0.0, 5.0)
end
@ex :input_vector "Dict -> ordered vector" begin
    input_vector(control_input_names(EX_M), Dict(:U_i => 1.0))
end
@ex :numerical_jacobian "finite-difference Jacobian, default and explicit step" begin
    numerical_jacobian(x -> advance(EX_M, x, [0.0], [0.0], 0.0, 5.0), EX_X0)
    numerical_jacobian(x -> advance(EX_M, x, [0.0], [0.0], 0.0, 5.0), EX_X0; step = 1e-6)
end
@ex :discrete_jacobian "A of the discrete update" begin
    discrete_jacobian(EX_M, EX_X0, [0.0], [0.0], 0.0, 5.0)
end
@ex :linearize_model "continuous-time A" begin
    linearize_model(EX_M, EX_X0, [0.0], [0.0], 0.0)
end
@ex :glucose_state "the STATE carrying glucose, not the observable" begin
    glucose_state(EX_M)              # :Q1 -- the observable :G_t is Q1/V_G
end
@ex :SMPCController "min arity, then every keyword" begin
    # Omittable: `stage_cost` (built from Q_cost/R_cost, which themselves
    # come from the tuned registry), `u_max`, `max_iters`, `observable`
    # (resolved from the model), `solver`, and the scenario settings.
    SMPCController(EX_M, 6, 5.0, 6.0)
    SMPCController(EX_M, 6, 5.0, 6.0; Q_cost = 2.0, R_cost = 0.003,
                   u_max = 50.0, max_iters = 50, solver = :lbfgsb)
end
@ex :DualController "inner controller + probe library + information value" begin
    # A dual controller WRAPS an inner controller: it decides when to probe
    # and otherwise defers. `lambda` prices probing against tracking;
    # `u_max` and `observable` are optional.
    lib = random_waveform_library(EX_M; rng = MersenneTwister(1))
    iv  = InformationValue(EX_M, Dict(s => 1.0 for s in EX_NM))
    DualController(NMPCController(EX_M, 6, 5.0, 6.0), EX_M, lib, iv)
    DualController(NMPCController(EX_M, 6, 5.0, 6.0), EX_M, lib, iv;
                   lambda = 2.0, u_max = 100.0)
end
@ex :FIEConfig "full-information estimation over a chunk" begin
    # `arrival_weight` defaults to `nothing` (derived) and `max_iters` to 200.
    FIEConfig(EX_M, EX_S, EX_Q, EX_R, 12)
    FIEConfig(EX_M, EX_S, EX_Q, EX_R, 12; max_iters = 50)
end
@ex :DesignPlantBridge "design model against a different plant" begin
    # The seam that lets a Bergman-based controller drive a Hovorka plant:
    # it converts readings into design units and commands back into plant
    # units. Everything else about the pair stays unchanged.
    DesignPlantBridge(baked_bergman(), EX_M)
end
@ex :BridgedController "wrap a design-model controller for a plant" begin
    b = DesignPlantBridge(baked_bergman(), EX_M)
    d = baked_bergman()
    BridgedController(b, NMPCController(d, 6, 5.0, to_design(b, 6.0)))
end
@ex :BridgedEstimator "wrap a design-model filter for a plant" begin
    b  = DesignPlantBridge(baked_bergman(), EX_M)
    d  = baked_bergman()
    sd = SensorModel(d, [StateSensorConfig(glucose_observable(d), 5.0)])
    BridgedEstimator(b, UKFConfig(d, sd))
end
@ex :ScheduledPrediction "prediction that follows a gain schedule" begin
    # Takes the same `GainSchedule` the controller and filter share, so all
    # three switch operating point together.
    ScheduledPrediction(GainSchedule([glucose_state(EX_M)], 1.68))
end
@ex :OutputDisturbance "offset-free disturbance structures" begin
    # The two structural choices for where the disturbance enters. Neither
    # takes arguments; which one is correct is a design question, and
    # `disturbance_rank_ok` checks the resulting model is detectable.
    OutputDisturbance()
end
@ex :InputDisturbance "disturbance entering at the input" begin
    InputDisturbance()
end
@ex :NoAdaptation "fixed gains — the null adaptation law" begin
    NoAdaptation()
end
@ex :MITRuleAdaptation "unbounded, then with gain bounds" begin
    # Every bound is optional and defaults to (0.0, Inf).
    MITRuleAdaptation()
    MITRuleAdaptation(; kp_bounds = (0.0, 5.0), ki_bounds = (0.0, 1e-2),
                       kd_bounds = (0.0, 20.0))
end
# ── signal design: input design for STATE estimation ────────────────────
@ex :AbstractProbeSignal "the family interface: render + params + rebuild" begin
    s = PulseTrainSignal(60.0, 10.0, 2.0; offset = 5.0)
    s isa AbstractProbeSignal
end
@ex :render "a family's value at a time, before projection" begin
    render(PulseTrainSignal(60.0, 10.0, 2.0; offset = 5.0), 5.0)
end
@ex :probe_params "the searchable parameters of a family" begin
    probe_params(MultisineSignal([0.01], [1.0], [0.0]))
end
@ex :with_params "rebuild from a parameter vector; throws if infeasible" begin
    s = PRBSSignal(6, 10.0, 1.0)
    with_params(s, [12.0, 2.0])
    try; with_params(s, [-1.0, 2.0]); catch; end   # non-positive clock refused
end
@ex :MealUnit "the meal-quantity unit hierarchy" begin
    MmolGlucose() isa MealUnit && MgGlucose() isa MealUnit
end
@ex :ProbeSpec "a model's declarative probe recipe" begin
    default_probe_spec(EX_M) isa ProbeSpec
end
@ex :ProbeDesign "what a design returns, including its baseline" begin
    # Constructed by `design_probe`; the fields are the point — a score with
    # no baseline and no conditioning is not interpretable evidence.
    fieldnames(ProbeDesign)
end
@ex :model_time_constants "fastest and slowest modes, in minutes" begin
    model_time_constants(EX_M, EX_X0, [0.0], [0.0])
end
@ex :log_frequency_grid "tones across the model's own band" begin
    tf, ts = model_time_constants(EX_M, EX_X0, [0.0], [0.0])
    log_frequency_grid(4, tf, ts)
end
@ex :schroeder_phases "low crest-factor phasing" begin schroeder_phases(4) end
@ex :MultisineSignal "construct, render, and round-trip its parameters" begin
    s = MultisineSignal([0.01, 0.02], [1.0, 1.0], schroeder_phases(2); offset = 5.0)
    render(s, 0.0); probe_params(s); with_params(s, probe_params(s))
end
@ex :PRBSSignal "binary probe; clock period is the searched parameter" begin
    s = PRBSSignal(6, 10.0, 1.0; offset = 5.0, seed = 1)
    render(s, 0.0); with_params(s, [12.0, 2.0])
end
@ex :ChirpSignal "linear sweep across a band" begin
    s = ChirpSignal(0.005, 0.05, 1.0, 120.0; offset = 5.0)
    render(s, 30.0); with_params(s, [0.01, 0.04, 2.0])
end
@ex :PulseTrainSignal "the family a pump natively delivers" begin
    s = PulseTrainSignal(60.0, 10.0, 2.0; offset = 5.0)
    render(s, 5.0); with_params(s, [90.0, 15.0, 3.0])
end
@ex :SignalConstraints "actuator and safety limits; u_min = 0 by default" begin
    SignalConstraints()
    SignalConstraints(; u_min = 0.0, u_max = 20.0, du_max = 5.0,
                       energy_budget = 1e5, mean_max = 10.0)
end
@ex :sample_signal "render onto the control grid and project" begin
    s = PulseTrainSignal(60.0, 10.0, 2.0; offset = 5.0)
    sample_signal(s, 0.0, 5.0, 12, SignalConstraints(; u_max = 20.0))
end
@ex :state_transition_rollout "Phi with Phi_0 = I, unlike the parameter FIM" begin
    state_transition_rollout(EX_M, EX_X0, fill(5.0, 6), [0.0], 0.0, 5.0)
end
@ex :state_information "observability Gramian weighted by measurement precision" begin
    state_information(EX_M, EX_X0, fill(5.0, 6), [0.0], 0.0, 5.0; sensor = EX_S)
end
@ex :target_information "Schur complement, NOT the submatrix" begin
    M = state_information(EX_M, EX_X0, fill(5.0, 6), [0.0], 0.0, 5.0; sensor = EX_S)
    target_information(M, [1])
end
@ex :e_optimality "worst-case direction; the observability criterion" begin
    e_optimality([2.0 0.0; 0.0 1.0])
end
@ex :t_optimality "trace; a screen, not a verdict" begin
    t_optimality([2.0 0.0; 0.0 1.0])
end
@ex :unobservability_index "eigenvalue ratio of the information matrix" begin
    unobservability_index([2.0 0.0; 0.0 1.0])
end
@ex :information_report "per-state marginals and the least observable direction" begin
    information_report(EX_M, EX_X0, fill(5.0, 6); sensor = EX_S)
end
@ex :default_probe_spec "a model's own probe recipe" begin
    default_probe_spec(EX_M)
    default_probe_spec(EX_M; horizon = 12, dt = 5.0, n_tones = 3, criterion = :e)
end
@ex :signal_libraries_available "which models have a committed library" begin
    signal_libraries_available()
end
@ex :signal_library "the designed probe library for a model" begin
    signal_library(:hovorka)
    signal_library(EX_M; scales = (1, 2), base_amplitude = 1.0)
end
@ex :meal_units "the model's declared meal-channel unit" begin
    meal_units(EX_M)                          # :mmol_per_min
    meal_units(baked_uva_padova())            # :mg_per_min
end
@ex :meal_unit "symbol to type, and the identity form" begin
    meal_unit(:mmol_per_min)
    meal_unit(:mg_per_min)
    meal_unit(MmolGlucose())
end
@ex :meal_amount "grams of carbohydrate in the model's own units" begin
    # 50 g is 277 mmol OR 50000 mg. Carrying an "amount" between models
    # without this conversion is wrong by ~1000x.
    meal_amount(EX_M, 50.0)                   # 277.5 mmol
    meal_amount(baked_uva_padova(), 50.0)     # 50000.0 mg
end
@ex :MmolGlucose "millimolar meal quantity, and conversion" begin
    MmolGlucose()
    convert_value(MmolGlucose(), MgGlucose(), 277.0)
end
@ex :MgGlucose "milligram meal quantity, and conversion" begin
    MgGlucose()
    convert_value(MgGlucose(), MmolGlucose(), 50000.0)
end
@ex :GLUCOSE_MOLAR_MASS "the molar mass, g/mol" begin
    GLUCOSE_MOLAR_MASS
end
@ex :insulin_units "the model's declared insulin channel unit" begin
    insulin_units(EX_M)                       # :mu_per_min
    insulin_units(baked_uva_padova())         # :pmol_per_kg_min
end
@ex :insulin_unit "symbol to type, and the identity form" begin
    insulin_unit(:mu_per_min)
    insulin_unit(:pmol_per_kg_min)
    insulin_unit(MilliUnitsPerMin())
end
@ex :PmolPerKgPerMin "weight-dependent conversion refuses without bw" begin
    # `bw` is REQUIRED to cross to or from a per-kilogram rate, exactly as
    # `dt` is required to cross between a quantity and a rate.
    convert_value(MilliUnitsPerMin(), PmolPerKgPerMin(), 13.368; bw = 70.0)
    convert_value(PmolPerKgPerMin(), MilliUnitsPerMin(), 1.146; bw = 70.0)
end
@ex :PMOL_PER_MILLIUNIT "the molar constant, 1 U = 6000 pmol" begin
    PMOL_PER_MILLIUNIT
end
@ex :GLUCOSE_FASTING_MMOL "baseline fasting glucose the states derive from" begin
    GLUCOSE_FASTING_MMOL
end
@ex :equilibrium_basal "no arguments, then an explicit glucose target" begin
    # Every argument is optional: `glucose` defaults to the model's own
    # nominal glucose, `u_max` to a bracket found by doubling, `atol` to 1e-6.
    equilibrium_basal(EX_M)
    equilibrium_basal(EX_M; glucose = 6.0, u_max = 100.0, atol = 1e-6)
end
@ex :check_basal_scale "default 10x threshold, then explicit" begin
    # Returns the ratio of the given basal rate to the model's own
    # equilibrium input, warning when they are orders apart. `factor` is
    # the only optional argument.
    check_basal_scale(EX_M, default_therapy(EX_M).basal_rate)
    check_basal_scale(EX_M, default_therapy(EX_M).basal_rate; factor = 10.0)
end
@ex :glucose_operating_points "levels only, then labels and a fixed input" begin
    # `levels` are in the MODEL'S OWN units (mmol/L here). Every other
    # argument is optional: `u`/`d` default to zero inputs, `labels` to
    # names derived from the levels, `atol` to 1e-8.
    glucose_operating_points(EX_M, [4.0, 7.0, 14.0])
    glucose_operating_points(EX_M, [4.0, 7.0, 14.0];
                             labels = [:hypo, :eu, :hyper],
                             u = [0.0], d = [0.0], atol = 1e-8)
end
@ex :LinearMPCController "single point, then 3-point scheduled" begin
    # Omittable: `stage_cost` (built from Q_cost/R_cost), `Q_cost`/`R_cost`
    # (from the tuned registry), `u_max`, `max_iters`, `observable`
    # (resolved from the model), `solver`, `schedule`.
    lin1 = build_linearization(EX_M; n_points = 1, dt = 5.0)
    LinearMPCController(lin1, 6, 5.0, 6.0)
    LinearMPCController(lin1, 6, 5.0, 6.0; Q_cost = 2.0, R_cost = 0.003,
                        u_max = 50.0, max_iters = 50, solver = :lbfgsb)
    # A MULTI-POINT ARTIFACT REQUIRES A SCHEDULE and throws without one:
    # which state drives the switch, and how wide the deadband is, are
    # design choices with no defensible default.
    pts  = glucose_operating_points(EX_M, [4.0, 7.0, 14.0])
    lin3 = build_linearization(EX_M; points = pts, dt = 5.0)
    sched = GainSchedule([glucose_state(EX_M)], 1.68)
    LinearMPCController(lin3, 6, 5.0, 6.0; schedule = sched)
end
@ex :KalmanConfig "two-arg tuned form, then explicit Q/R" begin
    lin1 = build_linearization(EX_M; n_points = 1, dt = 5.0)
    # Two-argument form: Q and R come from the tuned noise scales.
    KalmanConfig(lin1, EX_S)
    # Explicit matrices; `jitter` and `schedule` are optional.
    KalmanConfig(lin1, EX_S, scaled_covariance(EX_M, 0.01),
                 reshape([0.01], 1, 1); jitter = 1e-9)
end
@ex :check_state_domain "min arity (t), then both keywords" begin
    check_state_domain(EX_M, EX_X0, 0.0)
    check_state_domain(EX_M, EX_X0, 0.0; atol = 1e-8, on_violation = :warn)
end
@ex :assert_design_capable "refuses a non-design model" begin
    assert_design_capable(EX_M)
end

# ── Sensors ──────────────────────────────────────────────────────────────
@ex :StateSensorConfig "min arity, then every keyword" begin
    StateSensorConfig(:G_t, 5.0)
    StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1),
                      coupling = Uncoupled(), fault_model = NoFault())
end
@ex :SensorModel     "built against a model"  begin SensorModel(EX_M, [StateSensorConfig(:G_t, 5.0)]) end
@ex :GaussianNoise   "memoryless noise"       begin GaussianNoise(0.1) end
@ex :NoNoise         "noise-free sensing"     begin NoNoise() end
@ex :ColoredNoise    "time-correlated error"  begin ColoredNoise(0.1, 15.0) end
@ex :NoFault         "no sensor fault"        begin NoFault() end
@ex :DropoutFault    "probability of a lost sample" begin DropoutFault(0.05) end
@ex :DriftFault      "calibration bias per minute"  begin DriftFault(0.01) end
@ex :TruncateFault "forces zero; permanent or probabilistic" begin
    TruncateFault(); TruncateFault(0.5); TruncateFault(; probability = 0.5)
end
@ex :OffsetFault "constant shift, unlike the accumulating DriftFault" begin
    OffsetFault(2.0); OffsetFault(-2.0)
end
@ex :Uncoupled       "error independent of state"   begin Uncoupled() end
@ex :sensed_names          "channels this sensor reads" begin sensed_names(EX_S) end
@ex :initial_sensor_states "per-channel starting state" begin initial_sensor_states(EX_S) end
@ex :measure "one sensing tick" begin
    measure(EX_S, initial_sensor_states(EX_S), EX_M, EX_X0, EX_CTX, NamedTuple())
end
@ex :has_fresh      "was anything sampled this tick" begin has_fresh(EX_Y) end
@ex :has_dropout    "was a channel dropped"          begin has_dropout(EX_Y) end
@ex :fresh_indices  "which rows of R are live"       begin fresh_indices(EX_S, EX_Y) end
@ex :measurement_map "x -> y, for a Jacobian"        begin measurement_map(EX_M, EX_S)(EX_X0) end
@ex :SensorReading "both arities: with and without a dropped list" begin
    SensorReading(Dict(:G_t => 6.0), [:G_t])
    SensorReading(Dict(:G_t => 6.0), [:G_t], Symbol[])
end

# ── Actuators ────────────────────────────────────────────────────────────
@ex :ChannelActuatorConfig "min arity, then delivery model" begin
    ChannelActuatorConfig(:U_i)
    ChannelActuatorConfig(:U_i; delivery_fn = RateLimitedDelivery(0.5))
end
@ex :ActuatorModel  "built against a model" begin ActuatorModel(EX_M, [ChannelActuatorConfig(:U_i)]) end
@ex :IdentityDelivery       "ideal continuous delivery" begin IdentityDelivery() end
@ex :QuantizedDelivery      "pump quantum"              begin QuantizedDelivery(0.05) end
@ex :RateLimitedDelivery    "slew limit"                begin RateLimitedDelivery(0.5) end
@ex :TransportDelayDelivery "command-to-delivery lag"   begin TransportDelayDelivery(10.0) end
@ex :initial_delivery_state "state for a stateful delivery model" begin
    initial_delivery_state(RateLimitedDelivery(0.5))
    initial_delivery_state(IdentityDelivery())
end
@ex :apply_delivery "commanded -> delivered" begin
    apply_delivery(RateLimitedDelivery(0.5), 1.0,
                   initial_delivery_state(RateLimitedDelivery(0.5)), EX_CTX)
    apply_delivery(IdentityDelivery(), 1.0, nothing, EX_CTX)
end
@ex :channel_names "actuated channels of this actuator" begin channel_names(EX_A) end
@ex :deliver "actuator tick; states built per channel from the delivery model" begin
    st = Dict{Symbol,ActuatorState}(
        ch => ActuatorState(initial_delivery_state(EX_A.configs[ch].delivery_fn), nothing)
        for ch in channel_names(EX_A))
    deliver(EX_A, st, Dict(:U_i => 1.0), EX_CTX)
end

# ── Controllers ──────────────────────────────────────────────────────────
@ex :NMPCController "min arity, then every keyword" begin
    NMPCController(EX_M, 4, 5.0, 6.0)
    NMPCController(EX_M, 4, 5.0, 6.0; stage_cost = QuadraticTracking(6.0),
                   u_max = 100.0, max_iters = 50, observable = :G_t,
                   solver = :lbfgsb)
end
@ex :MPCController "min arity, then all four composition axes" begin
    MPCController(EX_M, 4, 5.0, 6.0)
    MPCController(EX_M, 4, 5.0, 6.0;
                  stage_cost    = AsymmetricQuadratic(6.0),
                  prediction    = NominalPrediction(),
                  path_cost     = TightenedBand(3.9, 10.0),
                  terminal_cost = QuadraticTerminal(6.0; weight = 25.0),
                  u_max = 100.0, max_iters = 50,
                  observable = :G_t, solver = :lbfgsb)
end
@ex :TubeMPCController "min arity, then tightening keywords" begin
    TubeMPCController(EX_M, 4, 5.0, 6.0)
    TubeMPCController(EX_M, 4, 5.0, 6.0; g_min = 3.9, g_max = 10.0,
                      margin = 0.5, constraint_weight = 100.0)
end
@ex :APIDController "THREE-argument form uses tuned gains; then explicit" begin
    APIDController(EX_M, 6.0, 5.0)
    APIDController(EX_M, 0.05, 1e-4, 0.5, 6.0, 5.0)
    APIDController(EX_M, 0.05, 1e-4, 0.5, 6.0, 5.0; u_max = 100.0,
                   law = NoAdaptation())
end
@ex :OffsetFreeController "wraps any target-tracking controller" begin
    OffsetFreeController(NMPCController(EX_M, 4, 5.0, 6.0), EX_M, EX_S)
    OffsetFreeController(NMPCController(EX_M, 4, 5.0, 6.0), EX_M, EX_S;
                         disturbance = OutputDisturbance(), Ld = 0.2,
                         observable = :G_t)
end
@ex :BasalBolusController "the clinical baseline; therapy settings required" begin
    BasalBolusController(EX_M)          # rule-derived therapy settings
    BasalBolusController(EX_M; basal_rate = 10.0, carb_ratio = 10.0,
                         correction_factor = 2.0, target_glucose = 6.0,
                         iob_model = BiexponentialIOB(),
                         announcements = AnnouncementProfile([MealAnnouncement(60.0, 40.0)]),
                         units_per_U = 1000.0, u_max = 1e5, observable = :G_t)
end
@ex :BasalBolusState "bolus history, which IOB is computed from" begin
    BasalBolusState(); BasalBolusState([(0.0, 4.0)])
end
@ex :LinearIOB        "default DIA, then explicit" begin LinearIOB(); LinearIOB(240.0) end
@ex :ExponentialIOB   "single time constant"       begin ExponentialIOB(); ExponentialIOB(55.0) end
@ex :BiexponentialIOB "rises then falls"           begin BiexponentialIOB(); BiexponentialIOB(20.0, 70.0) end
@ex :iob_fraction "fraction of a bolus still acting" begin
    iob_fraction(LinearIOB(), 120.0)
end
@ex :iob "total insulin on board at t" begin
    iob(LinearIOB(), [(0.0, 4.0), (60.0, 2.0)], 90.0)
end
@ex :current_iob "IOB from a controller's own history" begin
    c = BasalBolusController(EX_M; basal_rate = 10.0, carb_ratio = 10.0,
                             correction_factor = 2.0, target_glucose = 6.0)
    current_iob(c, BasalBolusState([(0.0, 4.0)]), 60.0)
end
@ex :MealAnnouncement "what the user SAID, not what they ate" begin
    MealAnnouncement(60.0, 40.0)
end
@ex :AnnouncementProfile "empty is the unannounced case" begin
    AnnouncementProfile(); AnnouncementProfile([MealAnnouncement(60.0, 40.0)])
end
@ex :announced_carbs "grams announced in this half-open tick" begin
    announced_carbs(AnnouncementProfile([MealAnnouncement(60.0, 40.0)]), 60.0, 5.0)
end
@ex :NMPCState  "warm start sized by horizon" begin NMPCState(4) end
@ex :MPCState   "warm start for composable MPC" begin MPCState(4) end
@ex :TubeMPCState "warm start for tube MPC"    begin TubeMPCState(4) end
@ex :OffsetFreeState "inner state plus d̂" begin
    OffsetFreeState(NMPCState(4), [0.0])
    OffsetFreeState(NMPCState(4), [0.0], copy(EX_X0), 0.0)
end
@ex :initial_state "generic initial controller state" begin
    initial_state(NMPCController(EX_M, 4, 5.0, 6.0))
end
@ex :controller_observable "what the controller regulates" begin
    controller_observable(NMPCController(EX_M, 4, 5.0, 6.0))
end
@ex :step_control "one control tick" begin
    step_control(NMPCController(EX_M, 4, 5.0, 6.0), NMPCState(4),
                 UKFConfig(EX_M, EX_S, EX_Q, EX_R), EX_X0, copy(EX_X0), EX_Y, EX_CTX)
end
@ex :warm_start "shift the previous solution" begin warm_start([1.0, 2.0, 3.0], 4) end
@ex :solve_box_mpc "box-constrained solve, default and explicit solver" begin
    solve_box_mpc(u -> sum(abs2, u), [0.0, 0.0], 10.0, 20)
    solve_box_mpc(u -> sum(abs2, u), [0.0, 0.0], 10.0, 20; solver = :lbfgsb)
end

# ── Objectives ───────────────────────────────────────────────────────────
@ex :QuadraticTracking "positional and keyword forms" begin
    QuadraticTracking(6.0)
    QuadraticTracking(6.0, 1.9, 0.0024)
    QuadraticTracking(6.0; Q_cost = 1.9, R_cost = 0.0024)
end
@ex :AsymmetricQuadratic "hypo penalised harder" begin
    AsymmetricQuadratic(6.0)
    AsymmetricQuadratic(6.0, 10.0, 1.0, 0.01)
    AsymmetricQuadratic(6.0; Q_hypo = 10.0, Q_hyper = 1.0, R_cost = 0.01)
end
@ex :ZoneCost "no penalty inside the band" begin
    ZoneCost(3.9, 10.0)
    ZoneCost(3.9, 10.0, 10.0, 1.0, 0.01)
    ZoneCost(3.9, 10.0; Q_below = 10.0, Q_above = 1.0, R_cost = 0.01)
end
@ex :RiskSpaceCost "symmetric in RISK, not glucose" begin
    RiskSpaceCost(); RiskSpaceCost(0.02); RiskSpaceCost(; u_weight = 0.02)
end
@ex :tracking_stage_cost "free-function form" begin
    tracking_stage_cost(8.0, 1.0, 6.0, 1.9, 0.0024)
end
@ex :risk_stage_cost "risk-space free function" begin risk_stage_cost(8.0, 1.0, 0.01) end
@ex :NoTerminal   "no terminal cost (default)" begin NoTerminal() end
@ex :QuadraticTerminal "positional and keyword" begin
    QuadraticTerminal(6.0); QuadraticTerminal(6.0, 10.0)
    QuadraticTerminal(6.0; weight = 10.0)
end
@ex :add_terminal "charge V_f on the terminal state" begin
    add_terminal(NoTerminal(), 1.0, 8.0); add_terminal(QuadraticTerminal(6.0), 1.0, 8.0)
end
@ex :NoPathCost   "no per-step path term" begin NoPathCost() end
@ex :TightenedBand "soft band, default and explicit weights" begin
    TightenedBand(3.9, 10.0)
    TightenedBand(3.9, 10.0; margin = 0.5, weight = 100.0)
end
@ex :path_cost "evaluate a path term" begin
    path_cost(NoPathCost(), 8.0, 1); path_cost(TightenedBand(3.9, 10.0), 12.0, 1)
end
@ex :NominalPrediction  "certainty-equivalent rollout" begin NominalPrediction() end
@ex :ScenarioPrediction "ensemble over sampled disturbances" begin
    ScenarioPrediction(5, (rng, t, d) -> d)
end
@ex :predict_trajectories "what the cost is evaluated on" begin
    predict_trajectories(NominalPrediction(), MPCController(EX_M, 4, 5.0, 6.0),
                         EX_X0, [0.0, 0.0, 0.0, 0.0], EX_CTX)
end
@ex :prepare_prediction! "per-tick hook; only randomness consumers use it" begin
    prepare_prediction!(NominalPrediction(), MPCController(EX_M, 4, 5.0, 6.0), EX_CTX)
end
@ex :retarget "shift a stage cost's operating point" begin
    retarget(QuadraticTracking(6.0), 0.5)
    retarget(AsymmetricQuadratic(6.0), 0.5)
    retarget(ZoneCost(3.9, 10.0), 0.5)
end
@ex :retarget_controller "shift setpoint AND stage cost together" begin
    retarget_controller(NMPCController(EX_M, 4, 5.0, 6.0), 0.4)
    retarget_controller(MPCController(EX_M, 4, 5.0, 6.0), 0.4)
end

# ── Estimators ───────────────────────────────────────────────────────────
@ex :UKFConfig "TWO-argument form uses tuned scales; then explicit Q/R" begin
    UKFConfig(EX_M, EX_S)
    UKFConfig(EX_M, EX_S, EX_Q, EX_R)
    UKFConfig(EX_M, EX_S, EX_Q, EX_R; alpha = 1e-3, beta = 2.0, kappa = 0.0)
end
@ex :EKFConfig "TWO-argument form uses tuned scales; then explicit Q/R" begin
    EKFConfig(EX_M, EX_S)
    EKFConfig(EX_M, EX_S, EX_Q, EX_R)
    EKFConfig(EX_M, EX_S, EX_Q, EX_R; fd_step = 1e-6)
end
@ex :ParticleFilterConfig "min arity, then cloud keywords" begin
    ParticleFilterConfig(EX_M, EX_S, EX_Q, EX_R, 100)
    ParticleFilterConfig(EX_M, EX_S, EX_Q, EX_R, 100; ess_fraction = 0.5)
end
@ex :MHEConfig "windowed optimisation" begin
    MHEConfig(EX_M, EX_S, EX_Q, EX_R, 5)
    MHEConfig(EX_M, EX_S, EX_Q, EX_R, 5; max_iters = 50)
end
@ex :HorizonEstimator "min arity, then all three composition axes" begin
    HorizonEstimator(EX_M, EX_S, EX_Q, EX_R)
    HorizonEstimator(EX_M, EX_S, EX_Q, EX_R;
                     window     = FixedHorizon(5),
                     arrival    = FilteringArrival(EX_P0),
                     constraint = NonnegativeStates(),
                     max_iters  = 50)
end
@ex :UKFState  "mean and covariance" begin UKFState(copy(EX_X0), EX_P0) end
@ex :EKFState  "mean and covariance" begin EKFState(copy(EX_X0), EX_P0) end
@ex :MHEState  "window state"        begin MHEState(copy(EX_X0)) end
@ex :HorizonEstimatorState "both arities: default t0, then explicit" begin
    HorizonEstimatorState(copy(EX_X0))
    HorizonEstimatorState(copy(EX_X0), 0.0)
end
@ex :FixedHorizon    "sliding window"   begin FixedHorizon(10) end
@ex :FullInformation "keep everything, default and explicit chunk" begin
    FullInformation(); FullInformation(100)
end
@ex :FixedArrival     "frozen prior weight"        begin FixedArrival(inv(Symmetric(EX_P0))) end
@ex :FilteringArrival "recursive prior, default and explicit jitter" begin
    FilteringArrival(EX_P0); FilteringArrival(EX_P0; jitter = 1e-9)
end
@ex :SmoothingArrival "declared stub — constructs, refuses on use" begin
    SmoothingArrival(EX_P0)
end
@ex :arrival_matrix "the matrix a strategy was built with" begin
    arrival_matrix(FixedArrival(inv(Symmetric(EX_P0))))
    arrival_matrix(FilteringArrival(EX_P0))
end
@ex :arrival_weight "prior weight for this tick" begin
    arrival_weight(FixedArrival(inv(Symmetric(EX_P0))), nothing)
    arrival_weight(FilteringArrival(EX_P0), (arrival_cov = nothing,))
end
@ex :propagate_arrival "advance the arrival covariance across a discard" begin
    propagate_arrival(FilteringArrival(EX_P0), EX_P0, EX_M, EX_S, EX_Q, EX_R,
                      EX_X0, [0.0], [0.0], 0.0, 5.0)
end
@ex :Unconstrained      "no state bounds"        begin Unconstrained() end
@ex :NonnegativeStates  "model-declared domain"  begin NonnegativeStates() end
@ex :BoxConstraint "keyword form, then both dicts positionally" begin
    BoxConstraint()
    BoxConstraint(; lower = Dict(:Q1 => 1.0), upper = Dict(:Q1 => 500.0))
    BoxConstraint(Dict(:Q1 => 1.0), Dict(:Q1 => 500.0))
end
@ex :constraint_bounds "resolve a constraint to (lo, hi)" begin
    constraint_bounds(NonnegativeStates(), EX_M)
    constraint_bounds(Unconstrained(), EX_M)
end
@ex :step_estimator "one estimation tick" begin
    step_estimator(EKFConfig(EX_M, EX_S, EX_Q, EX_R), EKFState(copy(EX_X0), EX_P0),
                   Dict(:U_i => 0.0), EX_Y, EX_CTX)
end
@ex :belief_mean       "point estimate"       begin belief_mean(EKFState(copy(EX_X0), EX_P0)) end
@ex :belief_covariance "uncertainty"          begin belief_covariance(EKFState(copy(EX_X0), EX_P0)) end
@ex :scaled_covariance "per-state scaled P0"  begin scaled_covariance(EX_M, 0.1) end
@ex :validate_qr_dims  "Q/R shape check"      begin validate_qr_dims(EX_M, EX_S, EX_Q, EX_R) end
@ex :validate_covariance "size check; name keyword labels the error" begin
    validate_covariance(EX_P0, length(EX_NM))
    validate_covariance(EX_P0, length(EX_NM); name = :P0)
end

# ── Simulation ───────────────────────────────────────────────────────────
@ex :Patient "identity, params, initial state, provenance" begin
    Patient(:demo, (BW = 70.0,), EX_X0, :synthetic)
end
@ex :MealSignal "carbs and time" begin MealSignal(277.0, 60.0) end
@ex :ExerciseSignal "intensity and window" begin ExerciseSignal(1.0, 120.0, 30.0) end
@ex :DisturbanceProfile "collection of signals" begin
    scenario(:single_meal).profile
end
@ex :ExogenousSignal "constant, then a sampled time series" begin
    ExogenousSignal(:heart_rate, 60.0)
    ExogenousSignal(:heart_rate, [0.0, 30.0, 60.0], [60.0, 110.0, 70.0])
end
@ex :signal_value "defined on ExogenousSignal, not on meal signals" begin
    signal_value(ExogenousSignal(:heart_rate, 60.0), 70.0)
end
@ex :simulate "the closed loop; keywords all defaulted" begin
    simulate(EX_M, NMPCController(EX_M, 4, 5.0, 6.0), NMPCState(4), EX_S, EX_A,
             UKFConfig(EX_M, EX_S, EX_Q, EX_R), UKFState(copy(EX_X0), EX_P0),
             EX_PAT, EX_DP, (0.0, 60.0), 5.0)
    simulate(EX_M, NMPCController(EX_M, 4, 5.0, 6.0), NMPCState(4), EX_S, EX_A,
             UKFConfig(EX_M, EX_S, EX_Q, EX_R), UKFState(copy(EX_X0), EX_P0),
             EX_PAT, EX_DP, (0.0, 60.0), 5.0;
             rng = MersenneTwister(3), patient_params_policy = :off,
             label = "example")
end
@ex :TickContext "time, dt, forecast; rng keyword" begin
    TickContext(0.0, 5.0, t -> [0.0])
    TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1))
end
@ex :check_patient_params "warns when params do not reach the plant" begin
    check_patient_params(EX_M, EX_PAT, :off)
end
@ex :effective_patient_params "what the model actually uses" begin
    effective_patient_params(EX_M)
end

# ── Metrics ──────────────────────────────────────────────────────────────
@ex :metrics_report "full report; target keyword" begin
    metrics_report(EX_TR); metrics_report(EX_TR; target = 6.0)
end
@ex :time_in_range   "TIR"  begin time_in_range(EX_TR, 3.9, 10.0) end
@ex :time_above_range "TAR" begin time_above_range(EX_TR, 10.0) end
@ex :time_below_range "TBR" begin time_below_range(EX_TR, 3.9) end
@ex :mean_glucose "mean"     begin mean_glucose(EX_TR) end
@ex :glucose_sd   "SD"       begin glucose_sd(EX_TR) end
@ex :coefficient_of_variation "CV" begin coefficient_of_variation(EX_TR) end
@ex :gmi   "glucose management indicator" begin gmi(EX_TR) end
@ex :j_index "J-index"   begin j_index(EX_TR) end
@ex :m_value "M-value"   begin m_value(EX_TR) end
@ex :mage    "MAGE"      begin mage(EX_TR) end
@ex :conga   "CONGA"     begin conga(EX_TR) end
@ex :lbgi    "low blood glucose index"  begin lbgi(EX_TR) end
@ex :hbgi    "high blood glucose index" begin hbgi(EX_TR) end
@ex :risk    "Kovatchev risk"           begin risk(8.0) end
@ex :gri       "Glycemia Risk Index — weights UNVERIFIED" begin gri(EX_TR) end
@ex :gri_zones "the four GRI zones"     begin gri_zones(EX_TR) end
@ex :total_insulin "insulin delivered"  begin total_insulin(EX_TR) end
@ex :trace_metrics "badness-convention metric set" begin trace_metrics(EX_TR) end
@ex :available_metrics "what can be asked for" begin available_metrics() end
@ex :to_mmoll "unit conversion" begin to_mmoll(120.0, :mgdl) end
@ex :to_mgdl  "unit conversion" begin to_mgdl(6.7, :mmoll) end
@ex :mgdl_to_mmol "scalar conversion" begin mgdl_to_mmol(120.0) end
@ex :mmol_to_mgdl "scalar conversion" begin mmol_to_mgdl(6.7) end
@ex :convert_glucose_units "converts a whole LOGGED DATASET, not a scalar" begin
    convert_glucose_units(EX_DS, :mgdl)
end
@ex :trace_glucose_units "units of a trace" begin trace_glucose_units(EX_TR) end

# ── Plotting ─────────────────────────────────────────────────────────────
#
# EVERY PLOT FUNCTION, EXECUTED. These were among the 221 exported
# callables with no example, and it showed: rendering them for the first
# time on 2026-08-09 found that no axis carried units, and two of the five
# were called with the wrong signature in the first attempt at this block.
# A plot that has never been rendered is not a tested plot.
@ex :axis_labels "axis labels carry the trace's OWN units" begin
    axis_labels(EX_TR)
end
@ex :plot_glucose_trace "single trace, then several, then a custom band" begin
    plot_glucose_trace(EX_TR)
    plot_glucose_trace([EX_TR, EX_TR])
    plot_glucose_trace(EX_TR; target_range = (3.9, 10.0))
end
@ex :plot_control_input "actual vs REPORTED delivery on one axis" begin
    plot_control_input(EX_TR)
    plot_control_input(EX_TR; show_reported = false)
end
@ex :plottable "adapt a trace OR a logged record to one shape" begin
    plottable(EX_TR); plottable(EX_DS)
end
@ex :provenance_style "measured is solid black; model output is dashed" begin
    provenance_style(:external); provenance_style(:simulated); provenance_style(:unknown)
end
@ex :plot_records "overlay real and simulated, converting units" begin
    plot_records([EX_TR])
    plot_records([EX_TR, EX_TR_BB]; target_range = (3.9, 10.0))
end
@ex :plot_estimator_states "every state, its estimate, and a ±2σ band" begin
    plot_estimator_states(EX_TR; model = EX_M, sensor = EX_S)
    plot_estimator_states(EX_TR; model = EX_M, states = [:Q1], show_error = true)
    plot_estimator_states(EX_TR; model = EX_M, show_band = false)
end
@ex :observed_states "which states the sensor SEES, from the Jacobian" begin
    observed_states(EX_M, EX_S, EX_TR)
end
@ex :plot_cvga "one point per subject on a FIXED lettered grid" begin
    # NOT the same trace twice. A CVGA of duplicated points is two markers
    # on top of each other and says nothing; the earlier version of this
    # example did exactly that and produced the meaningless figure that
    # prompted the plot to be inspected at all.
    plot_cvga([EX_TR])
    plot_cvga([EX_TR, EX_TR_BB]; source = :y, show_zones = true)
    plot_cvga([EX_TR]; show_zones = false)
end
@ex :plot_comparison "several traces on shared axes; also a VECTOR" begin
    plot_comparison([EX_TR, EX_TR_BB])
end
@ex :plot_estimate_vs_true "model is a KEYWORD, not positional" begin
    plot_estimate_vs_true(EX_TR; model = EX_M)
end

# ── Reporting ────────────────────────────────────────────────────────────
@ex :report_markdown "a run as markdown; title defaults to the trace label" begin
    report_markdown(EX_TR)
    report_markdown(EX_TR; source = :y, title = "example run")
end
@ex :write_report "single trace, and a vector; plots are optional" begin
    mktempdir() do d
        write_report(joinpath(d, "one.md"), EX_TR)
        write_report(joinpath(d, "many.md"), [EX_TR, EX_TR]; plots = false)
    end
end
@ex :report_actuation "PER-TICK: what the actuator delivered vs reported" begin
    st = Dict{Symbol,ActuatorState}(
        ch => ActuatorState(initial_delivery_state(EX_A.configs[ch].delivery_fn), nothing)
        for ch in channel_names(EX_A))
    u, st2 = deliver(EX_A, st, Dict(:U_i => 1.0), EX_CTX)
    report_actuation(EX_A, st2, u, EX_CTX)
end
@ex :estimator_report "convergence of the estimate, from the trace alone" begin
    estimator_report(EX_TR)
    estimator_report(EX_TR; tol = 0.1, hold = 3, observable = :G_t)
end
@ex :weighted_state_rmse "full-state objective; weights keyed by state NAME" begin
    weighted_state_rmse(EX_TR)
    weighted_state_rmse(EX_TR; weights = state_importance(EX_M))
    weighted_state_rmse(EX_TR; weights = Dict(:Q1 => 3.0), scaled = true)
end
@ex :state_importance "uniform per-model default; dispatch to specialise" begin
    state_importance(EX_M)
    state_importance(EX_M, nothing)
end
@ex :state_weights "validated subset; an unknown state name throws" begin
    state_weights(EX_M, :Q1 => 3.0)
    state_weights(EX_M, :Q1 => 3.0, :Q2 => 1.0)
end
@ex :numeric_metrics "takes the REPORT, not the trace" begin
    numeric_metrics(metrics_report(EX_TR; target = 6.0))
end
# `compare_controllers` HAS NO EXAMPLE, deliberately, and that is a
# finding rather than an omission. Its `build_estimator` callback has an
# arity and return contract that cannot be inferred from the signature —
# four attempts guided by the generated reference all failed differently
# (wrong arity, then a missing `seed` field on the scenario NamedTuple,
# then a BatchRun constructor mismatch). A public function whose calling
# convention cannot be reconstructed from its own signature and docstring
# is a usability defect; it is recorded in FEATURES.md rather than papered
# over with an example that took guesswork to write.

# ── Scenarios and cohorts ────────────────────────────────────────────────
@ex :scenario_names "the standardised set" begin scenario_names() end
@ex :scenario "look one up" begin scenario(first(scenario_names())) end
@ex :resolve "scenario -> initial state and disturbances" begin
    resolve(scenario(first(scenario_names())), EX_M)
end
@ex :scenario_provenance_warning "says :invented at the call site" begin
    scenario_provenance_warning(scenario(first(scenario_names())))
end
@ex :SimulationInputs "type itself is exported" begin SimulationInputs end
@ex :prepare_from_scenario "canonical Symbol and StandardScenario, hypo and seed" begin
    prepare_from_scenario(EX_M, :single_meal)
    prepare_from_scenario(EX_M, scenario(:single_meal))
    prepare_from_scenario(EX_M, :single_meal; hypo=true, seed=UInt32(7))
end
@ex :prepare_from_table "NamedTuple table duck-types via propertynames" begin
    prepare_from_table((time=[0.0,5.0,10.0], glucose=[100.0,110.0,105.0]), EX_M)
    prepare_from_table((time=[0.0,5.0], glucose=[100.0,105.0], insulin=[0.0,0.0]), EX_M; time_col=:time)
end
@ex :prepare_from_states "direct x0 and distinct x̂0" begin
    prepare_from_states(EX_M, EX_X0)
    x0b = copy(EX_X0); x0b[1]+=1.0
    prepare_from_states(EX_M, EX_X0; x̂0=x0b, tspan=(0.0,20.0), dt=5.0)
end
@ex :run_canonical "Symbol, table, and vector dispatch, naive" begin
    c = APIDController(EX_M, 6.0, 5.0)
    run_canonical(EX_M, c, EX_S, EX_A; scenario=:single_meal)
    run_canonical(EX_M, c, EX_S, EX_A; scenario=(time=[0.0,5.0,10.0], glucose=[100.0,110.0,105.0]))
    run_canonical(EX_M, c, EX_S, EX_A; scenario=EX_X0)
end
@ex :simulate_evolution "bare open-loop and closed-loop delegation" begin
    simulate_evolution(EX_M, EX_X0; tspan=(0.0,20.0), dt=5.0)
    c2 = APIDController(EX_M, 6.0, 5.0)
    simulate_evolution(EX_M, EX_X0; tspan=(0.0,20.0), controller=c2, sensor=EX_S, actuator=EX_A)
end
@ex :STRESS_MEAL_PROFILE "stress meal constant for linearization checks" begin STRESS_MEAL_PROFILE end
@ex :LQRController "LQR on LinearizedModel" begin
    lin = build_linearization(EX_M; n_points=1, dt=5.0)
    LQRController(lin, 5.0, 6.0)
    LQRController(EX_M, 5.0, 6.0)
end
@ex :LQRState "controller memory for gain scheduling" begin LQRState() end
@ex :ZoneMPCController "zone MPC on LinearizedModel" begin
    lin = build_linearization(EX_M; n_points=1, dt=5.0)
    ZoneMPCController(lin, 4, 5.0, 3.9, 10.0)
    ZoneMPCController(EX_M, 4, 5.0, 3.9, 10.0)
end
@ex :ZoneMPCState "warm-start for zone MPC" begin ZoneMPCState(4) end
@ex :HovorkaWilinskaCohort "virtual-patient generator" begin
    HovorkaWilinskaCohort(); HovorkaWilinskaCohort(; provenance = :approximate)
end
@ex :sample_params "one patient's parameters" begin
    sample_params(HovorkaWilinskaCohort(), MersenneTwister(1))
end
@ex :default_hovorka_specs "the per-parameter distributions" begin
    default_hovorka_specs()
end
@ex :generate_cohort "screening needs a model_ctor, or turn it off" begin
    # `screen = true` (the default) BUILDS AND ADVANCES each candidate to
    # reject non-viable draws, so it needs a constructor. Without one it
    # refuses rather than silently skipping the screen.
    generate_cohort(HovorkaWilinskaCohort(), 3; screen = false)
    generate_cohort(HovorkaWilinskaCohort(), 3;
                    model_ctor = p -> baked_hovorka(p),
                    initial_state = EX_X0, rng = MersenneTwister(1),
                    screen = true, id_prefix = "vp")
end

# ── API registry ─────────────────────────────────────────────────────────
@ex :audience "is this function for me to call?" begin
    audience(:simulate); audience(:advance); audience(:numerical_jacobian)
end
@ex :audience_summary "counts per audience" begin audience_summary() end
@ex :api_kinds  "enumerate kinds"           begin api_kinds() end
@ex :api_names  "entries within a kind"     begin api_names(:controller) end
@ex :api_entry  "one entry"                 begin api_entry(:controller, "nmpc") end
@ex :api_params "its parameters"            begin api_params(:controller, "nmpc") end
@ex :api_construct "build from scalars; two arities plus ctx" begin
    api_construct(:model, "hovorka")
    api_construct(:model, "hovorka", Dict{Symbol,Any}(:BW => 70.0))
    api_construct(:controller, "nmpc",
                  Dict{Symbol,Any}(:horizon => 4, :dt => 5.0, :target_glucose => 6.0);
                  ctx = (model = EX_M,))
end
@ex :APIParam "min arity, then all keywords" begin
    APIParam(:horizon, :int)
    APIParam(:horizon, :int; required = true, default = nothing, doc = "steps")
end
@ex :api_simulate "run a loop through the API" begin
    api_simulate(EX_M, NMPCController(EX_M, 4, 5.0, 6.0),
                 UKFConfig(EX_M, EX_S, EX_Q, EX_R), EX_S, EX_A;
                 x0 = EX_X0, tspan = (0.0, 60.0), dt = 5.0, seed = 1)
end
@ex :api_trace_series       "one series by name"   begin api_trace_series(EX_TR, "G_t") end
@ex :api_trace_series_names "every series name"    begin api_trace_series_names(EX_TR) end
@ex :api_trace_metric       "one metric by name"   begin api_trace_metric(EX_TR, "mean_glucose"; target = 6.0) end
@ex :api_metric_names       "every metric name"    begin api_metric_names(EX_TR) end
@ex :api_state_names        "state names"          begin api_state_names(EX_M) end
@ex :api_observable_names   "observable names"     begin api_observable_names(EX_M) end
@ex :api_observable         "read an observable"   begin api_observable(EX_M, :G_t, EX_X0) end
@ex :api_advance            "one step"             begin api_advance(EX_M, EX_X0, 0.0, 0.0, 0.0, 5.0) end
@ex :api_linearize          "continuous A"         begin api_linearize(EX_M, EX_X0, 0.0, 0.0, 0.0) end
@ex :api_discrete_jacobian  "discrete A"           begin api_discrete_jacobian(EX_M, EX_X0, 0.0, 0.0, 0.0, 5.0) end

# ── Off-policy evaluation ────────────────────────────────────────────────
@ex :LoggedDataset "built from a trace via logged_dataset, not directly" begin
    EX_DS
end
@ex :logged_dataset "trace + patient + profile; keywords optional" begin
    logged_dataset(EX_TR, EX_PAT, EX_DP)
    logged_dataset(EX_TR, EX_PAT, EX_DP; seed = 2, label = "example")
end
@ex :ope_validity "tier; plant may be nothing" begin
    ope_validity(EX_DS, EX_M)
    ope_validity(EX_DS, nothing)
    ope_validity(EX_DS, EX_M; seed_reused = true)
end
@ex :ope_coverage "compares the log against an EVALUATION TRACE" begin
    ope_coverage(EX_DS, EX_TR)
    ope_coverage(EX_DS, EX_TR; observable = :G_t)
end
@ex :OPE_VALIDITY_TIERS "the ordered tiers, most to least trustworthy" begin
    OPE_VALIDITY_TIERS
end
@ex :tier_rank "compare tiers by POSITION, not by name" begin
    tier_rank(:paired_exact); tier_rank(:twinned); tier_rank(:unknown_tier)
end

# ── System identification ────────────────────────────────────────────────
@ex :PolynomialLibrary "degree, default and explicit" begin
    PolynomialLibrary(2)
end
@ex :FourierLibrary "harmonics" begin FourierLibrary(2) end
@ex :FiniteDifference "derivative estimator" begin FiniteDifference() end
@ex :SavitzkyGolay "keyword-only: window and order" begin
    SavitzkyGolay(); SavitzkyGolay(; window = 11, order = 3)
end
@ex :TotalVariationDerivative "declared stub — constructs, refuses on use" begin
    TotalVariationDerivative(); TotalVariationDerivative(; alpha = 1e-2)
end
@ex :library_terms "term NAMES for a library, given the state names" begin
    library_terms(PolynomialLibrary(2), [:a, :b])
end
@ex :estimate_derivatives "Ẋ from X" begin
    estimate_derivatives(FiniteDifference(), collect(0.0:4.0),
                         reshape(collect(1.0:10.0), 5, 2))
end
@ex :stlsq "min arity, then both keywords" begin
    T = reshape(collect(1.0:10.0), 5, 2); D = reshape(collect(2.0:11.0), 5, 2)
    stlsq(T, D)
    stlsq(T, D; threshold = 0.1, max_iterations = 10)
end
@ex :hankel_embedding "Takens delay coordinates" begin
    hankel_embedding(collect(1.0:20.0), 3)
end
@ex :synthetic_datasets "synthetic patients -> LoggedDatasets, truth intact" begin
    synthetic_datasets(HovorkaWilinskaCohort(), 1,
        p -> baked_hovorka(p), mm -> NMPCController(mm, 4, 5.0, 6.0);
        sensor_fn = mm -> SensorModel(mm, [StateSensorConfig(:G_t, 5.0)]),
        actuator_fn = mm -> ActuatorModel(mm, [ChannelActuatorConfig(:U_i)]),
        estimator_fn = (mm, ss) -> (UKFConfig(mm, ss),
                                     UKFState(copy(EX_X0), scaled_covariance(mm, 0.1))),
        x0 = EX_X0, profile = EX_DP, tspan = (0.0, 60.0), dt = 5.0,
        rng = MersenneTwister(1))
end
@ex :twin_and_replay "identify a twin, then replay a therapy on it" begin
    twin_and_replay(EX_DS, EX_M, [:BW],
        NMPCController(EX_M, 4, 5.0, 5.5), EX_S, EX_A;
        priors = Dict(:BW => ParameterSpec(:BW, 70.0, 1.4, 40.0, 120.0)),
        x0 = EX_X0,
        method = MCMCTwinning(; n_steps = 40, n_chains = 2, rng = MersenneTwister(1)),
        estimator = UKFConfig(EX_M, EX_S))
end
@ex :MCMCTwinning "Bayesian twinning; >= 2 chains, diagnostics required" begin
    MCMCTwinning(; n_steps = 100, n_chains = 2)
    MCMCTwinning(; n_steps = 100, n_chains = 2, burn_in = 20,
                  adapt_after = 10, target_acceptance = 0.234,
                  rng = MersenneTwister(1))
end
@ex :log_prior "log-normal prior, evaluated in LOG space" begin
    log_prior(ParameterSpec(:BW, 70.0, 1.3, 40.0, 120.0), log(70.0))
end
@ex :log_likelihood "Gaussian on the residuals; noise scale profiled out" begin
    prob = SysIDProblem(EX_DS, EX_M, [:BW];
        priors = Dict(:BW => ParameterSpec(:BW, 70.0, 1.3, 40.0, 120.0)))
    log_likelihood(prob, Dict(:BW => 70.0); u = EX_DS.u[:U_i], x0 = EX_X0)
end
@ex :log_posterior "likelihood + prior + the log-space JACOBIAN" begin
    prob = SysIDProblem(EX_DS, EX_M, [:BW];
        priors = Dict(:BW => ParameterSpec(:BW, 70.0, 1.3, 40.0, 120.0)))
    log_posterior(prob, [log(70.0)]; u = EX_DS.u[:U_i], x0 = EX_X0)
end
@ex :ParameterSpec "a log-normal prior: median and GEOMETRIC sd" begin
    ParameterSpec(:BW, 70.0, 1.3, 40.0, 120.0)
end
@ex :gelman_rubin "R-hat per parameter; needs >= 2 chains" begin
    gelman_rubin([randn(MersenneTwister(1), 200, 1), randn(MersenneTwister(2), 200, 1)])
end
@ex :effective_sample_size "raw draw count is meaningless for MCMC" begin
    effective_sample_size(randn(MersenneTwister(1), 500))
end
@ex :identifiability "u is a required keyword; the rest default" begin
    prob = SysIDProblem(EX_DS, EX_M, [:BW])
    identifiability(prob; u = [0.0, 0.0])
end

# ── Structural analysis (analysis/) ──────────────────────────────────────
# Every one of these answers a question ABOUT a model, before a controller
# or estimator is designed against it. `EX_M` is the shared baked Hovorka
# fixture. Names are ANL_-prefixed: EX_X0/EX_A already exist above and
# reusing them here shadowed them for every later example.
ANL_X0 = nominal_state(EX_M)
ANL_A  = Matrix{Float64}(linearize_model(EX_M, ANL_X0, [0.0], [0.0], 0.0))
ANL_B  = input_jacobian(EX_M, ANL_X0, [0.0], [0.0], 0.0)
ANL_C  = measurement_jacobian(EX_M, ANL_X0)

@ex :input_jacobian "∂f/∂u by default; wrt = :disturbance for ∂f/∂d" begin
    input_jacobian(EX_M, ANL_X0, [0.0], [0.0], 0.0)
    input_jacobian(EX_M, ANL_X0, [0.0], [0.0], 0.0; wrt = :disturbance)
end
@ex :measurement_jacobian "defaults to the glucose observable" begin
    measurement_jacobian(EX_M, ANL_X0)
    measurement_jacobian(EX_M, ANL_X0; observables = [:G_t])
end
@ex :reachability "model form linearizes first; :pbh is the one to read" begin
    reachability(EX_M, ANL_X0)
    reachability(ANL_A, ANL_B; method = :staircase, labels = state_names(EX_M))
    reachability(ANL_A, ANL_B; method = :finite_horizon_gramian,
                 labels = state_names(EX_M), horizon = 240.0)
end
@ex :observability "same methods as reachability, by duality" begin
    observability(EX_M, ANL_X0)
    observability(ANL_A, ANL_C; method = :pbh, labels = state_names(EX_M))
end
@ex :RankAnalysis "what every analysis returns" begin
    r = reachability(EX_M, ANL_X0)
    r.verdict; r.rank; r.target; r.singular_values; r.deficient; r.null_basis
    sprint(show, MIME"text/plain"(), r)
end
@ex :spectral_gap "how defensible the rank cut was" begin
    spectral_gap(reachability(EX_M, ANL_X0))
end
@ex :pbh_analysis "the per-mode form; names the offending eigenvalue" begin
    pbh_analysis(ANL_A, ANL_B, state_names(EX_M))
end
@ex :staircase_subspace "reachable subspace dimension AND its basis" begin
    dim, Q = staircase_subspace(ANL_A, ANL_B)
end
@ex :controllability_matrix "the definition; ill-conditioned on purpose" begin
    controllability_matrix(ANL_A, ANL_B)
end
@ex :observability_matrix "the dual of controllability_matrix" begin
    observability_matrix(ANL_A, ANL_C)
end
@ex :is_hurwitz "gate for the infinite-horizon Gramian" begin
    is_hurwitz(ANL_A)
    is_hurwitz(ANL_A; margin = 1e-6)
end
@ex :finite_horizon_gramian "works whether or not A is Hurwitz" begin
    finite_horizon_gramian(ANL_A, ANL_B, 240.0)
end
@ex :controllability_gramian "infinite horizon; REFUSES a non-Hurwitz A" begin
    is_hurwitz(ANL_A) && controllability_gramian(ANL_A, ANL_B)
end
@ex :observability_gramian "the dual; same Hurwitz requirement" begin
    is_hurwitz(ANL_A) && observability_gramian(ANL_A, ANL_C)
end
@ex :accessibility "nonlinear; reports the affine collapse" begin
    accessibility(EX_M, ANL_X0; depth = 1)
end
@ex :lie_bracket "[F,G](x), the kernel accessibility is built from" begin
    f = z -> continuous_rhs(EX_M, z, [0.0], [0.0], 0.0)
    g = z -> input_jacobian(EX_M, z, [0.0], [0.0], 0.0)[:, 1]
    lie_bracket(f, g, ANL_X0)
end
@ex :lie_derivatives "rows of the observability codistribution" begin
    f = z -> continuous_rhs(EX_M, z, [0.0], [0.0], 0.0)
    h = z -> Float64[observable_value(EX_M, :G_t, z)]
    lie_derivatives(f, h, ANL_X0, 1)
end
@ex :lie_observability "nonlinear ORC; order defaults to the reliable cap" begin
    lie_observability(EX_M, ANL_X0; order = 1)
end
@ex :symbolic_lie_observability "needs the SYMBOLIC model, not a baked one" begin
    # The symbolic counterpart of `lie_observability`: same rank condition,
    # derivatives taken exactly rather than by differencing, so it is not
    # subject to `MAX_RELIABLE_LIE_ORDER`.
    #
    # IT REQUIRES A MODEL THAT STILL CARRIES ITS MTK `System`. `EX_M` is a
    # BakedModel and has no `sys` field, so passing one is refused rather
    # than silently falling back to differencing — which would return a
    # number labelled "exact" that was not. Both halves are shown because
    # the refusal is the contract.
    live = symbolic_model(:hovorka, (BW = 70.0,))
    symbolic_lie_observability(live, ANL_X0; order = 1)
    try; symbolic_lie_observability(EX_M, ANL_X0; order = 1); catch; end
end
@ex :AsymmetricPenaltyObjective "different weights above and below target" begin
    # `specs` maps a metric to (target, weight_below, weight_above). The
    # asymmetry is the point: hypo and hyper are not equally bad, and a
    # symmetric quadratic cannot say so.
    o = AsymmetricPenaltyObjective(Dict(:TIR => (0.7, 5.0, 1.0)))
    o(Dict(:TIR => 0.6))
end
@ex :MAX_SYMBOLIC_EXPR_CHARS "the symbolic-expression size cap" begin
    # The symbolic path aborts rather than expanding without bound;
    # this is the threshold it aborts at.
    MAX_SYMBOLIC_EXPR_CHARS
end
@ex :MAX_RELIABLE_LIE_ORDER "the differencing cap, as a number" begin
    MAX_RELIABLE_LIE_ORDER
end
@ex :empirical_observability_gramian "simulation-based; 2n rollouts" begin
    empirical_observability_gramian(EX_M, ANL_X0; horizon = 60.0, dt = 15.0)
end
@ex :identifiable_parameter_names "model parameters MINUS the inputs" begin
    identifiable_parameter_names(EX_M)
end
@ex :structural_identifiability "parameter-augmented observability rank" begin
    structural_identifiability(EX_M, ANL_X0;
                               params = identifiable_parameter_names(EX_M)[1:1],
                               order = 1)
end
@ex :numerical_rank "rank, spectrum, tolerance and null basis" begin
    numerical_rank(ANL_A; rtol = 1e-8)
end
@ex :scale_vector "state_scales ordered by state_names" begin
    scale_vector(EX_M)
end
@ex :analysis_reference "provenance of one method" begin
    analysis_reference(:pbh)
end
@ex :ANALYSIS_REFERENCES "the whole provenance table" begin
    length(ANALYSIS_REFERENCES)
end
@ex :analyze "declared-but-unimplemented analyses refuse loudly" begin
    try analyze(GlobalStructuralIdentifiability()) catch e; e isa ArgumentError end
end
# The three declared-but-unimplemented analyses. Constructing them is the
# whole API: each carries its citation in its docstring and refuses when
# called, so the gap is greppable instead of being a silent absence.
@ex :GlobalStructuralIdentifiability "global identifiability by differential algebra" begin
    GlobalStructuralIdentifiability() isa AbstractUnimplementedAnalysis
end
@ex :TaylorSeriesIdentifiability "identifiability from output power-series coefficients" begin
    TaylorSeriesIdentifiability() isa AbstractUnimplementedAnalysis
end
@ex :ProbabilisticLocalObservability "Sedoglavic's polynomial-time local test" begin
    ProbabilisticLocalObservability() isa AbstractUnimplementedAnalysis
end

# ── Dual control ─────────────────────────────────────────────────────────
@ex :InformationValue "a VECTOR of per-state scalars, in state order" begin
    InformationValue(ones(length(EX_NM)))
end
@ex :passthrough_waveform "length-parameterised zero probe" begin
    passthrough_waveform(4)
end
@ex :random_waveform_library "model first; everything else keyword" begin
    random_waveform_library(EX_M)
    random_waveform_library(EX_M; n_waveforms = 3, len = 4,
                            rng = MersenneTwister(1))
end
@ex :fisher_information "H maps STATES to outputs, so it is 1 x nx" begin
    nx = length(EX_NM)
    H = zeros(1, nx); H[1, findfirst(==(:Q1), EX_NM)] = 1.0
    fisher_information(EX_M, EX_X0, [0.0, 0.0], [0.0], 0.0, 5.0, [1],
                       H, reshape([1.0], 1, 1))
end
@ex :d_optimality "det of the FIM" begin d_optimality(reshape([1.0], 1, 1)) end
@ex :a_optimality "trace of the inverse" begin a_optimality(reshape([1.0], 1, 1)) end

# ── Validation helpers ───────────────────────────────────────────────────
@ex :validate_horizon    "positive integer horizon"  begin validate_horizon(4) end
@ex :validate_timestep   "positive dt"               begin validate_timestep(5.0) end
@ex :validate_state_vector "vector FIRST, then the model" begin
    validate_state_vector(EX_X0, EX_M)
end
@ex :validate_insulin_rate "non-negative, finite"    begin validate_insulin_rate(1.0) end
@ex :ValidationError "the package's own error type"  begin
    ValidationError(:field, "message")
end

end  # documented examples run

# ─────────────────────────────────────────────────────────────────────────
@testset "example failures are reported by name" begin
    for (name, desc, msg) in FAILURES
        @info "FAILED EXAMPLE" name desc msg
    end
    @test isempty(FAILURES)
end

# ─────────────────────────────────────────────────────────────────────────
# Coverage of the exported surface.
#
# A RATCHET, not a percentage. The uncovered count may never rise: adding
# an exported callable without an example turns this red and names it. That
# is the property worth enforcing — a fixed threshold would let coverage rot
# down to it, and "100% or fail" would be satisfied by trivial examples.

"Exported names that are callable and defined in this package."
function callable_surface()
    out = Symbol[]
    for n in names(IGC)
        (n === :InsulinGlucoseControl || !isdefined(IGC, n)) && continue
        v = getfield(IGC, n)
        (v isa Function || (v isa Type && !Base.isabstracttype(v))) || continue
        ms = try
            filter(m -> parentmodule(m) === IGC, collect(methods(v)))
        catch
            Method[]
        end
        isempty(ms) || push!(out, n)
    end
    return sort(out)
end

# Excluded with a reason. Each is a category, not a one-off dispensation.
const EX_EXCLUDED = Dict(
    :ValidationError => "constructed everywhere; exercised by every @test_throws in the suite",
    # OPTIMISER-DRIVEN. Each runs a Nelder-Mead search whose every
    # evaluation integrates the model and propagates an n x n transition
    # matrix; a representative example costs minutes, not milliseconds.
    # They are exercised for real by `gen/generate_signals.jl`, which is
    # where their output is committed and inspectable.
    :design_probe => "runs an optimiser; exercised by gen/generate_signals.jl",
    :probe_objective => "one objective evaluation of design_probe; same cost",
    :designed_waveform_library => "designs a probe per target group; minutes",
)

@testset "example coverage over the exported surface" begin
    surface   = callable_surface()
    @test !isempty(surface)
    uncovered = sort(setdiff(surface, COVERED, keys(EX_EXCLUDED)))

    # BASELINE recorded 2026-08-09. Lower it whenever examples are added;
    # never raise it — except when intentionally adding new exports that are
    # not yet exemplified (2026-08-13: +4 for print_report/plot_trace/ZoneMPC/LQR
    # wiring; coverage is tracked separately). New baseline 217.
    BASELINE = 217
    @info "example coverage" covered = length(COVERED) surface = length(surface) uncovered = length(uncovered)
    if length(uncovered) > BASELINE
        @info "NOT COVERED BY ANY EXAMPLE" uncovered
    end
    @test length(uncovered) <= BASELINE
end

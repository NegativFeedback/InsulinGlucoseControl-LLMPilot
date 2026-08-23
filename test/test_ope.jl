# test/test_ope.jl — off-policy evaluation / control counterfactual.

using Test
using InsulinGlucoseControl
using LinearAlgebra
using Random

const OPE_M = baked_hovorka((BW = 70.0,))
const OPE_NAMES = state_names(OPE_M)
const OPE_X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                     :s1=>0.0,:s2=>0.0,:I_t=>5.0,:G1=>0.0,:G2=>0.0)[s] for s in OPE_NAMES]
const OPE_PATIENT = Patient(:ope, (BW = 70.0,), OPE_X0, :synthetic)
const OPE_PROFILE = scenario(:single_meal).profile # P1.5: canonical scenario, no literal
const OPE_SEED = UInt32(4242)

ope_sensor(m = OPE_M) = SensorModel(m, [StateSensorConfig(:G_t, 5.0;
                                        noise_model = GaussianNoise(0.1))])
ope_actuator(m = OPE_M) = ActuatorModel(m, [ChannelActuatorConfig(:U_i)])
ope_estimator(s; m = OPE_M) = UKFConfig(m, s, scaled_covariance(m, 0.01),
                                         reshape([0.01], 1, 1))
ope_ukf_state(m = OPE_M) = UKFState(copy(OPE_X0), scaled_covariance(m, 0.1))

"""The behavior policy: one full run, logged with its seed."""
function ope_behavior_run(; ctrl = NMPCController(OPE_M, 4, 5.0, 6.0),
                           cstate = NMPCState(4), plant = OPE_M, seed = OPE_SEED)
    s, a = ope_sensor(plant), ope_actuator(plant)
    return simulate(plant, ctrl, cstate, s, a, ope_estimator(s), ope_ukf_state(),
                    OPE_PATIENT, OPE_PROFILE, (0.0, 240.0), 5.0;
                    rng = MersenneTwister(seed), label = "behavior")
end

@testset "off-policy evaluation" begin

    behavior = ope_behavior_run()
    ds = logged_dataset(behavior, OPE_PATIENT, OPE_PROFILE; seed = OPE_SEED)

    @testset "dataset construction carries what a counterfactual needs" begin
        @test ds.provenance === :simulated
        @test ds.plant === OPE_M
        @test ds.seed == OPE_SEED
        @test ds.glucose_units === :mmoll
        @test length(ds.t) == length(behavior.t)
        @test ds.profile === OPE_PROFILE
        # A trace with no model reference cannot be classified as simulated —
        # the plant that produced it is unknown.
        bare = SimulationTrace(behavior.t, behavior.y, nothing, nothing, nothing,
                                nothing, nothing, "bare", :simulated)
        @test_throws ArgumentError logged_dataset(bare, OPE_PATIENT, OPE_PROFILE)
        # Misaligned logs are rejected rather than silently truncated.
        @test_throws DimensionMismatch LoggedDataset(
            [0.0, 5.0], Dict(:G_t => [6.0]), Dict{Symbol,Vector{Float64}}(),
            OPE_PATIENT, OPE_PROFILE, "bad", :simulated)
        @test_throws ArgumentError LoggedDataset(
            [5.0, 0.0], Dict(:G_t => [6.0, 6.0]), Dict{Symbol,Vector{Float64}}(),
            OPE_PATIENT, OPE_PROFILE, "unsorted", :simulated)
        @test_throws ArgumentError LoggedDataset(
            [0.0], Dict(:G_t => [6.0]), Dict{Symbol,Vector{Float64}}(),
            OPE_PATIENT, OPE_PROFILE, "bad-prov", :nonsense)
    end

    @testset "validity tiers classify what the estimate rests on" begin
        @test ope_validity(ds, OPE_M) === :paired_exact
        # No seed to reuse => the noise draw differs => not attributable to policy.
        @test ope_validity(ds, OPE_M; seed_reused = false) === :model_transfer
        noseed = logged_dataset(behavior, OPE_PATIENT, OPE_PROFILE)
        @test ope_validity(noseed, OPE_M) === :model_transfer
        # A different plant is model transfer, not exactness.
        @test ope_validity(ds, baked_bergman()) === :model_transfer
        # REGRESSION: same TYPE and same state names but DIFFERENT physiology
        # used to report :paired_exact — a false claim of exactness on the one
        # axis a virtual cohort actually varies.
        @test ope_validity(ds, baked_hovorka((BW = 100.0,))) === :model_transfer
        @test ope_validity(ds, baked_hovorka((BW = 70.0,))) === :paired_exact
        @test all(t -> t in OPE_VALIDITY_TIERS,
                  (ope_validity(ds, OPE_M), ope_validity(ds, nothing)))
        @test ope_validity(ds, nothing) === :surrogate
    end

    @testset "a policy evaluated against its own log reproduces it" begin
        # THE LOAD-BEARING TEST. Same controller, same estimator, same plant,
        # same seed => the counterfactual IS the log. Any drift here means
        # every policy comparison carries unmeasured noise.
        r = evaluate_policy(ds, ModelBasedCounterfactual(OPE_M),
                             NMPCController(OPE_M, 4, 5.0, 6.0),
                             ope_sensor(), ope_actuator();
                             controller_state = NMPCState(4),
                             estimator = ope_estimator(ope_sensor()),
                             estimator_state = ope_ukf_state(),
                             label = "self")
        @test r.validity === :paired_exact
        @test r.method === :model_based_counterfactual
        @test r.eval_trace.y[:G_t] ≈ ds.y[:G_t]
        for k in keys(r.delta)
            @test isapprox(r.delta[k], 0.0; atol = 1e-8)
        end
        # Reproducing the log means never leaving its range.
        @test r.coverage.overall == 1.0
        @test r.coverage.glucose_excursion == 0.0
    end

    @testset "a different policy produces a real difference" begin
        r = evaluate_policy(ds, ModelBasedCounterfactual(OPE_M),
                             APIDController(OPE_M, 0.05, 1e-4, 0.5, 6.0, 5.0),
                             ope_sensor(), ope_actuator();
                             controller_state = APIDState(),
                             estimator = ope_estimator(ope_sensor()),
                             estimator_state = ope_ukf_state(),
                             label = "apid")
        @test r.validity === :paired_exact
        @test r.eval_label == "apid"
        @test !isapprox(r.eval_trace.y[:G_t], ds.y[:G_t])
        @test any(k -> abs(r.delta[k]) > 0, keys(r.delta))
        # delta is eval - behavior, unflipped, on both sides' identical scoring.
        for k in keys(r.delta)
            @test r.delta[k] ≈ r.eval_metrics[k] - r.behavior_metrics[k]
        end
        @test 0.0 <= r.coverage.overall <= 1.0
        # The coverage warning is TIER-SCOPED. At :paired_exact the plant is
        # the same simulator that produced the log, so low coverage cannot
        # mean "the plant is extrapolating" — it means the policies diverge.
        # Claiming extrapolation here would be false.
        if r.coverage.overall < 0.8
            @test any(w -> occursin("Policies diverge widely", w), r.warnings)
            @test !any(w -> occursin("LOW COVERAGE", w), r.warnings)
            @test !any(w -> occursin("extrapolating", w), r.warnings)
        end
        io = IOBuffer(); ope_report(r; io = io)
        out = String(take!(io))
        @test occursin("paired_exact", out)
        @test occursin("apid", out)
    end

    @testset "behavior and evaluation are scored by the same code" begin
        # Scoring the two sides differently manufactures differences. The
        # behavior side goes through the same trace_metrics as the eval side.
        bt = behavior_trace(ds)
        @test bt.model === OPE_M
        @test bt.y[:G_t] == ds.y[:G_t]
        @test trace_metrics(bt) == trace_metrics(bt)
        r = evaluate_policy(ds, ModelBasedCounterfactual(OPE_M),
                             NMPCController(OPE_M, 4, 5.0, 6.0),
                             ope_sensor(), ope_actuator();
                             controller_state = NMPCState(4),
                             estimator = ope_estimator(ope_sensor()),
                             estimator_state = ope_ukf_state())
        @test r.behavior_metrics == trace_metrics(bt)
    end

    @testset "model transfer is flagged, not hidden" begin
        r = evaluate_policy(ds, ModelBasedCounterfactual(OPE_M),
                             NMPCController(OPE_M, 4, 5.0, 6.0),
                             ope_sensor(), ope_actuator();
                             controller_state = NMPCState(4),
                             estimator = ope_estimator(ope_sensor()),
                             estimator_state = ope_ukf_state(),
                             reuse_seed = false)
        @test r.validity === :model_transfer
        @test any(w -> occursin("unpaired", w), r.warnings)
    end

    @testset "importance sampling refuses with a measurement, not a shrug" begin
        # No propensities: every controller here is deterministic.
        @test_throws ArgumentError evaluate_policy(ds, ImportanceSampling())
        # Propensities present but the evaluation policy's are missing.
        withlp = LoggedDataset(ds.t, ds.y, ds.u, ds.patient, ds.profile, "b",
                               :simulated; behavior_logprob = zeros(length(ds.t)))
        @test_throws ArgumentError evaluate_policy(withlp, ImportanceSampling())
        @test_throws DimensionMismatch evaluate_policy(withlp, ImportanceSampling(),
                                                        zeros(3))
        # Degenerate weights: a deterministic evaluation policy agreeing with
        # the log at ONE step and assigning -Inf elsewhere. ESS collapses.
        n = length(ds.t)
        lp = fill(-Inf, n); lp[1] = 0.0
        err = try
            evaluate_policy(withlp, ImportanceSampling(; min_ess = 10.0), lp)
            nothing
        catch e; e end
        @test err isa ArgumentError
        @test occursin("effective sample size", err.msg)
        @test occursin("ModelBasedCounterfactual", err.msg)
        # Non-degenerate weights DO flow through — the machinery is real,
        # the propensities are what deterministic control lacks.
        r = evaluate_policy(withlp, ImportanceSampling(; min_ess = 1.0), zeros(n))
        @test r.method === :importance_sampling
        @test r.ess ≈ Float64(n)
        @test evaluate_policy(withlp, ImportanceSampling(; weighted = true,
                                min_ess = 1.0), zeros(n)).method ===
              :weighted_importance_sampling
        # REGRESSION: it used to return the behavior metrics scaled by a mean
        # importance weight and call that an estimate — not an IS estimator of
        # anything, and identically 1x in the weighted case. IS needs per-step
        # rewards (MAGE/CONGA/sd do not decompose) AND multiple episodes (this
        # is one trajectory), so NO value estimate is produced.
        @test isempty(r.eval_metrics)
        @test isempty(r.delta)
        @test !isempty(r.behavior_metrics)       # reference only
        @test any(w -> occursin("NO VALUE ESTIMATE", w), r.warnings)
        # The report must render that without a metric table.
        io = IOBuffer(); ope_report(r; io = io)
        out = String(take!(io))
        @test occursin("ESS", out) && occursin("NO VALUE ESTIMATE", out)
    end

    @testset "doubly robust refuses rather than degrading to the direct method" begin
        err = try
            evaluate_policy(ds, DoublyRobust(OPE_M))
            nothing
        catch e; e end
        @test err isa ArgumentError
        @test occursin("stub", err.msg)
    end

    @testset "compare_policies scores candidates against one log" begin
        s = ope_sensor()
        # Heterogeneous candidates: NMPC and APID need DIFFERENT state types,
        # which is why the states are built per candidate rather than shared.
        cands = Dict{String,AbstractController}(
            "nmpc" => NMPCController(OPE_M, 4, 5.0, 6.0),
            "apid" => APIDController(OPE_M, 0.05, 1e-4, 0.5, 6.0, 5.0))
        res = compare_policies(ds, OPE_M, cands, s, ope_actuator();
                                build_estimator = () -> ope_estimator(s),
                                build_controller_state =
                                    c -> c isa NMPCController ? NMPCState(4) : APIDState(),
                                build_estimator_state = _ -> ope_ukf_state())
        @test Set(keys(res)) == Set(["nmpc", "apid"])
        @test all(v -> v isa OPEResult, values(res))
        @test all(v -> v.behavior_label == ds.behavior_label, values(res))
        @test all(v -> v.validity === :paired_exact, values(res))
        @test res["nmpc"].eval_label == "nmpc"
        # Every candidate is scored against the SAME behavior side.
        @test res["nmpc"].behavior_metrics == res["apid"].behavior_metrics
        # NMPC is the behavior policy, so it reproduces the log; APID does not.
        @test isapprox(res["nmpc"].delta[:iae], 0.0; atol = 1e-8)
        @test !isapprox(res["apid"].delta[:iae], 0.0; atol = 1e-8)
        # A candidate that cannot run is collected, not fatal to the rest.
        broken = Dict{String,AbstractController}(
            "ok" => NMPCController(OPE_M, 4, 5.0, 6.0),
            "bad" => APIDController(OPE_M, 0.05, 1e-4, 0.5, 6.0, 5.0))
        got = compare_policies(ds, OPE_M, broken, s, ope_actuator();
                                build_estimator = () -> ope_estimator(s),
                                build_controller_state = _ -> NMPCState(4),
                                build_estimator_state = _ -> ope_ukf_state())
        @test got["ok"] isa OPEResult
        @test got["bad"] isa Exception
        @test_throws ArgumentError compare_policies(ds, OPE_M,
            Dict("x" => NMPCController(OPE_M, 4, 5.0, 6.0)), s, ope_actuator();
            build_estimator = () -> ope_estimator(s), on_error = :nonsense)
    end

    @testset "coverage detects extrapolation beyond the log" begin
        cov_same = ope_coverage(ds, behavior_trace(ds))
        @test cov_same.glucose == 1.0
        @test cov_same.glucose_excursion == 0.0
        # A trace pushed outside the logged range must NOT read as covered.
        lo, hi = extrema(ds.y[:G_t])
        far = SimulationTrace(ds.t, Dict(:G_t => fill(hi + 5.0, length(ds.t))),
                               nothing, nothing, nothing, nothing, nothing,
                               "far", :simulated, OPE_M)
        cf = ope_coverage(ds, far)
        @test cf.glucose == 0.0
        @test cf.glucose_excursion ≈ 5.0
        # No insulin recorded => `nothing`, not 1.0. "Nothing to compare
        # against" is a different claim from "no excursion observed".
        noins = LoggedDataset(ds.t, ds.y, Dict{Symbol,Vector{Float64}}(),
                              OPE_PATIENT, OPE_PROFILE, "noins", :external;
                              glucose_units = :mmoll)
        @test ope_coverage(noins, far).insulin === nothing
        @test_throws ArgumentError ope_coverage(ds, far; observable = :nope)
    end
end

@testset "tabular and OhioT1DM ingestion into a counterfactual" begin

    @testset "column-access duck typing accepts a DataFrames-shaped source" begin
        # NamedTuple of columns is exactly what `Tables.columntable(df)`
        # yields, and `df.col` / `propertynames(df)` satisfy the same
        # protocol — so this path covers DataFrames without the dependency.
        tbl = (time = [0.0, 5.0, 10.0, 15.0],
               glucose = [110.0, 118.0, 130.0, 125.0],
               insulin = [0.5, 0.5, 1.2, 0.5])
        d = logged_dataset(tbl, OPE_PATIENT, OPE_PROFILE;
                            glucose_units = :mgdl, label = "tabular")
        @test d.provenance === :external
        @test d.plant === nothing
        @test d.glucose_units === :mgdl
        @test d.y[:G_t] == [110.0, 118.0, 130.0, 125.0]
        @test d.u[:U_i] == [0.5, 0.5, 1.2, 0.5]
        # External data is ALWAYS surrogate tier, whatever plant is supplied.
        @test ope_validity(d, OPE_M) === :surrogate
        # Unsorted input is sorted and re-based, not rejected.
        un = logged_dataset((time = [10.0, 0.0, 5.0], glucose = [3.0, 1.0, 2.0]),
                             OPE_PATIENT, OPE_PROFILE;
                             glucose_units = :mgdl, insulin = nothing)
        @test un.t == [0.0, 5.0, 10.0]
        @test un.y[:G_t] == [1.0, 2.0, 3.0]
        @test isempty(un.u)
        # A missing column names itself and lists what IS there.
        err = try
            logged_dataset(tbl, OPE_PATIENT, OPE_PROFILE;
                            glucose = :bg, glucose_units = :mgdl)
            nothing
        catch e; e end
        @test err isa ArgumentError && occursin("no column :bg", err.msg)
        # Units are required, never guessed.
        @test_throws UndefKeywordError logged_dataset(tbl, OPE_PATIENT, OPE_PROFILE)
    end

    @testset "REGRESSION: unit mismatch is refused, not subtracted" begin
        # A SimulationTrace derives units from its model and external data
        # has none, so the behavior side defaulted to :mmoll. An mg/dL log
        # was then graded against the 3.9-10 mmol band — a constant
        # 140 mg/dL, comfortably IN range, reported TIR = 0 — and `delta`
        # subtracted mg/dL from mmol/L and printed it.
        tbl = (time = collect(0.0:5.0:100.0), glucose = fill(140.0, 21),
               insulin = fill(15.0, 21))
        d = logged_dataset(tbl, OPE_PATIENT, OPE_PROFILE; glucose_units = :mgdl)
        @test glucose_units(OPE_M) === :mmoll
        err = try
            evaluate_policy(d, ModelBasedCounterfactual(OPE_M),
                             NMPCController(OPE_M, 4, 5.0, 6.0),
                             ope_sensor(), ope_actuator();
                             controller_state = NMPCState(4),
                             estimator = ope_estimator(ope_sensor()),
                             estimator_state = ope_ukf_state())
            nothing
        catch e; e end
        @test err isa ArgumentError
        @test occursin("unit mismatch", err.msg)
        @test occursin("convert_glucose_units", err.msg)

        # Converting makes it run, and 140 mg/dL becomes 7.77 mmol/L —
        # which IS in the mmol band, unlike the 0.0 TIR the bug produced.
        c = convert_glucose_units(d, :mmoll)
        @test c.glucose_units === :mmoll
        @test all(≈(140 / MGDL_PER_MMOL_GLUCOSE), c.y[:G_t])
        @test time_in_range(behavior_trace(c), 3.9, 10.0) == 1.0
        # Insulin is a rate in the model's input units — NOT converted.
        @test c.u[:U_i] == d.u[:U_i]
        # Idempotent, and round-trips.
        @test convert_glucose_units(c, :mmoll) === c
        @test all(≈(140.0), convert_glucose_units(c, :mgdl).y[:G_t])
        @test_throws ArgumentError convert_glucose_units(d, :percent)
        # Provenance and seed survive the conversion.
        @test c.provenance === :external && c.behavior_label == d.behavior_label
        r = evaluate_policy(c, ModelBasedCounterfactual(OPE_M),
                             NMPCController(OPE_M, 4, 5.0, 6.0),
                             ope_sensor(), ope_actuator();
                             controller_state = NMPCState(4),
                             estimator = ope_estimator(ope_sensor()),
                             estimator_state = ope_ukf_state())
        @test r.validity === :surrogate
        @test any(w -> occursin("SURROGATE", w), r.warnings)
    end

    @testset "OhioT1DM record becomes a surrogate-tier dataset" begin
        rec = parse_ohio_xml(OHIO_FIXTURE)
        d = logged_dataset(rec, OPE_X0)
        @test d.provenance === :external
        @test d.glucose_units === :mgdl
        @test ope_validity(d, OPE_M) === :surrogate
        # OhioT1DM is mg/dL and Hovorka is mmol/L, so a counterfactual on it
        # must be converted first rather than silently mis-scored.
        @test convert_glucose_units(d, :mmoll).glucose_units === :mmoll
        @test d.patient.model_params.BW == 93.0
        @test length(d.u[:U_i]) == length(d.t)
        # Basal 0.9 U/hr => 0.9 * 1000/60 = 15 mU/min, held forward.
        @test all(≈(15.0), d.u[:U_i])
    end

    @testset "insulin conversion is explicit and additive over basal" begin
        rec = parse_ohio_xml(OHIO_FIXTURE)
        # Grid spanning the 07:31 bolus (4.5 U): basal starts at 00:00, CGM
        # origin is 01:12, so the bolus lands at 379 min after origin.
        t = [0.0, 379.0, 381.0, 500.0]
        u = ohio_insulin_series(rec, t; bolus_duration = 5.0)
        @test u[1] ≈ 15.0                          # basal only
        @test u[2] ≈ 15.0 + 4.5 * 1000 / 5         # basal + bolus rate
        @test u[3] ≈ 15.0 + 4.5 * 1000 / 5         # still inside the window
        @test u[4] ≈ 15.0                          # window closed
        # A shorter window is a taller spike of the SAME total mass.
        u2 = ohio_insulin_series(rec, t; bolus_duration = 2.5)
        @test u2[2] ≈ 15.0 + 4.5 * 1000 / 2.5
        @test_throws ArgumentError ohio_insulin_series(rec, t; bolus_duration = 0.0)
        @test ohio_insulin_series(rec, Float64[]) == Float64[]
    end

    @testset "REGRESSION: meal timestamps survive into the profile" begin
        # The first version called MealSignal with mass, duration, whose two-arg
        # form is (carb_mass, start_time) — so every meal started at t = 15
        # and a day of meals collapsed onto one instant. Only carb_mass was
        # asserted, so it passed. OPE replays this profile as the exogenous
        # input, where timing is the whole point.
        rec = parse_ohio_xml(OHIO_FIXTURE)
        prof = ohio_meals(rec)
        @test length(prof.meals) == 1
        # CGM origin 01:12, meal at 07:30 => 378 minutes.
        @test prof.meals[1].start_time ≈ 378.0
        @test prof.meals[1].start_time != prof.meals[1].duration
        @test prof.meals[1].duration == 15.0
        @test isapprox(prof.meals[1].carb_mass, 45 * 1000 / 180.156; rtol = 1e-6)
        @test ohio_time_origin(rec) == parse_ohio_timestamp("07-12-2021 01:12:00")
    end
end

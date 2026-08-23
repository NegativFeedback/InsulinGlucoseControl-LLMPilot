# src/simulation/scenarios.jl
#
# Standardised test conditions: a named set of challenges, resolved per
# model.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THIS EXISTS — MEASURED 2026-08-07
#
# There were no standard conditions. Every test file built its own:
#
#   * 13 of 18 test files hand-write the `Dict(:Q1 => 100.0, ...)` initial
#     state literal;
#   * 14 construct `baked_hovorka(...)` independently;
#   * time spans in use were 1, 30, 60, 120, 240 and 300 minutes;
#   * 38 distinct `MersenneTwister` seeds;
#   * the only shared fixture in `test/` was `state_orderings.jl`, which is
#     about the ordering CONTRACT, not scenarios.
#
# The 277 mmol meal at t = 60 appears 14 times, so a convention did exist
# — by accident, unenforced, and undocumented. Three consequences:
#
#   1. RESULTS ARE NOT COMPARABLE across files. A metric computed in
#      test_uncertainty and one in test_composable_mpc are answers about
#      different experiments, and nothing says so.
#   2. EVERY REDEFINITION IS A CHANCE TO DIVERGE. The initial-state literal
#      appears 13 times; the storage order is chosen by
#      `structural_simplify`, and a hand-written positional vector against
#      the wrong order silently returns NaN. That mistake was made once
#      already, in this package's own introductory example.
#   3. THERE IS NO CANONICAL CHALLENGE to report a thesis result against.
#
# Derivation and the provenance argument: tex/main.tex [TEX:scenarios]
#
# ═════════════════════════════════════════════════════════════════════════
# THESE ARE NOT LITERATURE PROTOCOLS
#
# Every scenario below is `:invented` — built from physiological reasoning
# for this package, not transcribed from a published protocol. That was not
# a considered choice; it is what happened, and it was caught by the
# question being asked rather than by anyone checking first.
#
# An established protocol exists. `patekSilico2009` sets out guidelines for
# in-silico proof-of-concept testing of artificial pancreas control
# algorithms, explicitly designed to support an FDA Investigational Device
# Exemption; `kovatchevSilico2009` is the companion proof of concept;
# `wilinskaSimulation2010` describes an evaluation environment and
# `magniEvaluating2008` the performance indices that accompany it.
#
# `provenance` is carried on every scenario so this cannot be forgotten,
# and `scenario_provenance_warning` prints it. Do not describe a result
# from these as having been obtained on a standard protocol.
#
# ═════════════════════════════════════════════════════════════════════════
# MODEL-AGNOSTIC CHALLENGE, PER-MODEL RESOLUTION
#
# The question "per model or model-agnostic?" has a specific answer here:
# BOTH, split along a particular seam.
#
# What is model-AGNOSTIC is the CHALLENGE — "fast for six hours", "eat 50 g
# at one hour", "start hypoglycemic and recover". These are physiological
# statements and mean the same thing for Hovorka, Bergman or UVA/Padova.
#
# What is necessarily per-MODEL is the RESOLUTION:
#   * the initial state, because the models have different state vectors
#     (and different orderings, chosen by the simplifier);
#   * the glucose target and band, because Hovorka is mmol/L and Bergman
#     and UVA/Padova are mg/dL — 6.0 means euglycemia in one and severe
#     hypoglycemia in the other;
#   * the carbohydrate figure, which is mmol internally.
#
# So a scenario is stored as a challenge and RESOLVED against a model:
# `resolve(SCENARIOS[:single_meal], model)` returns the initial state built
# BY NAME, the target in that model's units, and the disturbance profile.
# A test then states which challenge it is running rather than rebuilding
# one, and cross-file comparisons become meaningful.

"""
    StandardScenario

A named, model-agnostic test condition.

    name        :: Symbol
    profile     :: DisturbanceProfile   — meals in mmol, times in minutes
    tspan       :: Tuple{Float64,Float64}
    dt          :: Float64              — control interval, minutes
    target_mmol :: Float64              — setpoint in mmol/L; converted per model
    seed        :: UInt32               — so a run is reproducible by name alone
    description :: String

`target_mmol` is stored in mmol/L and converted by `resolve`, rather than
stored per model. One number with one unit is checkable; a table of
per-model targets is a table that drifts.
"""
struct StandardScenario
    name::Symbol
    profile::DisturbanceProfile
    tspan::Tuple{Float64,Float64}
    dt::Float64
    target_mmol::Float64
    seed::UInt32
    provenance::Symbol
    description::String
end

# Backward-compatible form; anything constructed without a stated
# provenance is :invented, because that is the honest default.
StandardScenario(name, profile, tspan, dt, target, seed, description::AbstractString) =
    StandardScenario(name, profile, tspan, dt, target, seed, :invented, description)

"""
    SCENARIO_PROVENANCES

Where a scenario's protocol comes from. Mirrors `MODEL_FIDELITIES`, and
exists for the same reason: a result obtained on a published protocol and
one obtained on a protocol somebody made up are different claims, and they
look identical in a results table.

  * `:literature`  — transcribed from a published protocol, with the
                     citation on the scenario.
  * `:invented`    — constructed from physiological reasoning for this
                     package. Defensible as a stress test; NOT comparable
                     to published results, and must not be described as a
                     standard protocol.
  * `:derived`     — adapted from a published protocol with stated
                     changes.

## Every scenario here is currently `:invented`

Added 2026-08-08 after the question "do these come from the literature?"
was asked and the answer was no. They were built from physiological
reasoning without checking, and there IS an established protocol:
`patekSilico2009` sets out guidelines for in-silico proof-of-concept
testing of artificial pancreas algorithms explicitly designed to support
FDA Investigational Device Exemption applications, with
`kovatchevSilico2009` as the companion proof of concept.
`wilinskaSimulation2010` and `magniEvaluating2008` describe the
evaluation environment and the performance indices that go with them.

Transcribing those requires the full texts, which were not available here.
Until that is done, no result from this package should be presented as
having been obtained on a standard in-silico protocol.
"""
const SCENARIO_PROVENANCES = (:literature, :invented, :derived)

"""
    GLUCOSE_FASTING_MMOL

The baseline fasting glucose these initial states are derived at,
5.5 mmol/L (99.1 mg/dL). Conventional, not derived — the same status as
`GLUCOSE_TARGET_BAND_MMOL`. Millimolar is canonical and the mg/dL value is
converted, so there is one number rather than two that can drift apart.
"""
const GLUCOSE_FASTING_MMOL = 5.5

"""
    FASTING_STATE_MMOL

The canonical fasting initial condition, BY NAME: each model's own
equilibrium at `GLUCOSE_FASTING_MMOL` under the basal input that holds it
there.

BY NAME, NEVER BY POSITION. `structural_simplify` chooses the storage
order and it is not the order the equations are written in — for Hovorka
it is `[x3, x2, x1, s2, s1, Q2, Q1, I_t, G2, G1]`, so `Q1` is at index 7.
A positional literal against the published ordering puts glucose mass into
an insulin-action state and the first step divides by zero glucose. This
dictionary existed in 13 separate test files before being centralised
here; each copy was an independent chance to get that wrong.

States a model does not have are ignored, so the same dictionary resolves
against Hovorka, Bergman and the UVA/Padova reproduction.

# DERIVED FROM EACH MODEL'S OWN EQUILIBRIUM, NOT HAND-PICKED

Every value below is the solution of: find the basal input holding that
model at `GLUCOSE_FASTING_MMOL`, then solve every remaining state to
equilibrium under it. The residuals are recorded inline per model.

The previous values were written as though every glucose state were a
CONCENTRATION. Two of the three store glucose as a MASS, so setting
`Q1 = 100` and `Gp = 110` gave fasting observables of 8.93 mmol/L
(161 mg/dL, hyperglycaemic) on Hovorka and 58.5 mg/dL (hypoglycaemic) on
UVA/Padova. Every run on those models therefore opened with a transient
that was really the controller correcting an artificial initial condition
— easy to read as physiology, and it made the UVA/Padova comparison
figures look like a slow climb to target with no meal response.

The insulin states were also unphysiological: a T1D subject started with
`Isc1 = Isc2 = 0` and no insulin action at all.

Bergman's residual (2.5e-03) is larger than the others by construction:
the minimal model folds basal insulin into `Ib` and admits no exact
equilibrium at this glucose with zero exogenous input. That is a property
of the model, not a failure of the solve.

Regenerate with the derivation in `test_scenarios.jl`'s equilibrium check
if a model's parameters change.
"""
const FASTING_STATE_MMOL = Dict(
    # Hovorka (mmol/L) — equilibrium under basal 6.54953, residual 1.6e-09
    :x3 => 0.293802, :x2 => 0.00463303, :x1 => 0.0289282, :s2 => 360.224,
    :s1 => 360.224, :Q2 => 25.2287, :Q1 => 61.6, :I_t => 5.65004, :G2 => 0,
    :G1 => 0,
    # Bergman (mg/dL) — equilibrium under basal 0, residual 2.5e-03
    :X_r => 0, :I_p => 10, :G => 99.1001,
    # UVA/Padova S2008 (mg/dL) — equilibrium under basal 0.129591, residual 2.0e-10
    :X_u => 13.3599, :Qsto2 => 0, :Qsto1 => 0, :Qgut => 0,
    :Isc2 => 6.41618, :Isc1 => 7.1204, :Ip_u => 0.667996, :Il => 1.70163,
    :I_d => 13.3599, :I_1 => 13.3599, :Gt => 138.247, :Gp => 186.308,
)

# NOTE ON THE mg/dL ENTRIES. 110 mg/dL is 6.1 mmol/L, i.e. the same
# fasting glucose as the Hovorka entries express in their own units — NOT a
# different scenario. The dictionary is keyed by state NAME and each model's
# states carry that model's units, so one dictionary spans all three without
# a conversion step. The alternative, storing everything in mmol and
# converting on resolve, would need to know WHICH states are glucose, which
# is exactly the kind of per-state special-casing this package avoids.

"""Approximately 50 g of carbohydrate, in mmol (180.156 g/mol)."""
const MEAL_50G_MMOL = 277.0

"""
    STANDARD_SCENARIOS

The named challenges. Each is a physiological statement, resolved per
model by `resolve`.

Chosen so that the set spans the failure modes this suite exists to
detect: regulation with no disturbance, the postprandial excursion,
hypoglycemia avoidance, and a full day with the meal spacing that actually
exercises a controller's memory.
"""
const STANDARD_SCENARIOS = Dict{Symbol,StandardScenario}(
    :fasting => StandardScenario(:fasting,
        DisturbanceProfile(MealSignal[]), (0.0, 360.0), 5.0, 6.0, UInt32(20260807), :invented,
        "6 h, no meal. Tests basal regulation and drift; any excursion is " *
        "the controller's or the model's doing, not a disturbance."),

    :single_meal => StandardScenario(:single_meal,
        DisturbanceProfile([MealSignal(MEAL_50G_MMOL, 60.0)]), (0.0, 360.0), 5.0,
        6.0, UInt32(20260807), :invented,
        "6 h, one 50 g meal at t = 60 min. The de-facto convention across " *
        "this suite before it was written down (14 occurrences)."),

    # THE SMALL-MEAL TEST FIXTURE, centralised. Five test files each wrote
    # `DisturbanceProfile([MealSignal(60.0, 60.0)])` inline, which is the
    # duplication `STANDARD_SCENARIOS` exists to remove -- a meal size
    # changed in one file and not the others is a silent divergence between
    # tests that appear to run the same case. 60 mmol is roughly 11 g, well
    # below `:single_meal`, and is deliberately small: these tests exercise
    # dosing and identification mechanics, not post-prandial excursion.
    :small_meal => StandardScenario(:small_meal,
        DisturbanceProfile([MealSignal(60.0, 60.0)]), (0.0, 360.0), 5.0,
        6.0, UInt32(20260807), :invented,
        "6 h, one small (60 mmol ~ 11 g) meal at t = 60 min. The shared " *
        "fixture for tests about dosing and identification mechanics."),

    :three_meals => StandardScenario(:three_meals,
        DisturbanceProfile([MealSignal(MEAL_50G_MMOL, 60.0),
                            MealSignal(194.0, 420.0),
                            MealSignal(332.0, 1020.0)]),
        (0.0, 1440.0), 5.0, 6.0, UInt32(20260807), :invented,
        "24 h, breakfast/lunch/dinner at 1 h, 7 h and 17 h. Spacing " *
        "matters: an earlier version of this scenario put all three at " *
        "t = 60, making it one large bolus and 23 h of nothing."),

    :large_unannounced => StandardScenario(:large_unannounced,
        DisturbanceProfile([MealSignal(555.0, 120.0)]), (0.0, 600.0), 5.0,
        6.0, UInt32(20260807), :invented,
        "10 h, one 100 g meal at t = 2 h. Twice the standard challenge, " *
        "for postprandial excursion and recovery."),

    :hypo_recovery => StandardScenario(:hypo_recovery,
        DisturbanceProfile(MealSignal[]), (0.0, 360.0), 5.0, 6.0, UInt32(20260807), :invented,
        "6 h from a LOW initial glucose, no meal. Tests whether the " *
        "controller withholds insulin; see `resolve(...; hypo = true)`."),
)

"""
    resolve(s::StandardScenario, model; hypo = false)
        -> (; x0, patient, profile, tspan, dt, target, band)

Concrete run conditions for `model`.

  * `x0` is built from `FASTING_STATE_MMOL` **through `state_names(model)`**,
    so ordering is never assumed.
  * `target` and `band` are converted to the model's own glucose units.
  * `patient` carries the model's own parameters, so
    `check_patient_params` stays quiet — note that `Patient.model_params`
    does not currently reach the plant at all (see `check_patient_params`),
    which is why the model, not the patient, is the source of physiology.

`hypo = true` starts glucose low, for `:hypo_recovery`.
"""
function resolve(s::StandardScenario, model::AbstractModel; hypo::Bool = false)
    sn = state_names(model)
    mmoll = glucose_units(model) === :mmoll
    x0 = Float64[]
    for name in sn
        haskey(FASTING_STATE_MMOL, name) || throw(ArgumentError(
            "no standard fasting value for state :$name of " *
            "$(nameof(typeof(model))). Add it to FASTING_STATE_MMOL rather " *
            "than hand-writing an initial state at the call site."))
        v = FASTING_STATE_MMOL[name]
        # A hypo start scales the glucose compartments only; insulin and
        # absorption states are unaffected by where glucose happens to be.
        hypo && name in (:Q1, :Q2, :G, :Gt, :Gp) && (v *= 0.45)
        push!(x0, v)
    end
    target = mmoll ? s.target_mmol : to_mgdl(s.target_mmol, :mmoll)
    band   = mmoll ? (3.9, 10.0) : (to_mgdl(3.9, :mmoll), to_mgdl(10.0, :mmoll))
    return (x0 = x0,
            patient = Patient(s.name, effective_patient_params(model), x0, :synthetic),
            profile = _profile_for_model(s.profile, model),
            tspan = s.tspan, dt = s.dt,
            target = target, band = band, seed = s.seed)
end

"""
    scenario(name::Symbol) -> StandardScenario

Look up a named challenge. An unknown name lists the known ones.
"""
function scenario(name::Symbol)
    haskey(STANDARD_SCENARIOS, name) || throw(ArgumentError(
        "no standard scenario :$name; known: $(sort(collect(keys(STANDARD_SCENARIOS))))"))
    return STANDARD_SCENARIOS[name]
end

"""
    scenario_names() -> Vector{Symbol}

Every standard challenge, sorted. Use this to sweep the set rather than
listing names at a call site, so a scenario added here is picked up
everywhere without edits.
"""
scenario_names() = sort!(collect(keys(STANDARD_SCENARIOS)))

"""
    STRESS_MEAL_PROFILE

Constant disturbance profile for linearization stress tests — a large
bolus that exercises the nonlinear regime. Defined here (not in tests)
so `test_linearization`, `test_properties`, and `test_examples` share one
value rather than each hand-rolling a different meal size.
"""
const STRESS_MEAL_PROFILE = DisturbanceProfile([MealSignal(277.0, 60.0),
                                                MealSignal(277.0, 180.0)])

"""
    scenario_provenance_warning(s::StandardScenario) -> Union{String,Nothing}

The caveat that must travel with a result from this scenario, or `nothing`
for a literature-sourced one.

Returned as a string rather than emitted as a `@warn` so a report generator
can place it beside the number. A warning printed at run time is not
attached to the table that ends up in a paper.
"""
scenario_provenance_warning(s::StandardScenario) =
    s.provenance === :literature ? nothing :
    "Scenario :$(s.name) is $(s.provenance) — constructed for this package, " *
    "NOT a published protocol. Results are not comparable to published " *
    "in-silico trials. See patekSilico2009 / kovatchevSilico2009 for the " *
    "standard, which is not yet transcribed here."

"""
    _profile_for_model(profile, model) -> DisturbanceProfile

Convert a scenario's meals from the canonical millimolar amounts declared
in `STANDARD_SCENARIOS` into `model`'s own meal-channel units.

# WHY resolve() MUST DO THIS

`resolve` previously returned `s.profile` unchanged while the scenario
docstring declared its meals "in mmol". Hovorka's `D_g` IS mmol/min, so
that worked; Bergman's `D_g_b` and UVA/Padova's `D_g_u` are mg/min, and
every standard scenario therefore delivered a meal 180x too small on those
models — 277 mg instead of 50 000 mg, about 0.28 g of carbohydrate.

Silent, because the resulting excursion was small rather than absent. This
is the second layer of the same defect as the literal `:D_g` channel match
in `backbone.jl`: there, meals reached the wrong channel; here, they reach
the right channel carrying the wrong unit.
"""
function _profile_for_model(profile::DisturbanceProfile, model::AbstractModel)
    to = meal_unit(meal_units(model))
    to isa MmolGlucose && return profile      # already canonical
    meals = [MealSignal(convert_value(MmolGlucose(), to, m.carb_mass),
                        m.start_time, m.duration)
             for m in profile.meals]
    # Exercise signals are carried through unchanged: they are not glucose
    # quantities and this conversion does not apply to them.
    return DisturbanceProfile(meals, profile.exercise)
end

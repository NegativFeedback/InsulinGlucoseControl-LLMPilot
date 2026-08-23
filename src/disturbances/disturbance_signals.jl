# src/disturbances/disturbance_signals.jl
#
# Disturbance SIGNALS — general, model-agnostic specifications that turn
# an event description ("50g meal at t=60min", "30min moderate exercise
# starting at t=120min") into a time-domain forcing signal. This is the
# middle layer of a three-layer pipeline, each layer answering a
# different question:
#
#   patients/disturbance_profile.jl  — WHAT happened to THIS patient
#                                       (a timestamped event log — real,
#                                       from OhioT1DM, or synthetic)
#   disturbances/ (this file)         — WHAT SHAPE a given event takes as
#                                       a general signal, independent of
#                                       any specific patient or plant model
#   models/disturbance_models/        — HOW that signal actually perturbs
#                                       a SPECIFIC plant model's dynamics
#                                       (e.g. gut absorption kinetics,
#                                       exercise effects on insulin
#                                       sensitivity)
#
# A DisturbanceProfile event ("50g meal at t=60") gets instantiated into
# a MealSignal here, which then feeds a gut-compartment disturbance model
# to actually perturb Hovorka's (or another model's) glucose dynamics.

"""
    AbstractDisturbanceSignal

Supertype for disturbance signal specifications. Model-agnostic —
completely independent of which plant model or patient it will eventually
be applied to.
"""
abstract type AbstractDisturbanceSignal end

"""
    MealSignal <: AbstractDisturbanceSignal

    carb_mass  :: Float64 — mmol carbohydrate (RESOLVED: mmol, not grams)
    start_time :: Float64
    duration   :: Float64 — MVP ADDITION, not in the original placeholder:
                            needed once "how should meals enter Hovorka's
                            dynamics" was decided as a rate pulse through
                            `D_g` (mmol/min) rather than a discrete state
                            jump — a rate needs a duration to integrate
                            back to the right total mass. Defaults to
                            15.0 (minutes) below; not derived from any
                            particular clinical rationale, just a round
                            number — reconsider if a specific bolus/meal
                            duration convention matters to you.

RESOLVED (was an open question): this represents a raw forcing profile
(a rate pulse), not something re-expressed through a gut-compartment
disturbance model — meals enter through Hovorka's own built-in `D_g` for
the MVP, per your decision; `models/disturbance_models/gut_compartments.jl`
(the more sophisticated parallel-channel alternative) is deferred.
"""
struct MealSignal <: AbstractDisturbanceSignal
    carb_mass::Float64
    start_time::Float64
    duration::Float64
end

MealSignal(carb_mass::Real, start_time::Real; duration::Real = 15.0) =
    MealSignal(Float64(carb_mass), Float64(start_time), Float64(duration))

"""
    ExerciseSignal <: AbstractDisturbanceSignal

    intensity  :: Float64 — PLACEHOLDER units/scale, not yet decided
    start_time :: Float64
    duration   :: Float64
"""
struct ExerciseSignal <: AbstractDisturbanceSignal
    intensity::Float64
    start_time::Float64
    duration::Float64
end

"""
    disturbance_rate(signal::MealSignal, t) -> Float64

Rate (mmol/min, feeding Hovorka's `D_g` directly) at time `t`: a
rectangular pulse over `[start_time, start_time+duration]` whose height
is `carb_mass / duration`, i.e. its time-integral recovers the full
carb mass. Zero outside the pulse window.

UNITS RESOLVED: `carb_mass` is in **mmol**, matching Hovorka's `D_g`
(`mmol*minute^-1`) directly, so no conversion is applied or needed here.

If you'd rather enter meals in grams (the clinically natural unit), the
conversion is `mmol = grams * 1000 / 180.156` (glucose molar mass
≈180.156 g/mol), i.e. ≈5.551 mmol per gram — so a 50 g meal is ≈277 mmol.
That helper is deliberately NOT added yet: a grams-based constructor is
easy to add later, whereas silently accepting either unit is exactly how
an order-of-magnitude error hides. Note the earlier demo passed
`MealSignal(50.0, 60.0)` intending "50 g", which under this mmol
convention is ~10x too small; the demo has been corrected.
"""
function disturbance_rate(signal::MealSignal, t::Float64)
    (t >= signal.start_time && t < signal.start_time + signal.duration) || return 0.0
    return signal.carb_mass / signal.duration
end

"""
    disturbance_rate(::ExerciseSignal, t)

DECLARED STUB, and it REFUSES rather than returning zero.

No model in this package has a physical-activity term, so there is nothing
for an exercise signal to act on: Hovorka here is the base Cambridge model
without the PA extension. Returning `0.0` would let a caller build an
exercise scenario, run it, and report that exercise had no effect — a
result that is an artefact of the missing physics, not a finding.

Three published PA extensions exist and any would close this:
Cambridge-Jacobs (2015), which extends the Cambridge model already
implemented here and is therefore the natural choice; Deichmann et al.
(2021); and Roy-Parker (2007). Implementing one belongs under the
`:extended` fidelity label, NOT as a modification of the faithful Hovorka
— see the model-fidelity split.

PA is also where closed-loop control most often fails clinically, so this
is a substantive gap rather than a missing convenience. Recorded in
`docs/design/competitive_gap_analysis.md`.
"""
disturbance_rate(::ExerciseSignal, ::Real) = throw(ArgumentError(
    "ExerciseSignal is a declared stub: no model here has a physical-activity " *
    "term, so an exercise signal has nothing to act on. Returning zero would " *
    "let a scenario run and report that exercise did nothing, which would be " *
    "an artefact of the missing physics rather than a result. Implement a PA " *
    "model (Cambridge-Jacobs 2015 extends the Cambridge model already here) " *
    "as an :extended variant first."))

# Historical note on the above:
#
# NAMED `disturbance_rate`, not `evaluate`: `evaluate` is a generic enough
# name that another package in the dependency tree plausibly exports it,
# and in Julia that is a hard error at definition time ("function X.evaluate
# must be explicitly imported to be extended") rather than a silent
# shadow. Not worth the risk for a name that says less.

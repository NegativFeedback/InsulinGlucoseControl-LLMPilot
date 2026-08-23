# src/patients/disturbance_profile.jl
#
# Meal/exercise/bolus event history, kept as its OWN struct rather than a
# field on `Patient` (defined in InsulinGlucoseControl.jl) — per
# discussion, this keeps Patient's shape identical whether it's sourced
# from real OhioT1DM logs or a synthetic cohort, since synthetic patients
# need disturbance profiles too and shouldn't require a differently-shaped
# Patient to get them.
#
# This is the FIRST of three layers, each answering a different question
# (see src/disturbances/disturbance_signals.jl for the full pipeline
# description):
#   DisturbanceProfile (here)   — WHAT happened to THIS patient (an event log)
#   disturbances/                — WHAT SHAPE a given event takes as a
#                                  general, model-agnostic signal
#   models/disturbance_models/   — HOW that signal perturbs a SPECIFIC
#                                  plant model's dynamics
"""
    DisturbanceProfile

    meals    :: Vector{MealSignal}    — this patient's meal event log
    exercise :: Vector{ExerciseSignal} — this patient's exercise event log (unused for MVP)

`boluses` (from the original placeholder sketch) is dropped for now — the
MVP has no separate bolus-tracking concept distinct from the controller's
own `U_i` output; add back if/when that distinction matters.
"""
struct DisturbanceProfile
    meals::Vector{MealSignal}
    exercise::Vector{ExerciseSignal}
end

DisturbanceProfile(meals::Vector{MealSignal}) = DisturbanceProfile(meals, ExerciseSignal[])

"""
    meal_rate(profile::DisturbanceProfile, t::Float64) -> Float64

Sums `disturbance_rate(meal, t)` over every meal in the profile — i.e. the total
`D_g` rate at time `t`, feeding Hovorka's own built-in meal pathway. Meals
are assumed non-overlapping for the MVP (summing handles overlap
correctly regardless, but overlapping meal pulses haven't been tested
against anything).
"""
meal_rate(profile::DisturbanceProfile, t::Float64) = sum(disturbance_rate(m, t) for m in profile.meals; init = 0.0)

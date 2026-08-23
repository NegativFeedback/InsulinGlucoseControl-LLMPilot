# src/control/run_to_run.jl
#
# Day-to-day adjustment of therapy settings.
#
# The two timescales and why they are separate loops:
#   tex/main.tex [TEX:run-to-run]
#
# ═════════════════════════════════════════════════════════════════════════
# THE IDEA, AND WHY IT IS THE MOST DIABETES-SPECIFIC CONTROLLER HERE
#
# A person's day REPEATS. Breakfast happens every morning, so yesterday's
# post-breakfast excursion is information about today's basal rate and
# carbohydrate ratio. Run-to-run control exploits that repetition: it leaves
# the within-day loop alone and adjusts the THERAPY PARAMETERS between days
# \cite{khodaeiPhysiological2019}.
#
# That puts it on the slow timescale where insulin sensitivity actually
# drifts, which makes it a companion to this package's estimation work
# rather than a competitor to its controllers. It is the one architecture in
# the survey that is specific to diabetes rather than imported from general
# control.
#
# ═════════════════════════════════════════════════════════════════════════
# TWO NESTED LOOPS, AND THE OUTER ONE IS NOT A CONTROLLER IN THE USUAL SENSE
#
#   inner (per tick)  the wrapped controller decides insulin NOW
#   outer (per day)   this type decides what the wrapped controller's
#                     SETTINGS should be tomorrow
#
# The outer loop never touches insulin directly. Everything it does is
# expressed by rebuilding the inner controller with new settings, which is
# the same mechanism `OffsetFreeController` uses to shift a target — and it
# reuses `retarget_controller`'s design principle: rebuild explicitly rather
# than mutate, so a controller and its settings can never disagree.
#
# ═════════════════════════════════════════════════════════════════════════
# THE UPDATE LAW IS A DESIGN CHOICE, NOT A DERIVATION
#
# Stated plainly because the literature contains many run-to-run laws and
# this file implements one. The form below is integral action on a daily
# summary statistic:
#
#     basal      <- basal      * (1 + k_b * normalised daily error)
#     carb_ratio <- carb_ratio / (1 + k_r * normalised post-meal error)
#
# Multiplicative because therapy settings are positive quantities whose
# natural adjustments are proportional — a 10% basal increase means the same
# thing at any starting dose, whereas an additive step does not. The carb
# ratio is DIVIDED because it is an inverse quantity: grams per unit, so a
# larger ratio means less insulin.
#
# Nothing here is claimed to be optimal or to match any published law. It is
# a defensible integral update whose gains are reported experimental
# parameters. A specific published law should replace it before any claim is
# made about run-to-run control as such.

"""
    AbstractRunToRunLaw

How a day's outcome becomes tomorrow's therapy settings.

The contract is
`update_settings(law, basal, carb_ratio, summary) -> (basal', carb_ratio')`
where `summary` is a `DailySummary`. Swappable for the same reason the stage
costs and IOB curves are: the update law is a modelling choice with real
disagreement behind it, and a study should be able to report which one it
used.
"""
abstract type AbstractRunToRunLaw end

"""
    DailySummary(n, mean_glucose, mean_postmeal, target)

What one day is reduced to before the settings are adjusted.

`mean_postmeal` is `NaN` when no meal was announced that day, which is the
signal that the carbohydrate ratio has no evidence to move on. Encoding
"no evidence" as `NaN` rather than as zero is deliberate: zero would be
read as a perfect post-meal day and would freeze the ratio while looking
like a measurement.
"""
struct DailySummary
    n::Int
    mean_glucose::Float64
    mean_postmeal::Float64
    target::Float64
end

"""
    IntegralRunToRun(; basal_gain = 0.05, ratio_gain = 0.05,
                       max_relative_change = 0.2)

Multiplicative integral update on the daily summary. See the file header
for the form and for why it is multiplicative.

`max_relative_change` CLAMPS each day's adjustment. Therapy settings that
can move without bound between days are a patient-safety problem in a way a
within-day controller output is not: an unbounded basal update compounds
overnight with no one watching. The clamp is a hard limit per day, not a
soft penalty, and it is the reason this type is usable in a multi-day run
without supervision.

The gains have no defensible default. 0.05 is a slow, deliberately
under-confident starting point, and both gains are reported experimental
parameters rather than implementation details.
"""
struct IntegralRunToRun <: AbstractRunToRunLaw
    basal_gain::Float64
    ratio_gain::Float64
    max_relative_change::Float64
    function IntegralRunToRun(; basal_gain::Real = 0.05, ratio_gain::Real = 0.05,
                               max_relative_change::Real = 0.2)
        basal_gain >= 0 && ratio_gain >= 0 || throw(ArgumentError(
            "gains must be >= 0, got ($basal_gain, $ratio_gain)"))
        0 < max_relative_change <= 1 || throw(ArgumentError(
            "max_relative_change must be in (0, 1], got $max_relative_change; " *
            "a bound above 1 would permit a therapy setting to more than " *
            "double overnight"))
        new(Float64(basal_gain), Float64(ratio_gain), Float64(max_relative_change))
    end
end

"""
    update_settings(law, basal, carb_ratio, summary) -> (basal', carb_ratio')

Tomorrow's settings from today's summary. A day with no samples, or a
non-finite summary, returns the settings unchanged — an update computed
from nothing is worse than no update.
"""
function update_settings(law::IntegralRunToRun, basal::Float64,
                          carb_ratio::Float64, s::DailySummary)
    (s.n == 0 || !isfinite(s.mean_glucose) || s.target <= 0) &&
        return (basal, carb_ratio)
    clampf(x) = clamp(x, -law.max_relative_change, law.max_relative_change)

    # Normalised by the target so the gain is dimensionless and transfers
    # between mmol/L and mg/dL models unchanged. A gain expressed in raw
    # glucose units would silently mean something different per model.
    e_day = (s.mean_glucose - s.target) / s.target
    basal′ = basal * (1 + clampf(law.basal_gain * e_day))

    # NO MEAL, NO EVIDENCE. `mean_postmeal` is NaN on a day with nothing
    # announced, and the ratio holds rather than drifting on the basal
    # error, which would attribute a fasting problem to meal dosing.
    ratio′ = carb_ratio
    if isfinite(s.mean_postmeal)
        e_meal = (s.mean_postmeal - s.target) / s.target
        ratio′ = carb_ratio / (1 + clampf(law.ratio_gain * e_meal))
    end
    return (max(basal′, 0.0), max(ratio′, eps()))
end

"""
    RunToRunController(inner; law, period = 1440.0, postmeal_window = 240.0)

Wrap a `BasalBolusController` and adjust its therapy settings once per
`period` (default one day) from that period's outcome.

# WHY IT WRAPS `BasalBolusController` SPECIFICALLY

Run-to-run adjusts BASAL RATE and CARBOHYDRATE RATIO. Those are therapy
settings, and `BasalBolusController` is the only controller here that has
them — an MPC has a horizon and a stage cost instead. Wrapping something
without those fields would have nothing to adjust, so the constructor
requires the type rather than accepting `AbstractController` and failing
later.

# WHAT IT DOES NOT DO

It does not touch insulin within a day; the inner controller is untouched
between period boundaries. It also carries no memory beyond the current
period's running statistics and the current settings — this is integral
action on a daily summary, not a learner with a model of the patient.

`postmeal_window` is how long after an announced meal counts as post-meal
for the carbohydrate-ratio update. 240 minutes matches the default insulin
action time, which is a coincidence of defaults rather than a derivation.
"""
struct RunToRunController{C<:BasalBolusController, L<:AbstractRunToRunLaw} <: AbstractController
    inner::C
    law::L
    period::Float64
    postmeal_window::Float64
end

"""
    RunToRunState(inner_state, basal, carb_ratio, period_index, n, sum_g,
                  n_pm, sum_pm)

Inner controller state, the CURRENT therapy settings, and this period's
running statistics.

The settings live here rather than in the controller because they change
during a run: a controller is configuration, and configuration that mutates
is state. That is the same distinction `MPCState` draws for the warm start.
"""
struct RunToRunState{S}
    inner::S
    basal::Float64
    carb_ratio::Float64
    period_index::Int
    n::Int
    sum_g::Float64
    n_pm::Int
    sum_pm::Float64
end

function RunToRunController(inner::BasalBolusController;
                             law::AbstractRunToRunLaw = IntegralRunToRun(),
                             period::Real = 1440.0,
                             postmeal_window::Real = 240.0)
    # REFUSES FOR NOW, like a declared stub. The mechanism is implemented
    # and its unit behaviour is exercised below; what is missing is
    # evidence that it does anything useful, and a component that silently
    # contributes numbers to a benchmark on that basis is worse than one
    # that declines.
    #
    # Two scenario defects were found and corrected against it: it was
    # scored over 2880 min against a single-day meal profile, leaving the
    # patient unfed for the second day and saturating the hypoglycaemia
    # term; and its inner controller carried an empty `AnnouncementProfile`,
    # so no meal bolus ever fired and the carb-ratio half of
    # `IntegralRunToRun` could not act at all. After both fixes it is STILL
    # flat under tuning -- 0.0% on all three design models.
    #
    # Whether that is a third defect, an objective that cannot see
    # day-to-day improvement, or a component that does not belong in a
    # single-session benchmark is undecided, and deciding it is a control
    # question rather than a wiring one. Until then this refuses rather
    # than reporting a tuned gain nobody can interpret.
    throw(ArgumentError(
        "RunToRunController is IMPLEMENTED BUT WITHHELD, and constructing " *
        "one is refused for now.\n" *
        "  Mechanism: day-to-day update of basal rate and carb ratio " *
        "\\cite{jorgensenArtificial2019} (run-to-run basal adjustment as a component of a single-hormone AP; NO dedicated run-to-run reference is in refs.bib)\n" *
        "  Status:    flat under tuning (0.0% on hovorka, bergman and " *
        "uva_padova) after two scenario defects were corrected\n" *
        "  To lift:   establish what a run-to-run law should improve in a " *
        "single-session benchmark, and an objective that can see it — " *
        "the law updates BETWEEN days, and every score here is computed " *
        "WITHIN a run\n" *
        "  Rationale: a component that contributes uninterpretable numbers " *
        "to a benchmark is worse than one that declines. Same contract as " *
        "the declared stubs in control/missing_architectures.jl, reached " *
        "from the opposite direction."))
    period > 0 || throw(ArgumentError("period must be > 0, got $period"))
    0 < postmeal_window <= period || throw(ArgumentError(
        "postmeal_window must be in (0, period], got $postmeal_window; a " *
        "window longer than the period would count a meal into the next " *
        "period's summary as well as its own"))
    return RunToRunController(inner, law, Float64(period), Float64(postmeal_window))
end

controller_observable(c::RunToRunController) = controller_observable(c.inner)

initial_state(c::RunToRunController) =
    RunToRunState(initial_state(c.inner), c.inner.basal_rate, c.inner.carb_ratio,
                   0, 0, 0.0, 0, 0.0)

"""
    settings(state::RunToRunState) -> (basal, carb_ratio)

The therapy settings currently in force. Exposed because the whole point of
this controller is that they change: a run's settings trajectory is the
result, not an implementation detail.
"""
settings(s::RunToRunState) = (s.basal, s.carb_ratio)

"""
    rebuild_inner(c::RunToRunController, basal, carb_ratio) -> BasalBolusController

The inner controller with new therapy settings. Rebuilt rather than
mutated, for the reason `retarget_controller` gives: a controller whose
fields disagree with each other is the bug this avoids.
"""
rebuild_inner(c::RunToRunController, basal::Float64, carb_ratio::Float64) =
    BasalBolusController(c.inner.model;
        basal_rate = basal, carb_ratio = carb_ratio,
        correction_factor = c.inner.correction_factor,
        target_glucose = c.inner.target_glucose,
        iob_model = c.inner.iob_model, announcements = c.inner.announcements,
        units_per_U = c.inner.units_per_U, u_max = c.inner.u_max,
        observable = c.inner.observable)

function step_control(c::RunToRunController, state::RunToRunState,
                       est::AbstractEstimator, x, x̂::Vector{Float64},
                       y, ctx::TickContext)
    obs = controller_observable(c.inner)
    g = y isa SensorReading && haskey(y.values, obs) ?
        y.values[obs] : observable_value(c.inner.model, obs, x̂)

    basal, ratio = state.basal, state.carb_ratio
    idx = state.period_index
    n, sum_g, n_pm, sum_pm = state.n, state.sum_g, state.n_pm, state.sum_pm

    # ── period boundary: adjust, then start a fresh summary ──────────────
    #
    # Computed from the tick time rather than by counting ticks, so a run
    # that starts mid-day or uses a non-divisible dt still rolls over at
    # the right wall-clock boundary.
    current = floor(Int, ctx.t / c.period)
    if current > idx && n > 0
        summary = DailySummary(n, sum_g / n,
                                n_pm > 0 ? sum_pm / n_pm : NaN,
                                c.inner.target_glucose)
        basal, ratio = update_settings(c.law, basal, ratio, summary)
        n, sum_g, n_pm, sum_pm = 0, 0.0, 0, 0.0
    end
    idx = current

    n += 1; sum_g += g
    # POST-MEAL means within `postmeal_window` AFTER an announcement, which
    # is why the announcement channel had to exist before this controller
    # could: without it there is no way to know a meal happened.
    if any(a -> ctx.t >= a.time && ctx.t < a.time + c.postmeal_window,
           c.inner.announcements.announcements)
        n_pm += 1; sum_pm += g
    end

    inner = (basal == state.basal && ratio == state.carb_ratio) ? c.inner :
            rebuild_inner(c, basal, ratio)
    u, inner_state = step_control(inner, state.inner, est, x, x̂, y, ctx)
    return u, RunToRunState(inner_state, basal, ratio, idx, n, sum_g, n_pm, sum_pm)
end

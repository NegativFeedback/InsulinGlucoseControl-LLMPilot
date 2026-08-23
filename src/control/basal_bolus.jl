# src/control/basal_bolus.jl
#
# The clinical baseline: constant basal plus announced-meal boluses, with
# insulin-on-board accounting.
#
# Insulin on board, meal announcement, and why a baseline is required:
#   tex/main.tex [TEX:basal-bolus]
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THIS EXISTS, AND WHY IT COMES BEFORE MORE RESEARCH CONTROLLERS
#
# Every controller in this package before this one is a research
# controller: APID, NMPC, tube MPC, scenario MPC, linear MPC, the dual
# controller. Not one of them is a thing a patient actually uses. That
# makes every comparative claim self-referential — "the dual controller
# beats our own PID" is not a result, because nobody's therapy is our PID.
#
# The field's reference points are basal-bolus (what a pump does in open
# loop, which is standard care) and OpenAPS `oref0` (what the do-it-
# yourself community actually runs). A survey of three comparable open
# simulators — LoopInsighT1, the UVA APS testbed of Zhou et al. (2022), and
# Schmitzer et al. (2021) — found all three implement basal-bolus and two
# implement `oref0`. See docs/design/competitive_gap_analysis.md.
#
# This file implements basal-bolus. `oref0` is NOT implemented and is a
# scope decision, not an oversight: it is a large, evolving external
# codebase, and reproducing it credibly means adopting its own test vectors
# as the acceptance criterion (the method of Schmitzer et al.), not
# paraphrasing its behaviour.
#
# NOTHING HERE IS DERIVED FROM ANY OF THOSE PROJECTS. Basal-bolus dosing is
# standard clinical arithmetic, stated in every pump manual and in the
# textbook treatment; the forms below are written from that, and the
# quantities that have no defensible default refuse to be guessed.
#
# ═════════════════════════════════════════════════════════════════════════
# THE THREE PIECES, AND WHY THEY ARE SEPARATE TYPES
#
#   AbstractIOBModel      how a past bolus decays. Swappable, because the
#                         decay curve is a modelling choice with real
#                         disagreement behind it.
#   AnnouncementProfile   what the USER SAID about a meal, which is not
#                         what the plant received.
#   BasalBolusController  the dosing law, composed from the two.
#
# Keeping them apart is what lets a mis-announced meal be studied: the
# announcement and the disturbance are separate objects and are allowed to
# disagree.

# ─────────────────────────────────────────────────────────────────────────
# Insulin on board

"""
    AbstractIOBModel

How much of a past bolus is still acting.

The contract is `iob_fraction(model, elapsed) -> Float64` in `[0, 1]`: the
fraction of a bolus delivered `elapsed` minutes ago that has not yet acted.

# WHY THIS IS SWAPPABLE RATHER THAN A FIXED CURVE

There is no single agreed insulin-action curve. Pump manufacturers ship
different ones, the DIY community argues about them, and the choice
materially changes how aggressively a controller doses — an IOB model that
decays too fast permits stacking, one that decays too slowly starves the
patient after a correction. Making it a strategy means a study can report
which curve it used and vary it, rather than inheriting one silently.

INSULIN STACKING is the failure this whole concept exists to prevent:
dosing again before a previous bolus has finished acting. It is not
hypothetical — the FDA recall database contains device recalls for exactly
this, including an insulin-on-board calculation that failed to subtract
correctly before suggesting a further bolus (recall Z-2165-2020, tabulated
by Zhou et al. 2022).
"""
abstract type AbstractIOBModel end

"""
    LinearIOB(duration = 240.0)

Linear decay to zero over `duration` minutes: `1 - elapsed/duration`.

The simplest defensible curve and the one easiest to reason about, which is
why it is the default. It is also WRONG IN A KNOWN DIRECTION — real insulin
action is not linear, it peaks and then tails — so it over-estimates
remaining insulin early and under-estimates it late. Stated here rather
than discovered later; use `ExponentialIOB` or `BiexponentialIOB` when the
shape matters to the result being reported.

`duration` is the insulin action time (DIA). 240 min is a common pump
default, not a derived value.
"""
struct LinearIOB <: AbstractIOBModel
    duration::Float64
    function LinearIOB(duration::Real = 240.0)
        duration > 0 || throw(ArgumentError("duration must be > 0, got $duration"))
        new(Float64(duration))
    end
end

"""
    ExponentialIOB(tau = 55.0)

Single exponential decay `exp(-elapsed/tau)`.

Never reaches exactly zero, so a bolus contributes forever in principle;
`iob` truncates at `8*tau`, where the residual is below 4e-4 of the dose
and is numerically irrelevant. `tau` is a time constant in minutes and has
no default worth defending — 55 is a starting point.
"""
struct ExponentialIOB <: AbstractIOBModel
    tau::Float64
    function ExponentialIOB(tau::Real = 55.0)
        tau > 0 || throw(ArgumentError("tau must be > 0, got $tau"))
        new(Float64(tau))
    end
end

"""
    BiexponentialIOB(tau_rise = 20.0, tau_fall = 70.0)

Difference of two exponentials, normalised to peak at 1. Rises then falls,
which is the qualitative shape of measured insulin action and the reason
this is the physiologically honest option of the three.

Requires `tau_rise < tau_fall`; equal constants make the curve identically
zero, so that is refused rather than returning a silent no-op model.
"""
struct BiexponentialIOB <: AbstractIOBModel
    tau_rise::Float64
    tau_fall::Float64
    function BiexponentialIOB(tau_rise::Real = 20.0, tau_fall::Real = 70.0)
        tau_rise > 0 && tau_fall > 0 || throw(ArgumentError(
            "time constants must be > 0, got ($tau_rise, $tau_fall)"))
        tau_rise < tau_fall || throw(ArgumentError(
            "tau_rise ($tau_rise) must be < tau_fall ($tau_fall); equal " *
            "constants give an identically zero curve, which would silently " *
            "disable IOB accounting rather than model anything."))
        new(Float64(tau_rise), Float64(tau_fall))
    end
end

"""
    iob_fraction(model, elapsed) -> Float64

Fraction of a bolus delivered `elapsed` minutes ago that is still active.
Zero for negative `elapsed` — a bolus in the future is not on board.
"""
function iob_fraction(m::LinearIOB, elapsed::Real)
    elapsed < 0 && return 0.0
    return elapsed >= m.duration ? 0.0 : 1.0 - elapsed / m.duration
end

function iob_fraction(m::ExponentialIOB, elapsed::Real)
    elapsed < 0 && return 0.0
    return elapsed > 8 * m.tau ? 0.0 : exp(-elapsed / m.tau)
end

function iob_fraction(m::BiexponentialIOB, elapsed::Real)
    elapsed < 0 && return 0.0
    elapsed > 8 * m.tau_fall && return 0.0
    # Normalised so the peak is exactly 1: without this the "fraction"
    # would not be a fraction and IOB would be reported in units of nothing.
    tp = m.tau_rise * m.tau_fall / (m.tau_fall - m.tau_rise) *
         log(m.tau_fall / m.tau_rise)
    peak = exp(-tp / m.tau_fall) - exp(-tp / m.tau_rise)
    return (exp(-elapsed / m.tau_fall) - exp(-elapsed / m.tau_rise)) / peak
end

"""
    iob(model, history, t) -> Float64

Total insulin still acting at time `t`, given `history` as a vector of
`(time, units)` pairs.

Units are whatever the boluses were recorded in; this function does not
convert. `BasalBolusController` records its history in international units
and converts once, at the point of delivery, via `units_per_U` — see there
for why the conversion is an explicit argument.
"""
iob(m::AbstractIOBModel, history::AbstractVector{Tuple{Float64,Float64}}, t::Real) =
    isempty(history) ? 0.0 :
    sum(u * iob_fraction(m, t - t_b) for (t_b, u) in history)

# ─────────────────────────────────────────────────────────────────────────
# Meal announcement — what the user said, not what the patient ate

"""
    MealAnnouncement(time, carbs)

A meal the user TOLD the controller about: `carbs` grams announced at
`time` minutes.

# THIS IS DELIBERATELY NOT A `MealSignal`

A `MealSignal` is a disturbance: it is what the plant receives. A
`MealAnnouncement` is information: it is what the controller was told.
Real closed-loop insulin delivery is HYBRID — the user announces meals and
the controller boluses on the announcement — and the two numbers routinely
disagree, because carbohydrate counting is estimation by eye.

Keeping them as separate objects is the whole point. A mis-announced meal
is then expressible directly:

    DisturbanceProfile([MealSignal(60.0, 60.0)])       # ate 60 g
    AnnouncementProfile([MealAnnouncement(60.0, 40.0)]) # said 40 g

and an unannounced meal is an empty announcement profile against a
non-empty disturbance profile. Neither is representable if announcement and
disturbance are the same object, which is why this is a new type rather
than a flag on `MealSignal`.

Announcement error is also the most clinically legible source of the
uncertainty a probing controller could reduce — see the dual-control
discussion.
"""
struct MealAnnouncement
    time::Float64
    carbs::Float64
    function MealAnnouncement(time::Real, carbs::Real)
        carbs >= 0 || throw(ArgumentError(
            "announced carbs must be >= 0, got $carbs"))
        isfinite(time) || throw(ArgumentError("announcement time must be finite"))
        new(Float64(time), Float64(carbs))
    end
end

"""
    AnnouncementProfile(announcements = MealAnnouncement[])

The announcements a controller receives over a run. An empty profile is
the fully unannounced case, and is the default: a controller is told
nothing unless someone says so.
"""
struct AnnouncementProfile
    announcements::Vector{MealAnnouncement}
end
AnnouncementProfile() = AnnouncementProfile(MealAnnouncement[])

"""
    announced_carbs(profile, t, dt) -> Float64

Grams announced in the half-open tick `[t, t + dt)`.

HALF-OPEN ON PURPOSE. A closed interval would double-count an announcement
landing exactly on a tick boundary, dosing for the same meal twice — the
same off-by-one that makes insulin stacking a real failure mode rather than
an arithmetic curiosity.
"""
announced_carbs(p::AnnouncementProfile, t::Real, dt::Real) =
    isempty(p.announcements) ? 0.0 :
    sum((a.time >= t && a.time < t + dt) ? a.carbs : 0.0 for a in p.announcements)

# ─────────────────────────────────────────────────────────────────────────
# The controller

"""
    BasalBolusController(model; basal_rate, carb_ratio, correction_factor,
                         target_glucose, iob_model, announcements,
                         u_max, observable)

Standard-of-care open-loop therapy: a constant basal rate, plus a bolus
when a meal is announced.

The dose on an announced meal is the usual clinical arithmetic:

    bolus = carbs / carb_ratio                     (meal component)
          + max(0, g - target) / correction_factor (correction component)
          - iob                                    (what is already acting)

clamped below at zero — a negative bolus is not deliverable, and the basal
rate is the only way this law reduces insulin.

# DEFAULTS COME FROM PUBLISHED CLINICAL RULES, AND SAY SO

`basal_rate`, `carb_ratio` and `correction_factor` default via
`default_therapy(model)`: a tuned registry entry if one exists, otherwise
the weight-based starting rules (0.55 U/kg/day, half basal, the 500 and
1800 rules). `BasalBolusController(model)` is therefore a complete call.

An earlier version made all three REQUIRED, on the argument that a
plausible default would silently become the "standard care" arm of a
comparison. The concern is real but the remedy was wrong: the answer is
defaults whose PROVENANCE IS RECOVERABLE, not no defaults at all.
`default_therapy` returns a `provenance` field (`:tuned` or
`:weight_based_rule`) precisely so a run can report where its settings came
from. Refusing to start is not more honest than starting from a documented
heuristic and saying which one.

`carb_ratio` is grams of
carbohydrate covered by one INTERNATIONAL UNIT of insulin;
`correction_factor` is the glucose drop per international unit, in the
model's own glucose units.

`units_per_U` converts those clinical units into the ACTUATOR CHANNEL's
units and defaults to 1000.0, because Hovorka's `U_i` is mU/min while
therapy settings are written in U. It is a visible argument rather than a
buried constant precisely because a wrong value here is a silent
thousand-fold dosing error, and this package's units convention is that
units are carried, never assumed (`tex/main.tex [TEX:units]`). Set it to
1.0 for a model whose insulin channel is already in U/min.

# THE CORRECTION TERM ONLY ACTS UPWARD

`max(0, g - target)` means a correction is added when glucose is high and
nothing is subtracted when it is low. That asymmetry is deliberate and
matches how the arithmetic is taught, but it means this controller CANNOT
respond to hypoglycaemia except by the absence of a bolus. That is a real
property of standard care and is exactly the baseline a closed-loop
controller should be shown to beat — not a defect to be patched here.

# `u_max` MUST ACCOMMODATE THE BOLUS RATE

A bolus is delivered over ONE TICK, so it enters the channel as a rate: 4 U
across a 5-minute tick is 800 mU/min, eighty times a typical basal. The
default `u_max` of 100.0 therefore CLIPS almost any real bolus, silently,
and the run looks like an under-dosing controller rather than a saturated
one. Set `u_max` from the pump's actual maximum delivery rate, and treat
saturation as a modelled property of the pump rather than an accident of
the default. `test_basal_bolus.jl` asserts the clipping happens, so the
behaviour is recorded rather than surprising.

# WHAT THIS IS NOT

It is not `oref0` and not any automated insulin delivery algorithm. It does
no basal adjustment whatsoever: the basal rate is constant for the whole
run. It is standard care, which is the point.
"""
struct BasalBolusController{M<:AbstractModel, I<:AbstractIOBModel} <: AbstractController
    model::M
    basal_rate::Float64
    carb_ratio::Float64
    correction_factor::Float64
    target_glucose::Float64
    iob_model::I
    announcements::AnnouncementProfile
    units_per_U::Float64
    u_max::Float64
    observable::Symbol
end

"""
    BasalBolusState(bolus_history = Tuple{Float64,Float64}[])

Boluses delivered so far, as `(time, units)`. This is what IOB is computed
from, so it is controller state rather than a log: dropping it would make
every dose ignore what is already acting.
"""
struct BasalBolusState
    bolus_history::Vector{Tuple{Float64,Float64}}
end
BasalBolusState() = BasalBolusState(Tuple{Float64,Float64}[])

"""
    default_therapy(model; total_daily_dose = nothing) -> NamedTuple

Starting therapy settings from the standard weight-based clinical rules.

    TDD  = 0.55 U/kg/day                 (weight-based starting estimate)
    basal = 50% of TDD, spread over 24 h
    CR    = 500 / TDD                    ("500 rule", g per unit)
    CF    = 1800 / TDD  mg/dL per unit   ("1800 rule"), converted to the
                                          model's own glucose units

THESE ARE TEACHING HEURISTICS, NOT A PRESCRIPTION, and that is exactly why
they are usable as defaults: they are published, widely taught starting
points that any clinician would recognise, rather than numbers invented to
fill a keyword. A real patient's settings come from titration, and these
would be the first day of it.

`tuned_defaults(:basal_bolus, model)` is consulted first, so a tuned entry
wins over the rule of thumb. Body weight is read from the model's own
parameters; `total_daily_dose` overrides the weight-based estimate.

The returned NamedTuple carries `provenance`, so a run can report whether
its settings were tuned, rule-derived, or supplied.
"""
function default_therapy(model::AbstractModel; total_daily_dose = nothing,
                         apply_tuned::Bool = true)
    bw = get(effective_patient_params(model), :BW, 70.0)
    tdd = total_daily_dose === nothing ? 0.55 * bw : Float64(total_daily_dose)
    tdd > 0 || throw(ArgumentError("total daily dose must be > 0, got $tdd"))
    # Basal half of TDD, as a RATE in the model's insulin-channel units.
    basal_U_per_min = 0.5 * tdd / 1440.0
    cf_mgdl = 1800.0 / tdd
    cf = glucose_units(model) === :mmoll ? mgdl_to_mmol(cf_mgdl) : cf_mgdl
    # TUNED MULTIPLIERS, NOT TUNED ABSOLUTES.
    #
    # This previously read absolute values -- `tuned_or(..., :basal_rate,
    # ...)` -- and that was dormant for the whole project because no
    # `:basal_bolus` entry existed, so it always fell through to the rules
    # below. Adding the component to the tuning matrix activated it, and
    # the weight scaling immediately broke: `model_key` deliberately
    # excludes patient parameters, so a single tuned absolute basal rate was
    # returned for EVERY body weight. A 100 kg subject received a 70 kg
    # subject's basal rate, which is the precise failure the 0.55 U/kg/day,
    # 500 and 1800 rules exist to prevent.
    #
    # A DIMENSIONLESS MULTIPLIER COMPOSES CORRECTLY WITH ANY WEIGHT. The
    # rules keep supplying the patient-specific magnitude; tuning supplies
    # a correction to the rule itself, which is the only part that is
    # genuinely shared across subjects. It is also the more defensible
    # claim: the rules are population heuristics, and what a tuner can
    # legitimately learn from one simulated subject is how far off the
    # heuristic is, not what this individual's basal rate should be.
    # DELIVERED IN THE MODEL'S OWN INSULIN UNITS.
    #
    # The weight rules are clinical and produce mU/min. `unit_system` used
    # to ASSUME every model's channel was mU/min; UVA/Padova's `U_i_u` is
    # pmol/kg/min, so the rule's 13.368 went in unconverted and was ~57x
    # too much -- glucose to -14.6 mg/dL, 99% of samples below range, no
    # error. Converting here keeps the rules clinical and the delivered
    # quantity correct, which is the "convert at interfaces" discipline the
    # unit system exists to enforce.
    to_model(x) = convert_value(MilliUnitsPerMin(), unit_system(model).insulin, x;
                                 dt = 1.0, bw = bw)
    # `apply_tuned = false` RETURNS THE RULE ALONE, and the tuner needs it.
    #
    # THE BUG THIS FIXES WAS COMPOUNDING. The tuner built candidates as
    # `default_therapy(design).basal_rate * p[1]` while this function was
    # already multiplying by the stored `:basal_scale` -- so each pass
    # applied the multiplier a SECOND time, on top of the one the previous
    # pass had installed. Over successive passes UVA/Padova's basal
    # collapsed from the rule's 1.146 pmol/kg/min to 0.0202, roughly
    # twenty-two times BELOW the input that holds that model at steady
    # state, while every pass reported an improvement.
    #
    # The tuner searches multipliers on the RULE; the registry stores
    # multipliers on the RULE; those are now the same quantity.
    tuned(key) = apply_tuned ? tuned_or(:basal_bolus, model, key, 1.0) : 1.0
    return (basal_rate = to_model(basal_U_per_min * 1000.0) *
                         tuned(:basal_scale),
            carb_ratio = (500.0 / tdd) *
                         tuned(:carb_scale),
            correction_factor = cf *
                         tuned(:correction_scale),
            total_daily_dose = tdd,
            provenance = tuned_defaults(:basal_bolus, model) === nothing ?
                         :weight_based_rule : :tuned)
end

"""
    check_basal_scale(model, basal_rate; factor = 10.0) -> Float64

Ratio of `basal_rate` to the input that actually holds `model` steady,
warning when the two are grossly inconsistent.

# THE FAILURE THIS MAKES LOUD

`default_therapy` returns mU/min from a population weight rule, and
`unit_system` ASSUMES every model's insulin channel is mU/min. Nothing
enforces that assumption. On the UVA/Padova reproduction the rule gives
13.368 where the model's own equilibrium input is ~0.06 -- about 200x --
and delivering it open-loop drove glucose to -14.6 mg/dL with 99% of
samples below range WITHOUT ERRORING. Tuning could not rescue it either:
the multipliers are bounded to [0.3, 3.0], and the discrepancy is two
orders of magnitude outside that.

A warning rather than a throw. Being far from the equilibrium basal is
legitimate for a subject genuinely needing more or less insulin than the
heuristic predicts; being 200x from it is a unit mismatch. `factor`
separates the two, and 10x is well outside clinical variation and well
inside a units error.
"""
function check_basal_scale(model::AbstractModel, basal_rate::Real; factor::Real = 10.0)
    eq = try
        equilibrium_basal(model)
    catch
        return NaN      # a model that cannot be solved is not evidence of a bug
    end
    (eq <= 0 || !isfinite(eq)) && return NaN
    ratio = Float64(basal_rate) / eq
    (ratio > factor || ratio < inv(factor)) && @warn(
        """
        Basal rate is far from the input that holds this model steady, which
        usually means the model's insulin channel is not in mU/min -- the unit
        `unit_system` assumes for every model without enforcing it. Delivered
        open-loop, a mismatch this size is severe hypo- or hyperglycaemia that
        does not error.""",
        model = nameof(typeof(model)), basal_rate = Float64(basal_rate),
        equilibrium_basal = eq, ratio = ratio)
    return ratio
end

function BasalBolusController(model::AbstractModel;
                               basal_rate::Real = default_therapy(model).basal_rate,
                               carb_ratio::Real = default_therapy(model).carb_ratio,
                               correction_factor::Real = default_therapy(model).correction_factor,
                               # RESOLVED FROM THE MODEL. Was a bare
                               # `6.0`, i.e. 6 mg/dL on Bergman and
                               # UVA/Padova. See `glucose_target`.
                               target_glucose::Real = glucose_target(model),
                               iob_model::AbstractIOBModel = LinearIOB(),
                               announcements::AnnouncementProfile = AnnouncementProfile(),
                               # SAME CONVERSION AS THE BASAL RATE. A bolus is
                               # expressed in U and must land on the model's
                               # channel in the model's units; leaving this at
                               # 1000.0 mU/U would fix basal and leave every
                               # bolus wrong by the same ~57x.
                               units_per_U::Real =
                                   convert_value(MilliUnitsPerMin(),
                                                 unit_system(model).insulin, 1000.0;
                                                 dt = 1.0,
                                                 bw = get(effective_patient_params(model),
                                                          :BW, 70.0)),
                               u_max::Real = 100.0,
                               observable::Union{Symbol,Nothing} = nothing)
    basal_rate >= 0 || throw(ArgumentError(
        "basal_rate must be >= 0, got $basal_rate"))
    carb_ratio > 0 || throw(ArgumentError(
        "carb_ratio must be > 0 (grams of carbohydrate per unit of insulin), " *
        "got $carb_ratio"))
    correction_factor > 0 || throw(ArgumentError(
        "correction_factor must be > 0 (glucose drop per unit, in the " *
        "model's glucose units), got $correction_factor"))
    u_max > 0 || throw(ArgumentError("u_max must be > 0, got $u_max"))
    units_per_U > 0 || throw(ArgumentError(
        "units_per_U must be > 0, got $units_per_U"))
    # NOT design-capability: this controller never predicts. It reads the
    # current observable and doses from arithmetic, so it works against a
    # model that no predictive controller could use. Asserting
    # design-capability here would exclude models this law is fine on.
    obs = observable === nothing ? glucose_observable(model) : observable
    obs in observable_names(model) || throw(ArgumentError(
        "model $(nameof(typeof(model))) has no observable :$obs; it has " *
        "$(observable_names(model))"))
    return BasalBolusController(model, Float64(basal_rate), Float64(carb_ratio),
                                 Float64(correction_factor), Float64(target_glucose),
                                 iob_model, announcements, Float64(units_per_U),
                                 Float64(u_max), obs)
end

controller_observable(c::BasalBolusController) = c.observable
initial_state(::BasalBolusController) = BasalBolusState()

"""
    current_iob(c::BasalBolusController, state, t) -> Float64

Insulin still acting at `t`, from this controller's bolus history under its
own IOB model. Exposed because IOB is a reportable quantity in its own
right — a run's peak IOB is a safety observation, not an implementation
detail.
"""
current_iob(c::BasalBolusController, state::BasalBolusState, t::Real) =
    iob(c.iob_model, state.bolus_history, t)

function step_control(c::BasalBolusController, state::BasalBolusState,
                       ::AbstractEstimator, x, x̂::Vector{Float64},
                       y, ctx::TickContext)
    # MEASURED, NOT ESTIMATED. Standard care doses from the CGM reading in
    # front of the user, not from a state estimate — using x̂ here would
    # quietly give the baseline an estimator the therapy it represents does
    # not have, and flatter every comparison against it.
    g = y isa SensorReading && haskey(y.values, c.observable) ?
        y.values[c.observable] : observable_value(c.model, c.observable, x̂)

    carbs = announced_carbs(c.announcements, ctx.t, ctx.dt)
    u = c.basal_rate
    history = state.bolus_history

    if carbs > 0
        meal_units = carbs / c.carb_ratio
        correction = max(0.0, g - c.target_glucose) / c.correction_factor
        on_board = iob(c.iob_model, history, ctx.t)
        # IOB IS SUBTRACTED FROM THE WHOLE DOSE, not just the correction.
        # Subtracting it only from the correction term is the other
        # convention in circulation; this one is more conservative, and the
        # choice is recorded because it changes the dose.
        bolus = max(0.0, meal_units + correction - on_board)
        if bolus > 0
            history = vcat(history, [(Float64(ctx.t), bolus)])
            # A bolus is delivered over this tick, so it enters the rate as
            # units per minute — mixing a bolus QUANTITY into a rate is the
            # unit error this line exists to avoid.
            # UNIT CONVERSION, and it is not cosmetic. `carb_ratio` and
            # `correction_factor` are clinical settings expressed in
            # INTERNATIONAL UNITS of insulin, while the actuator channel
            # carries the model's own units — mU/min for Hovorka's `U_i`.
            # Writing `u += bolus / dt` without the factor made every bolus
            # 1000x too small and the controller looked like it was barely
            # dosing. Caught by the announced-vs-unannounced runs differing
            # by 0.04 mmol/L when they should differ visibly.
            u += bolus * c.units_per_U / ctx.dt
        end
    end

    return clamp(u, 0.0, c.u_max), BasalBolusState(history)
end

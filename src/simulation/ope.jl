# src/simulation/ope.jl
#
# Coverage and overlap diagnostics:  tex/main.tex [TEX:ope-coverage]
#
# Off-policy evaluation: score a controller/estimator/model combination
# against a dataset that a DIFFERENT combination (or a real patient's own
# therapy) produced, without running the new policy on the patient.
#
# ─────────────────────────────────────────────────────────────────────────
# WHAT MAKES THIS HARD, AND WHY THE TYPES LOOK LIKE THIS
#
# The textbook OPE estimators — importance sampling, weighted IS, doubly
# robust — all reweight logged actions by the ratio of the evaluation
# policy's action probability to the behavior policy's. EVERY CONTROLLER IN
# THIS PACKAGE IS DETERMINISTIC. NMPC, linear MPC, tube MPC, sMPC and APID
# all return an argmin; the dual controller's probe selection is an argmax
# over the waveform library. For a deterministic policy the action
# distribution is a point mass, so the importance weight is 0 wherever the
# two policies disagree and 1/0 wherever the behavior policy's own density
# is degenerate. The estimate is 0/0 almost everywhere.
#
# That is not a reason to omit the IS family — it is a reason to make the
# degeneracy a COMPUTED, REPORTED quantity rather than a silent one. See
# `ImportanceSampling`: it runs, computes effective sample size, and
# refuses with the ESS in the message. A returned number would look exactly
# like a real estimate.
#
# So the workhorse here is the DIRECT METHOD — re-simulate. Hold the
# exogenous inputs fixed (the meals and exercise that actually happened,
# the patient's parameters and initial state) and let the actions change.
# That is what "control counterfactual" means in this setting.
#
# THE THING THAT MUST NOT BE FUDGED: a direct-method estimate is only as
# good as the plant it re-simulates in. When the log came from our own
# simulator we KNOW the plant and the counterfactual is exact. When it came
# from a real patient we do NOT, and the result is a statement about the
# surrogate model, not about the patient. Those two cases produce the same
# shape of output and mean entirely different things, which is precisely
# how in-silico results get overclaimed. `ope_validity` classifies every
# result into one of three tiers and `OPEResult` carries the tier, so a
# reader cannot see the number without seeing what it rests on.
#
# ─────────────────────────────────────────────────────────────────────────
# TABULAR INGESTION WITHOUT A DataFrames DEPENDENCY
#
# `logged_dataset(table; ...)` duck-types the column-access protocol —
# `propertynames(tbl)` for the column names, `getproperty(tbl, name)` for
# each column. `DataFrame`, `NamedTuple` of vectors, and `CSV.File` all
# satisfy it, so a DataFrames pipeline works unchanged without this package
# depending on DataFrames (or Tables.jl). Adding Tables.jl is the
# principled upgrade if a source appears that this protocol does not cover;
# it buys nothing for the three that matter today.

# Tier semantics and the round-trip property: tex/main.tex [TEX:ope-tiers]
# Why importance sampling is degenerate here:  tex/main.tex [TEX:ope-is]
# ORDERED MOST- TO LEAST-TRUSTWORTHY, and code compares by POSITION, so the
# order is part of the contract. `:twinned` sits between `:model_transfer`
# and `:surrogate`: a model fitted to this subject supports more than one
# fitted to nobody, and less than knowing the generating process outright.
"""
    OPE_VALIDITY_TIERS

What an off-policy estimate is actually resting on. Ordered
most-to-least trustworthy.

  * `:paired_exact`   — the log came from this simulator, and the
                        counterfactual re-runs the SAME plant model with
                        the SAME patient parameters and the SAME seed.
                        This is not really an estimate: it is a paired A/B
                        under common random numbers, and the difference in
                        metrics is attributable to the policy alone.
  * `:model_transfer` — the log came from this simulator, but the
                        counterfactual runs a DIFFERENT plant (or
                        different parameters). Measures robustness to
                        model mismatch. The "truth" reported is the
                        evaluation plant's, not the log's.
  * `:twinned`        — the log came from outside, so the real plant is
                        UNKNOWN, but the evaluation model was IDENTIFIED
                        FROM THIS SUBJECT'S OWN RECORD and the
                        identification converged. Strictly stronger than
                        `:surrogate`, whose whole content is that no such
                        fitting happened. Strictly weaker than
                        `:model_transfer`: knowing the process that
                        generated the data beats having fitted a model to
                        observations of it. Produced only by
                        `twin_and_replay`, and only when the twinning
                        converged AND the parameters were judged
                        identifiable — an unconverged fit is a surrogate
                        with extra steps.
  * `:surrogate`      — the log came from outside (OhioT1DM, or any
                        ingested table). The real plant is UNKNOWN. A
                        surrogate model must be supplied and the result
                        describes the surrogate's response to the new
                        policy. It is evidence about the controller only
                        to the extent the surrogate is right about that
                        patient, which this package cannot verify.

The tier is not advisory decoration. `:surrogate` and `:twinned` results
should not be
reported as controller performance on a patient without saying which
model produced them and how it was fit.
"""
const OPE_VALIDITY_TIERS = (:paired_exact, :model_transfer, :twinned, :surrogate)

"""
    tier_rank(t::Symbol) -> Int

Position in `OPE_VALIDITY_TIERS`; lower is more trustworthy. Comparing
tiers by rank rather than by name means a new tier cannot be silently
mis-ordered by code that only knew the old ones.
"""
tier_rank(t::Symbol) = something(findfirst(==(t), OPE_VALIDITY_TIERS),
                                  length(OPE_VALIDITY_TIERS) + 1)

"""
    LoggedDataset

What a behavior policy left behind, in the form the counterfactual needs.

    t              :: Vector{Float64}                      — sample times (min)
    y              :: Dict{Symbol,Vector{Float64}}         — observed outputs (CGM)
    u              :: Dict{Symbol,Vector{Float64}}         — BEHAVIOR ACTIONS, in the
                                                             model's input units
    patient        :: Patient                              — params + initial state
    profile        :: DisturbanceProfile                   — the meals/exercise that
                                                             actually happened
    behavior_label :: String
    provenance     :: Symbol                               — :simulated | :external
    plant          :: Union{AbstractModel,Nothing}         — the TRUE plant, iff simulated
    x              :: Union{Matrix{Float64},Nothing}       — true states, iff simulated
    seed           :: Union{UInt32,Nothing}                — for common random numbers
    glucose_units  :: Symbol                               — :mmoll | :mgdl
    behavior_logprob :: Union{Vector{Float64},Nothing}     — log π_b(a_t | s_t), if the
                                                             behavior policy was stochastic
                                                             and recorded it

## Why the disturbance profile is a field and the actions are not replayed

The counterfactual holds EXOGENOUS inputs fixed and lets ENDOGENOUS ones
change. Meals and exercise happened to the patient regardless of which
controller was running, so they are replayed exactly. Insulin is what the
controller chose, so it is what the counterfactual is allowed to differ
on. Replaying `u` as well would just re-derive the log.

`u` is kept anyway because it is the behavior policy's action sequence:
`total_insulin` on the behavior side, the overlap diagnostics, and any
future IS estimator all need it.

## Why `provenance` and `plant` are separate fields

`plant === nothing` already implies the true dynamics are unknown, but
`provenance` records WHERE the data came from, which is what a reader
needs in order to judge it. A simulated log whose plant reference was
dropped is a different situation from a real patient record, and
collapsing them into one `nothing` would lose that.
"""
struct LoggedDataset
    t::Vector{Float64}
    y::Dict{Symbol,Vector{Float64}}
    u::Dict{Symbol,Vector{Float64}}
    patient::Patient
    profile::DisturbanceProfile
    behavior_label::String
    provenance::Symbol
    plant::Union{AbstractModel,Nothing}
    x::Union{Matrix{Float64},Nothing}
    seed::Union{UInt32,Nothing}
    glucose_units::Symbol
    behavior_logprob::Union{Vector{Float64},Nothing}
end

function LoggedDataset(t, y, u, patient, profile, behavior_label, provenance;
                        plant = nothing, x = nothing, seed = nothing,
                        glucose_units = :mmoll, behavior_logprob = nothing)
    provenance in (:simulated, :external) || throw(ArgumentError(
        "provenance must be :simulated or :external, got $provenance"))
    glucose_units in (:mmoll, :mgdl) || throw(ArgumentError(
        "glucose_units must be :mmoll or :mgdl, got $glucose_units"))
    n = length(t)
    for (k, v) in y
        length(v) == n || throw(DimensionMismatch(
            "observed series :$k has $(length(v)) samples, t has $n"))
    end
    for (k, v) in u
        length(v) == n || throw(DimensionMismatch(
            "action series :$k has $(length(v)) samples, t has $n"))
    end
    # A stochastic behavior policy must have recorded one log-probability
    # per action; a length mismatch means the log is misaligned, and an IS
    # estimate off a misaligned log is worse than no estimate.
    behavior_logprob === nothing || length(behavior_logprob) == n ||
        throw(DimensionMismatch(
            "behavior_logprob has $(length(behavior_logprob)) entries, t has $n"))
    isempty(t) && throw(ArgumentError("a logged dataset needs at least one sample"))
    issorted(t) || throw(ArgumentError(
        "logged times must be sorted; sort the record before constructing"))
    return LoggedDataset(collect(Float64, t), y, u, patient, profile,
                          String(behavior_label), provenance, plant, x,
                          seed, glucose_units, behavior_logprob)
end

"""
    logged_dataset(trace::SimulationTrace, patient, profile; seed, label) -> LoggedDataset

A dataset from one of our own runs — the "dataset generated by a full run
from the same or another controller/estimator/model combo" case.

PASS THE SEED. Without it the counterfactual cannot reuse the log's noise
realization, and the comparison drops from `:paired_exact` to
`:model_transfer`: the metric difference then mixes the policy change
with a different draw of sensor noise. `run_batch` already carries a seed
per `BatchRun`, so it is available at every call site that matters.

`u_actual` is preferred over `u_commanded` — what the actuator delivered
is what the patient received. `u_commanded` is what the controller asked
for, and the difference between them is saturation, which belongs to the
behavior policy's record but not to the patient's exposure.
"""
function logged_dataset(trace::SimulationTrace, patient::Patient,
                         profile::DisturbanceProfile;
                         seed::Union{Integer,Nothing} = nothing,
                         label::AbstractString = trace.label,
                         behavior_logprob = nothing)
    trace.model === nothing && throw(ArgumentError(
        "this trace carries no model reference, so the plant that produced it " *
        "is unknown and a counterfactual cannot be classified as simulated. " *
        "If this is real patient data, build the dataset with the OhioRecord " *
        "or table constructor, which records provenance = :external."))
    u = trace.u_actual === nothing ?
        Dict{Symbol,Vector{Float64}}() :
        Dict(k => copy(v) for (k, v) in trace.u_actual)
    return LoggedDataset(copy(trace.t),
                          Dict(k => copy(v) for (k, v) in trace.y),
                          u, patient, profile, label, :simulated;
                          plant = trace.model,
                          x = trace.x === nothing ? nothing : copy(trace.x),
                          seed = seed === nothing ? nothing : UInt32(seed),
                          glucose_units = trace_glucose_units(trace),
                          behavior_logprob = behavior_logprob)
end

"""
    logged_dataset(table, patient, profile; time, glucose, insulin, ...) -> LoggedDataset

A dataset from an external tabular source — the OhioT1DM-style
external-format → DataFrames → counterfactual pipeline.

`table` may be anything supporting column access by name: a
`DataFrame`, a `NamedTuple` of vectors, a `CSV.File`. This package does
not depend on DataFrames; see the header note on why duck-typing the
protocol is enough for the sources that exist.

    time     :: Symbol            — column of sample times, MINUTES
    glucose  :: Symbol            — column of observed glucose
    insulin  :: Union{Symbol,Nothing} — column of delivered insulin, already in
                                        the model's input units

`provenance` is `:external` and `plant` is `nothing`, so every result
derived from this dataset is `:surrogate` tier. That is not a limitation
to work around — it is the true epistemic status of a counterfactual run
against a patient whose dynamics were never observed.

UNITS ARE THE CALLER'S. This function cannot know whether a glucose
column is mg/dL or mmol/L, and guessing produces plausible numbers that
score against the wrong band — so `glucose_units` is required rather than
defaulted.
"""
function logged_dataset(table, patient::Patient, profile::DisturbanceProfile;
                         time::Symbol = :time,
                         glucose::Symbol = :glucose,
                         insulin::Union{Symbol,Nothing} = :insulin,
                         glucose_units::Symbol,
                         observable::Symbol = :G_t,
                         insulin_channel::Symbol = :U_i,
                         label::AbstractString = "logged",
                         rebase_time::Bool = true)
    cols = propertynames(table)
    _need(c) = c in cols || throw(ArgumentError(
        "table has no column :$c; available columns are $(collect(cols))"))
    _need(time); _need(glucose)
    t = collect(Float64, getproperty(table, time))
    g = collect(Float64, getproperty(table, glucose))
    ord = sortperm(t)
    t, g = t[ord], g[ord]
    rebase_time && !isempty(t) && (t = t .- t[1])
    u = Dict{Symbol,Vector{Float64}}()
    if insulin !== nothing
        _need(insulin)
        u[insulin_channel] = collect(Float64, getproperty(table, insulin))[ord]
    end
    return LoggedDataset(t, Dict(observable => g), u, patient, profile, label,
                          :external; glucose_units = glucose_units)
end

"""
    logged_dataset(rec::OhioRecord, initial_state; ...) -> LoggedDataset

An OhioT1DM record as a counterfactual dataset: CGM as the observed
output, basal+bolus as the behavior policy's actions, the meal log as the
replayed disturbance.

`initial_state` is required for the same reason `ohio_patient` requires
it — mapping a CGM record onto a full state vector is the per-patient
initial-condition problem, it needs a model, and Hovorka's insulin and gut
compartments are unobserved. Inventing one here would put a fabricated
number underneath every counterfactual built from real data.

Glucose is mg/dL. Insulin is converted to the model's rate units by
`ohio_insulin_series` — see its docstring for why the conversion is
explicit.
"""
function logged_dataset(rec::OhioRecord, initial_state::Vector{Float64};
                         label::AbstractString = "ohio-$(rec.id)",
                         observable::Symbol = :G_t,
                         insulin_channel::Symbol = :U_i,
                         model_params::NamedTuple = NamedTuple(),
                         carb_to_mmol::Real = 1000 / 180.156,
                         meal_duration::Real = 15.0,
                         bolus_duration::Real = 5.0)
    t, g = ohio_glucose_series(rec)
    ui = ohio_insulin_series(rec, t; bolus_duration = bolus_duration)
    return LoggedDataset(collect(t), Dict(observable => collect(g)),
                          Dict(insulin_channel => ui),
                          ohio_patient(rec, initial_state; model_params = model_params),
                          ohio_meals(rec; carb_to_mmol = carb_to_mmol,
                                     duration = meal_duration),
                          label, :external; glucose_units = :mgdl)
end

"""
    behavior_trace(ds::LoggedDataset) -> SimulationTrace

The logged data in the shape every metric already consumes, so the
behavior policy is scored by exactly the same code as the evaluation
policy. Scoring the two sides differently is the easiest way to
manufacture a difference that is not there.

Carries `ds.plant` as the model, so `metrics_report` resolves units and
the default band from it. For an external dataset that is `nothing`, and
metrics needing ground truth correctly refuse.
"""
behavior_trace(ds::LoggedDataset) =
    SimulationTrace(copy(ds.t), Dict(k => copy(v) for (k, v) in ds.y),
                     ds.x === nothing ? nothing : copy(ds.x), nothing,
                     nothing,
                     isempty(ds.u) ? nothing : Dict(k => copy(v) for (k, v) in ds.u),
                     isempty(ds.u) ? nothing : Dict(k => copy(v) for (k, v) in ds.u),
                     ds.behavior_label * " (behavior)",
                     ds.provenance === :simulated ? :simulated : :ohiot1dm,
                     ds.plant)

"""
    convert_glucose_units(ds::LoggedDataset, target::Symbol) -> LoggedDataset

The same dataset with its glucose series expressed in `target`
(`:mmoll` or `:mgdl`).

ONLY GLUCOSE IS CONVERTED. Insulin is a rate in the model's own input
units and has no mg/dL-vs-mmol/L sense, and the true-state matrix `x` is
in the logging model's state units — converting either would be a
category error. A converted dataset is therefore still tied to the model
family it came from; this makes the observed series comparable, not the
dataset model-agnostic.

Returns the dataset unchanged when it is already in `target`, so it is
safe to call unconditionally.
"""
function convert_glucose_units(ds::LoggedDataset, target::Symbol)
    target in (:mmoll, :mgdl) || throw(ArgumentError(
        "target must be :mmoll or :mgdl, got $target"))
    ds.glucose_units === target && return ds
    f = target === :mgdl ? to_mgdl : to_mmoll
    return LoggedDataset(copy(ds.t),
                          # `to_mgdl`/`to_mmoll` already broadcast internally
                          # (`g .* MGDL_PER_MMOL_GLUCOSE`), so call, don't dot.
                          Dict(k => collect(Float64, f(v, ds.glucose_units))
                               for (k, v) in ds.y),
                          Dict(k => copy(v) for (k, v) in ds.u),
                          ds.patient, ds.profile, ds.behavior_label, ds.provenance;
                          plant = ds.plant, x = ds.x, seed = ds.seed,
                          glucose_units = target,
                          behavior_logprob = ds.behavior_logprob)
end

"""
    ope_validity(ds::LoggedDataset, eval_plant; seed_reused) -> Symbol

Which of `OPE_VALIDITY_TIERS` a counterfactual on `ds` under `eval_plant`
falls into.

The `:paired_exact` test is deliberately strict — same model TYPE, same
patient parameters, and a seed actually available to reuse. Any of those
missing means the metric difference is contaminated by something other
than the policy change, and calling it exact would be a lie about what
was controlled for.
"""
function ope_validity(ds::LoggedDataset, eval_plant::Union{AbstractModel,Nothing};
                       seed_reused::Bool = true)
    ds.provenance === :external && return :surrogate
    (ds.plant === nothing || eval_plant === nothing) && return :surrogate
    same_model = typeof(ds.plant) === typeof(eval_plant) &&
                 state_names(ds.plant) == state_names(eval_plant)
    same_model || return :model_transfer
    # PARAMETERS, NOT JUST STRUCTURE. This docstring claimed "same patient
    # parameters" while the code compared only type and state names, so two
    # baked Hovorka plants at BW = 70 and BW = 100 both reported
    # :paired_exact — a false claim of exactness on the one axis a virtual
    # cohort varies. Physiology lives in the model object, not in
    # `ds.patient` (see `check_patient_params`), so the model's own
    # overrides are what must agree.
    effective_patient_params(ds.plant) == effective_patient_params(eval_plant) ||
        return :model_transfer
    (seed_reused && ds.seed !== nothing) || return :model_transfer
    return :paired_exact
end

"""
    ope_coverage(ds::LoggedDataset, eval_trace; observable) -> NamedTuple

How far the counterfactual wandered outside the region the log actually
covers.

## Why this exists

The IS family's overlap diagnostic is unavailable here (deterministic
policies — see the header), and a direct-method estimate has no built-in
warning when it extrapolates. But extrapolation is exactly the failure
mode: if the evaluation controller drives glucose into a range the logged
patient never visited, the surrogate model is being asked about dynamics
no data constrains, and it will answer confidently.

Returns the fraction of evaluation samples falling inside the logged
per-channel `[min, max]`, plus the excursion magnitude in the log's own
units. High coverage does not make a `:surrogate` result correct; LOW
coverage makes it untrustworthy regardless of tier, which is the
actionable direction.

A range check is a coarse support test. It is the honest one available
from a single logged trajectory — a density-ratio estimate needs many
logged episodes, which this package does not assume.
"""
function ope_coverage(ds::LoggedDataset, eval_trace::SimulationTrace;
                       observable::Union{Symbol,Nothing} = nothing)
    obs = observable === nothing ? first(keys(ds.y)) : observable
    haskey(ds.y, obs) || throw(ArgumentError(
        "logged dataset has no observable :$obs; it has $(collect(keys(ds.y)))"))
    haskey(eval_trace.y, obs) || throw(ArgumentError(
        "evaluation trace has no observable :$obs; it has $(collect(keys(eval_trace.y)))"))
    glo, ghi = extrema(ds.y[obs])
    ge = eval_trace.y[obs]
    ginside = count(v -> glo <= v <= ghi, ge) / length(ge)
    gexc = maximum(v -> max(glo - v, v - ghi, 0.0), ge)

    # Insulin coverage only where the log recorded actions at all. An
    # external record with no insulin column gets `nothing`, not 1.0 —
    # "no excursion observed" and "nothing to compare against" are
    # different claims.
    iin, iexc = nothing, nothing
    if !isempty(ds.u) && eval_trace.u_actual !== nothing
        chan = first(keys(ds.u))
        if haskey(eval_trace.u_actual, chan)
            ulo, uhi = extrema(ds.u[chan])
            ue = eval_trace.u_actual[chan]
            iin = count(v -> ulo <= v <= uhi, ue) / length(ue)
            iexc = maximum(v -> max(ulo - v, v - uhi, 0.0), ue)
        end
    end
    overall = iin === nothing ? ginside : min(ginside, iin)
    return (glucose = ginside, glucose_excursion = gexc,
            insulin = iin, insulin_excursion = iexc, overall = overall)
end

# ─────────────────────────────────────────────────────────────────────────
# Estimators

"""
    AbstractOPEEstimator

An off-policy estimator. `ModelBasedCounterfactual` is the one that works
for deterministic controllers; the IS family is present, runs, and refuses
with a computed diagnostic rather than being absent or returning a number
it cannot support.
"""
abstract type AbstractOPEEstimator end

"""
    ModelBasedCounterfactual(plant; domain_policy, model_consistency)

The direct method: re-simulate the evaluation policy on `plant`, holding
the logged patient, initial state and disturbance profile fixed.

`plant` is the model the counterfactual runs in. For a simulated log,
passing the log's own plant gives `:paired_exact`; passing a different one
deliberately measures model transfer. For an external log there is no
"own plant", so whatever is passed is a surrogate and is labelled as one.

Requiring the plant EXPLICITLY, rather than defaulting to `ds.plant`, is
the point: the surrogate choice is the single largest assumption in a
real-data counterfactual and should appear at the call site.
"""
struct ModelBasedCounterfactual{M<:AbstractModel} <: AbstractOPEEstimator
    plant::M
    domain_policy::Symbol
    model_consistency::Symbol
end
ModelBasedCounterfactual(plant::AbstractModel; domain_policy::Symbol = :warn,
                          model_consistency::Symbol = :off) =
    ModelBasedCounterfactual(plant, domain_policy, model_consistency)

"""
    ImportanceSampling(; weighted = false, min_ess = 10.0)

Ordinary (`weighted = false`) or weighted/self-normalized IS.

## This will refuse on every controller currently in the package

IS needs `log π_b(a|s)` from the behavior policy and `log π_e(a|s)` from
the evaluation policy. Every controller here is deterministic, so both are
point masses and the weights are degenerate. `evaluate_policy` computes
the effective sample size and throws when it falls below `min_ess`,
quoting the value.

It is implemented rather than stubbed because the refusal is then a
MEASUREMENT. A dataset from a genuinely stochastic behavior policy — an
exploration policy, a randomized-probe dual controller, or a fitted
propensity model for a real patient's therapy — flows through this
unchanged and produces a real estimate. The machinery is not the missing
part; the propensities are.
"""
struct ImportanceSampling <: AbstractOPEEstimator
    weighted::Bool
    min_ess::Float64
end
ImportanceSampling(; weighted::Bool = false, min_ess::Real = 10.0) =
    ImportanceSampling(weighted, Float64(min_ess))

"""
    DoublyRobust(plant; min_ess = 10.0)

DECLARED STUB. Doubly-robust OPE combines a direct-method model with IS
correction, so it inherits the IS family's propensity requirement AND the
direct method's plant requirement. It cannot be more available than IS is,
and IS refuses on every controller in this package.

Refuses rather than silently degrading to the direct method — a DR result
that is really a DM result is a DR result with none of DR's guarantees and
all of its credibility.
"""
struct DoublyRobust{M<:AbstractModel} <: AbstractOPEEstimator
    plant::M
    min_ess::Float64
end
DoublyRobust(plant::AbstractModel; min_ess::Real = 10.0) =
    DoublyRobust(plant, Float64(min_ess))

"""
    OPEResult

    method           :: Symbol
    validity         :: Symbol                      — one of OPE_VALIDITY_TIERS
    behavior_label   :: String
    eval_label       :: String
    behavior_metrics :: Dict{Symbol,Float64}
    eval_metrics     :: Dict{Symbol,Float64}
    delta            :: Dict{Symbol,Float64}        — eval - behavior, per metric
    coverage         :: NamedTuple
    eval_trace       :: Union{SimulationTrace,Nothing}
    ess              :: Union{Float64,Nothing}      — IS family only
    warnings         :: Vector{String}

`delta` is `eval - behavior`, so its sign convention matches the metrics'
own: for a badness metric (`out_of_range`, `IAE`) negative is an
improvement, and for `TIR` positive is. No sign is flipped for the reader,
because a flipped sign in one place and not another is how comparison
tables end up backwards.
"""
struct OPEResult
    method::Symbol
    validity::Symbol
    behavior_label::String
    eval_label::String
    behavior_metrics::Dict{Symbol,Float64}
    eval_metrics::Dict{Symbol,Float64}
    delta::Dict{Symbol,Float64}
    coverage::NamedTuple
    eval_trace::Union{SimulationTrace,Nothing}
    ess::Union{Float64,Nothing}
    warnings::Vector{String}
end

"""
    evaluate_policy(ds, est::ModelBasedCounterfactual, controller, sensor, actuator;
                    controller_state, estimator, estimator_state, dt, label, ...)
        -> OPEResult

Run the evaluation policy against the logged dataset's patient and
disturbances, and report both sides' metrics plus the difference.

## Common random numbers

The counterfactual reuses `ds.seed` when there is one. That is what makes
the comparison paired: the same sensor-noise and actuator-error draws hit
both policies, so the metric difference is the policy's doing rather than
a different roll. `reuse_seed = false` forces an independent draw and
drops the validity tier accordingly — available because a robustness
check sometimes wants exactly that.

## The horizon and step come from the log

`tspan` is the log's own span and `dt` defaults to its median sample
spacing. Evaluating over a different window than the log covers would
compare two different scenarios and attribute the difference to the
controller.
"""
function evaluate_policy(ds::LoggedDataset, est::ModelBasedCounterfactual,
                          controller::AbstractController,
                          sensor::SensorModel, actuator::ActuatorModel;
                          controller_state = nothing,
                          estimator::AbstractEstimator,
                          estimator_state = nothing,
                          dt::Union{Real,Nothing} = nothing,
                          tspan::Union{Tuple{<:Real,<:Real},Nothing} = nothing,
                          reuse_seed::Bool = true,
                          label::AbstractString = "evaluation",
                          observable::Union{Symbol,Nothing} = nothing,
                          policy::ParallelismPolicy = SerialExecution(),
                          metric_kwargs...)
    length(ds.t) >= 2 || throw(ArgumentError(
        "a counterfactual needs at least two logged samples to define a horizon"))
    # UNITS MUST MATCH BEFORE ANYTHING IS SUBTRACTED.
    #
    # `SimulationTrace` derives its units from its model, and an external
    # dataset has none, so `trace_glucose_units` falls back to :mmoll. An
    # mg/dL log scored that way is graded against the 3.9-10 mmol band —
    # a constant 140 mg/dL, comfortably in range, reports TIR = 0 — and
    # then `delta` subtracts an mg/dL behavior metric from an mmol/L
    # evaluation metric and prints the result as if it meant something.
    #
    # Refusing rather than converting: `to_mmoll`/`to_mgdl` convert
    # glucose, but the caller chose the log's units for a reason and the
    # band, target and any supplied metric kwargs are in ONE of the two
    # systems. Silently normalising would fix the arithmetic and leave the
    # thresholds wrong, which is the harder error to see.
    plant_units = glucose_units(est.plant)
    ds.glucose_units === plant_units || throw(ArgumentError(
        "unit mismatch: the log is $(ds.glucose_units) and the evaluation " *
        "plant $(nameof(typeof(est.plant))) is $(plant_units). Every metric " *
        "difference would subtract one unit system from the other, and the " *
        "logged side would be scored against the wrong band. Convert the " *
        "dataset first with `convert_glucose_units(ds, :$(plant_units))`, or " *
        "evaluate on a plant in $(ds.glucose_units)."))
    step = dt === nothing ? _median_step(ds.t) : Float64(dt)
    span = tspan === nothing ? (ds.t[1], ds.t[end]) :
           (Float64(tspan[1]), Float64(tspan[2]))
    rng = (reuse_seed && ds.seed !== nothing) ?
          MersenneTwister(ds.seed) : Random.default_rng()
    validity = ope_validity(ds, est.plant; seed_reused = reuse_seed)

    warnings = String[]
    validity === :surrogate && push!(warnings,
        "SURROGATE TIER: the logged plant is unknown, so this measures " *
        "$(nameof(typeof(est.plant)))'s response to the policy, not the patient's.")
    validity === :model_transfer && push!(warnings,
        "MODEL TRANSFER: counterfactual plant differs from the logging plant " *
        "or the seed was not reused; the difference mixes policy change with " *
        "plant/noise change.")
    if !reuse_seed
        push!(warnings, "Seed not reused: the comparison is unpaired.")
    elseif ds.seed === nothing && ds.provenance === :simulated
        push!(warnings, "Log carries no seed, so noise draws differ between " *
                        "behavior and counterfactual. Pass `seed` to `logged_dataset`.")
    end

    eval_trace = simulate(est.plant, controller, controller_state, sensor, actuator,
                          estimator, estimator_state, ds.patient, ds.profile,
                          span, step; rng = rng, policy = policy,
                          domain_policy = est.domain_policy,
                          model_consistency = est.model_consistency,
                          label = String(label))

    bm = trace_metrics(behavior_trace(ds); metric_kwargs...)
    em = trace_metrics(eval_trace; metric_kwargs...)
    cov = ope_coverage(ds, eval_trace; observable = observable)
    # COVERAGE MEANS DIFFERENT THINGS PER TIER, so it must not say the same
    # thing on all of them. Surfaced 2026-08-04 by running the capability
    # demo: a `:paired_exact` comparison of NMPC h=6 against h=12 reported
    # 39% coverage and warned that "the plant is extrapolating there" —
    # which is FALSE. At `:paired_exact` the plant is the same simulator
    # that produced the log, so there is no surrogate and nothing to
    # extrapolate; the counterfactual is exact wherever it goes. Low
    # coverage there means only that the two policies drive the patient to
    # very different places, which is information, not a caution.
    #
    # Extrapolation is a real risk exactly when the plant is NOT known to be
    # right — the surrogate and model-transfer tiers — so the warning is
    # scoped to those and the exact tier gets a neutral note.
    if cov.overall < 0.8
        push!(warnings, validity === :paired_exact ?
            "Policies diverge widely: only $(round(cov.overall * 100; digits = 1))% " *
            "of the counterfactual lies inside the logged range. The plant is " *
            "exact here, so this is a statement about the policies, not a " *
            "reason to distrust the numbers." :
            "LOW COVERAGE ($(round(cov.overall * 100; digits = 1))%): the " *
            "counterfactual spends time outside the range the log covers, so the " *
            "plant is extrapolating there — and on this tier the plant is not " *
            "known to be right about the patient.")
    end

    return OPEResult(:model_based_counterfactual, validity, ds.behavior_label,
                      String(label), bm, em, _metric_delta(bm, em), cov,
                      eval_trace, nothing, warnings)
end

"""
    evaluate_policy(ds, est::ImportanceSampling, ...) -> OPEResult

Importance-sampling OPE. Requires `ds.behavior_logprob` and an evaluation
policy able to report `log π_e(a|s)` for the LOGGED actions.

Throws when propensities are absent, and when effective sample size falls
below `est.min_ess` — the degeneracy every deterministic controller in
this package produces. The ESS appears in the message so the refusal is
readable as a measurement rather than a capability gap.
"""
function evaluate_policy(ds::LoggedDataset, est::ImportanceSampling,
                          eval_logprob::Union{AbstractVector{<:Real},Nothing} = nothing;
                          label::AbstractString = "evaluation",
                          metric_kwargs...)
    ds.behavior_logprob === nothing && throw(ArgumentError(
        "importance sampling needs the behavior policy's action log-probabilities, " *
        "and this dataset carries none. Every controller in this package is " *
        "deterministic, so there are none to record: NMPC/linear MPC/tube MPC/sMPC " *
        "return an argmin and the dual controller an argmax over its waveform " *
        "library. Use ModelBasedCounterfactual, or log a stochastic behavior " *
        "policy's propensities into `behavior_logprob`."))
    eval_logprob === nothing && throw(ArgumentError(
        "importance sampling needs log π_e(a|s) evaluated at the LOGGED actions. " *
        "A deterministic evaluation policy assigns them probability zero unless " *
        "it would have chosen exactly the same action."))
    length(eval_logprob) == length(ds.behavior_logprob) || throw(DimensionMismatch(
        "eval_logprob has $(length(eval_logprob)) entries, behavior_logprob has " *
        "$(length(ds.behavior_logprob))"))

    logw = collect(Float64, eval_logprob) .- ds.behavior_logprob
    w = exp.(logw .- maximum(logw))          # stabilized; scale cancels in ESS and WIS
    sw, sw2 = sum(w), sum(abs2, w)
    ess = sw2 > 0 ? sw^2 / sw2 : 0.0
    ess < est.min_ess && throw(ArgumentError(
        "importance weights are degenerate: effective sample size " *
        "$(round(ess; digits = 3)) " *
        "over $(length(w)) logged steps, below min_ess = $(est.min_ess). The " *
        "estimate would be dominated by a handful of steps. This is the expected " *
        "outcome for deterministic policies — use ModelBasedCounterfactual."))

    bm = trace_metrics(behavior_trace(ds); metric_kwargs...)
    # NO METRIC ESTIMATE IS PRODUCED, AND THAT IS THE CORRECT ANSWER.
    #
    # An earlier version returned `bm .* (mean importance weight)`. That is
    # not an importance-sampling estimator of anything; it is the behavior
    # metrics multiplied by a scalar, and for the weighted case the scalar
    # is identically 1. It would have printed a plausible number.
    #
    # Two independent reasons no estimate is available here:
    #
    #   1. IS estimates E[return] where the return DECOMPOSES INTO PER-STEP
    #      REWARDS. Most of this package's metric suite does not: MAGE,
    #      CONGA, sd, cv_percent and j_index are functionals of the whole
    #      trajectory, not sums over steps, so there is nothing to reweight
    #      step-by-step. (`iae`, `ise`, `itae`, `auc_*`, `total_insulin` and
    #      the time-in-band fractions ARE additive — reweighting those is
    #      implementable, and is the natural extension if a stochastic
    #      behavior policy ever exists here.)
    #
    #   2. A `LoggedDataset` IS ONE TRAJECTORY. An expectation cannot be
    #      estimated from a single episode; IS averages returns over many
    #      logged episodes. Even with per-step propensities, one episode
    #      gives one sample.
    #
    # So this path returns the WEIGHT DIAGNOSTIC it can actually compute —
    # ESS — and empty metric dicts. `ope_report` prints the ESS and the
    # warning and no metric table, which is an honest rendering of "the
    # overlap is measurable, the value is not".
    empty_m = Dict{Symbol,Float64}()
    return OPEResult(est.weighted ? :weighted_importance_sampling : :importance_sampling,
                      ope_validity(ds, nothing), ds.behavior_label, String(label),
                      bm, empty_m, empty_m,
                      (glucose = NaN, glucose_excursion = NaN, insulin = nothing,
                       insulin_excursion = nothing, overall = NaN),
                      nothing, ess,
                      ["ESS = $(round(ess; digits = 3)) over $(length(w)) steps.",
                       "NO VALUE ESTIMATE: importance sampling needs per-step " *
                       "rewards (MAGE/CONGA/sd/j_index do not decompose) AND " *
                       "multiple logged episodes (this dataset is one trajectory). " *
                       "Behavior-side metrics are reported for reference only; the " *
                       "evaluation column is deliberately empty."])
end

evaluate_policy(::LoggedDataset, ::DoublyRobust, args...; kwargs...) =
    throw(ArgumentError(
        "DoublyRobust is a declared stub. It needs BOTH a plant model and " *
        "behavior-policy propensities, so it cannot be more available than " *
        "ImportanceSampling, which refuses on every controller in this package. " *
        "It refuses rather than falling back to the direct method: a DR result " *
        "that is silently a DM result has none of DR's guarantees."))

"""
    compare_policies(ds, plant, candidates, sensor, actuator;
                     build_estimator, build_controller_state,
                     build_estimator_state, on_error = :collect, ...)
        -> Dict{String,Any}

Several evaluation policies against one logged dataset, each scored the
same way. The counterfactual analogue of `compare_controllers`.

Every candidate sees the SAME dataset, the same plant and the same seed,
so the results are mutually comparable as well as comparable to the
behavior policy.

## Why the states are BUILDERS and not values

Candidates are heterogeneous by design — comparing NMPC against APID is
the point — and their state types are not interchangeable: handing an
`NMPCState` to `APIDController` is a `MethodError`, not a degraded run.
A single `controller_state` value therefore cannot serve the set, so
`build_controller_state(controller)` is called per candidate and receives
the controller it must build for.

Fresh state per candidate is also required for correctness rather than
convenience: controller and estimator states are MUTATED during a run, so
reusing one value would let the first candidate's final state become the
second's initial condition, and the comparison would silently depend on
iteration order over the dict.

`on_error = :collect` (the default) stores the exception in place of a
result, matching `run_batch`, so one candidate that cannot run does not
discard the others' results.
"""
function compare_policies(ds::LoggedDataset, plant::AbstractModel,
                           candidates::Dict{String,<:AbstractController},
                           sensor::SensorModel, actuator::ActuatorModel;
                           build_estimator,
                           build_controller_state = _ -> nothing,
                           build_estimator_state = _ -> nothing,
                           on_error::Symbol = :collect,
                           kwargs...)
    on_error in (:collect, :throw) || throw(ArgumentError(
        "on_error must be :collect or :throw, got $on_error"))
    est = ModelBasedCounterfactual(plant)
    out = Dict{String,Any}()
    for (name, ctrl) in candidates
        try
            e = build_estimator()
            out[name] = evaluate_policy(ds, est, ctrl, sensor, actuator;
                                         controller_state = build_controller_state(ctrl),
                                         estimator = e,
                                         estimator_state = build_estimator_state(e),
                                         label = name, kwargs...)
        catch err
            on_error === :throw && rethrow()
            out[name] = err
        end
    end
    return out
end

"""
    ope_report(r::OPEResult; io = stdout, metrics = nothing, digits = 4)

Print an OPE result with its validity tier and warnings FIRST.

The ordering is deliberate. A `:surrogate` number and a `:paired_exact`
number look identical on the page and mean very different things; putting
the tier above the table makes it impossible to read the second without
the first.
"""
function ope_report(r::OPEResult; io::IO = stdout,
                     metrics::Union{Vector{Symbol},Nothing} = nothing,
                     digits::Int = 4)
    println(io, "Off-policy evaluation: ", r.eval_label, "  vs  ", r.behavior_label)
    println(io, "  method   : ", r.method)
    println(io, "  validity : ", r.validity, _tier_gloss(r.validity))
    r.ess === nothing || println(io, "  ESS      : ", round(r.ess; digits = 3))
    if !isnan(r.coverage.overall)
        println(io, "  coverage : ", round(r.coverage.overall * 100; digits = 1), "%",
                r.coverage.insulin === nothing ? " (glucose only)" : "")
    end
    for w in r.warnings
        println(io, "  ! ", w)
    end
    keys_ = metrics === nothing ?
            sort!(collect(intersect(keys(r.behavior_metrics), keys(r.eval_metrics)))) :
            metrics
    println(io, rpad("  metric", 24), lpad("behavior", 14), lpad("eval", 14),
            lpad("delta", 14))
    for k in keys_
        (haskey(r.behavior_metrics, k) && haskey(r.eval_metrics, k)) || continue
        println(io, rpad("  " * String(k), 24),
                lpad(round(r.behavior_metrics[k]; digits = digits), 14),
                lpad(round(r.eval_metrics[k]; digits = digits), 14),
                lpad(round(r.delta[k]; digits = digits), 14))
    end
    return nothing
end

_tier_gloss(v::Symbol) =
    v === :paired_exact  ? "  (paired A/B under common random numbers)" :
    v === :model_transfer ? "  (plant or noise differs; not attributable to policy alone)" :
                            "  (true plant unknown; describes the surrogate)"

_metric_delta(bm::Dict{Symbol,Float64}, em::Dict{Symbol,Float64}) =
    Dict(k => em[k] - bm[k] for k in intersect(keys(bm), keys(em)))

function _median_step(t::Vector{Float64})
    length(t) >= 2 || throw(ArgumentError("need at least two samples to infer dt"))
    d = sort!(diff(t))
    n = length(d)
    return isodd(n) ? d[(n + 1) ÷ 2] : (d[n ÷ 2] + d[n ÷ 2 + 1]) / 2
end

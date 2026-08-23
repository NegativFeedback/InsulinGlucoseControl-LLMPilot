# src/simulation/twin_replay.jl
#
# The digital-twin workflow end to end: identify a model from a subject's
# own record, then replay an alternative therapy on it.
#
# The pipeline, and why LoggedDataset is the single entry point:
#   tex/main.tex [TEX:twin-replay]
#
# ═════════════════════════════════════════════════════════════════════════
# ONE INPUT TYPE, THREE WAYS IN
#
# The obvious design question is whether this pipeline should take
# DataFrames only — with synthetic patients emitting DataFrames too — or
# accept DataFrames alongside whatever the synthetic route produces.
#
# NEITHER, because `LoggedDataset` already is the answer. Three converters
# exist and all produce one:
#
#     logged_dataset(table,  patient, profile)   # DataFrame, NamedTuple,
#                                                # CSV.File — anything with
#                                                # propertynames/getproperty
#     logged_dataset(trace,  patient, profile)   # a synthetic run
#     logged_dataset(record, initial_state)      # an OhioT1DM record
#
# So the pipeline takes a `LoggedDataset` and every route reaches it.
#
# WHY NOT ROUTE SYNTHETIC PATIENTS THROUGH A DATAFRAME. It would discard
# exactly what makes them useful. A synthetic run knows its TRUE STATES and
# TRUE PARAMETERS; a DataFrame of time/glucose/insulin does not. That
# information is what turns a synthetic case into a VALIDATION case — it is
# the only way to ask whether the twin recovered the truth, which is the
# only way to know the twinning works before pointing it at a patient.
# `LoggedDataset` carries `plant` and `x` for precisely this reason, and
# they are `nothing` for an external table.
#
# ═════════════════════════════════════════════════════════════════════════
# WHAT THE TWO HALVES ALREADY WERE
#
# `MCMCTwinning` identifies; `evaluate_policy` with a
# `ModelBasedCounterfactual` replays. Both existed. This file is the
# ORCHESTRATION — and orchestration is where the honesty lives, because the
# question a twin-backed counterfactual raises is not "what number" but
# "how much should this be believed", and that answer depends on whether
# the twinning converged at all.

"""
    TwinReplayResult

The outcome of a twin-then-replay run: the identification, the
counterfactual, and the model that connects them.

`validity` is the tier of the REPLAY, and it is not simply inherited from
`ope_validity`: a counterfactual on a model fitted to this subject rests on
more than one fitted to nobody. See `twin_and_replay` for how it is
decided and what is deliberately not claimed.
"""
struct TwinReplayResult
    twin::SysIDResult
    replay::OPEResult
    twin_model::AbstractModel
    validity::Symbol
    twin_converged::Bool
    warnings::Vector{String}
end

"""
    twin_and_replay(dataset, model, parameters, controller, sensor, actuator;
                    priors, u, x0, method, estimator, kwargs...)

Identify a personalised model from `dataset`, then evaluate `controller`
against it \\cite{capponReplayBG2023}.

`parameters` are the physiological quantities to identify and `priors` maps
each to a `ParameterSpec`. Everything else is passed through to
`evaluate_policy`.

# THE UNCONVERGED CASE IS THE ONE THAT MATTERS

An MCMC run that has not converged still returns numbers. Replaying on the
resulting model produces a counterfactual that looks exactly like a good
one — same type, same fields, same plots. So a failed twinning must not
silently become a confident answer:

  * the validity tier is NOT upgraded,
  * a warning naming the diagnostics is attached to the result,
  * `twin_converged` is carried separately from the numbers.

Nothing here refuses to run on an unconverged twin. Refusing would be the
wrong call — an unconverged fit is still evidence about how hard the
identification is, and discarding it would hide that. What must not happen
is its being reported as though it converged.

# WHAT IS NOT CLAIMED

A twin is not the patient. It is a model fitted to a finite, noisy record
of the patient, and a counterfactual on it inherits every limitation of
that fit. This function upgrades the validity tier only when the twinning
converged AND the identification was judged identifiable — and even then
the claim is about the twin's response, not the patient's.
"""
function twin_and_replay(dataset::LoggedDataset, model::AbstractModel,
                          parameters::Vector{Symbol},
                          controller::AbstractController,
                          sensor::SensorModel, actuator::ActuatorModel;
                          priors::Dict{Symbol,ParameterSpec},
                          u::Union{Nothing,AbstractVector{<:Real}} = nothing,
                          x0::Union{Nothing,Vector{Float64}} = nothing,
                          method::AbstractSysIDMethod = MCMCTwinning(),
                          estimator::AbstractEstimator,
                          controller_state = nothing,
                          estimator_state = nothing,
                          kwargs...)
    warnings = String[]

    # THE INSULIN SERIES DEFAULTS TO THE LOGGED ONE, not to zeros. Fitting
    # a no-insulin model to a controlled record makes the parameters absorb
    # the missing input — measured during development, where it moved a
    # body-weight estimate from 65 kg to 118 kg against a truth of 70.
    uin = if u !== nothing
        u
    else
        ch = first(control_input_names(model))
        haskey(dataset.u, ch) ? dataset.u[ch] :
            throw(ArgumentError(
                "dataset has no logged input on channel :$ch, so `u` must be " *
                "given. Passing zeros instead makes the identified " *
                "parameters absorb the missing insulin."))
    end

    problem = SysIDProblem(dataset, model, parameters; priors = priors,
                            initial = Dict(p => priors[p].median for p in parameters))
    twin = identify(problem, method; u = uin, x0 = x0)

    twin.converged || push!(warnings,
        "TWINNING DID NOT CONVERGE. The counterfactual below was computed " *
        "on the resulting model anyway, because an unconverged fit is still " *
        "evidence about how hard this identification is — but it must not " *
        "be read as a converged one. Diagnostics: " *
        "rhat=$(get(twin.diagnostics, :rhat, "?")), " *
        "ess=$(get(twin.diagnostics, :ess, "?")).")

    twin.identifiability.verdict === :identifiable || push!(warnings,
        "IDENTIFIABILITY VERDICT IS :$(twin.identifiability.verdict). " *
        "Parameters the data cannot determine will have posteriors that are " *
        "essentially the prior — which is not an error and looks exactly " *
        "like an estimate.")

    twin_model = _twin_model(model, twin.estimates)

    # THE ORCHESTRATOR SUPPLIES THE STATES. `evaluate_policy` defaults both
    # to `nothing`, which is correct for it — it cannot know a controller's
    # warm-start length or an estimator's covariance. This function can:
    # `initial_state` gives the first, and the twin model's own scaled
    # covariance the second. A pipeline that made the caller assemble those
    # would not be a pipeline.
    cstate = controller_state === nothing ? initial_state(controller) : controller_state
    estate = if estimator_state !== nothing
        estimator_state
    else
        # `scaled_covariance` and NOT an identity: the per-state scaling is
        # not optional on a model whose states span orders of magnitude.
        x_init = x0 === nothing ? nominal_state(twin_model) : x0
        initial_state(estimator, copy(x_init), scaled_covariance(twin_model, 0.1))
    end

    replay = evaluate_policy(dataset, ModelBasedCounterfactual(twin_model),
                              controller, sensor, actuator;
                              estimator = estimator,
                              controller_state = cstate,
                              estimator_state = estate, kwargs...)

    # THE TIER IS RAISED ONLY WHEN THE FIT EARNED IT. A model fitted to this
    # subject supports more than one fitted to nobody, but only if the
    # fitting worked; an unconverged twin is a surrogate with extra steps.
    validity = (twin.converged &&
                twin.identifiability.verdict === :identifiable) ?
               _twinned_tier(replay.validity) : replay.validity

    append!(warnings, replay.warnings)
    return TwinReplayResult(twin, replay, twin_model, validity,
                             twin.converged, warnings)
end

"""
    _twin_model(model, estimates) -> AbstractModel

Rebuild `model` with the identified parameter values.
"""
function _twin_model(model::AbstractModel, est::Dict{Symbol,Float64})
    merged = merge(NamedTuple(effective_patient_params(model)), NamedTuple(est))
    return _model_ctor(model)(merged)
end

"""
    _twinned_tier(base) -> Symbol

The validity tier for a CONVERGED twin-backed replay.

`:surrogate` is promoted to `:twinned`: the surrogate was identified from
this subject's own record, which is exactly the thing `:surrogate` exists
to say did not happen.

NOTHING ELSE IS PROMOTED, and that is the substantive part. If the base
tier is `:paired_exact` or `:model_transfer` then the log came from a
simulator we hold and the TRUE plant is available — twinning there is a
weaker claim, not a stronger one, because a model fitted to observations of
a process is less than the process itself. Promoting those would invert the
ordering while appearing to improve it.
"""
_twinned_tier(base::Symbol) = base === :surrogate ? :twinned : base

"""
    synthetic_datasets(generator, n, model_ctor, controller_fn;
                       sensor_fn, actuator_fn, x0, profile, tspan, dt, rng)
        -> Vector{LoggedDataset}

Generate `n` synthetic patients and return one logged record each, ready
for `twin_and_replay`.

# WHY THIS EXISTS SEPARATELY FROM `generate_cohort`

`generate_cohort` produces PATIENTS — parameter draws. A twin needs a
RECORD: what that patient's glucose did under some therapy. This runs each
patient to produce one.

# THE POINT IS VALIDATION, NOT VOLUME

Each dataset carries `plant` and `x` — the true model and the true states —
because they came from a simulation. That is what makes a synthetic cohort
the only way to ask whether twinning RECOVERS THE TRUTH, since for a real
patient the answer is unknowable by construction. Route these through a
DataFrame and that information is gone, along with the ability to validate
anything.
"""
function synthetic_datasets(generator, n::Int, model_ctor, controller_fn;
                             sensor_fn, actuator_fn,
                             x0::Vector{Float64},
                             profile::DisturbanceProfile,
                             estimator_fn,
                             tspan::Tuple{<:Real,<:Real} = (0.0, 720.0),
                             dt::Real = 5.0,
                             rng::AbstractRNG = MersenneTwister(0))
    n > 0 || throw(ArgumentError("n must be > 0, got $n"))
    out = LoggedDataset[]
    # `generate_cohort` returns (patients, summary). The SUMMARY IS NOT
    # DISCARDED: it records how many draws were rejected by screening and
    # why, and a cohort that needed 200 attempts to yield 20 patients is a
    # different object from one that needed 21 — the rejection rate is a
    # property of the generator that a study should report.
    patients, summary = generate_cohort(generator, n; model_ctor = model_ctor,
                                         initial_state = x0, rng = rng)
    summary.generated == n || @warn(
        "cohort generator produced fewer patients than requested; the " *
        "screening rejection rate is a property of the generator worth " *
        "reporting, not an incidental shortfall",
        requested = summary.requested, generated = summary.generated,
        attempts = summary.attempts, reasons = summary.rejection_reasons)
    for (i, pat) in pairs(patients)
        m = model_ctor(pat.model_params)
        s, a = sensor_fn(m), actuator_fn(m)
        c = controller_fn(m)
        e, es = estimator_fn(m, s)
        # A PER-PATIENT SEED, derived from the cohort rng rather than fixed:
        # identical seeds across patients would correlate their measurement
        # noise, and a twin fitted to correlated noise looks better than it
        # is.
        seed = rand(rng, UInt32)
        tr = simulate(m, c, initial_state(c), s, a, e, es, pat, profile,
                       (Float64(tspan[1]), Float64(tspan[2])), Float64(dt);
                       rng = MersenneTwister(seed), patient_params_policy = :off)
        push!(out, logged_dataset(tr, pat, profile; seed = seed,
                                   label = "synthetic-$i"))
    end
    return out
end

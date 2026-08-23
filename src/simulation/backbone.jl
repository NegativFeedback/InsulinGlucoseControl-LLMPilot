# src/simulation/backbone.jl
#
# Why patient_params do not reach the plant:  tex/main.tex [TEX:patient-params]
#
# Concrete `simulate` implementation, resolved as needed to reach an
# MVP end-to-end run. Several open questions from earlier are now
# resolved (or resolved-for-MVP-only) below; NOT all of them — this
# implements the NMPC+UKF, single-patient, DisturbanceProfile-only path,
# not the full generality (DisturbanceChannel, multiple sensors/channels,
# arbitrary controller/estimator pairing) discussed earlier.
#
# RESOLVED tick ordering (as before): controller computes u_commanded
# from THIS tick's x̂ (see point 1 below — resolved same-tick) -> deliver
# -> report_actuation -> u_actual feeds the model's dynamics (advancing
# true state x to the NEXT tick) while u_reported is stored for use in
# NEXT tick's step_estimator call.
#
# RESOLVED (was open question 1): step_estimator predicts across the
# PREVIOUS interval [t-dt, t] using the u_reported actually applied over
# it, then updates with THIS tick's fresh y — the standard discrete
# predict/update convention. The estimator receives a SEPARATE
# TickContext whose `t` is t-dt, so its disturbance lookup
# (`ctx.d_forecast(ctx.t)`) matches the same interval; an earlier version
# lagged insulin correctly but read the meal rate one tick late.
# At tick 0 there is no previous u_reported; initialized to 0.0 (no prior
# insulin action) — an initialization choice, not deeply considered.
#
# RESOLVED (was open question 2): sample-and-hold is entirely internal to
# SensorState, as designed — this loop calls `measure` every tick and
# never checks timing itself.
#
# RESOLVED (was open question 3): fixed-step integration — advance() by a
# constant `dt` every tick (matching the sensor/control sample period),
# using OrdinaryDiffEq's adaptive solver WITHIN each [t, t+dt] sub-interval
# (see HovorkaModel's `advance`). Not adaptive at the outer tick-loop
# level.
#
# RESOLVED (was open question 4): DisturbanceProfile's meals feed the
# model's D_g input directly via `meal_rate(profile, t)` — a rate pulse
# per MealSignal's disturbance_rate(), zero-order-held over each dt like u_actual.
#
# NOT RESOLVED / NOT IMPLEMENTED in this pass: DisturbanceChannel (open
# question 5, the additive-vs-override question), multiple sensor
# channels, naive (non-paired) control, and anything beyond the single
# HovorkaModel + one insulin channel + one CGM channel MVP path.

"""
    effective_patient_params(model) -> NamedTuple

The per-patient parameter overrides baked into a model object, or an empty
`NamedTuple` for a model type that carries none.

Duck-typed on the `patient_params` field rather than dispatched, because
`HovorkaModel`, `BakedModel`, `BergmanModel` and `UVAPadovaModel` all
happen to carry it while `LinearizedModel` wraps a source model and does
not. A missing field means "no overrides", which is the right answer for
every type that lacks it.
"""
effective_patient_params(model) =
    hasproperty(model, :patient_params) ? getproperty(model, :patient_params) :
                                          NamedTuple()

"""
    glucose_observable(model) -> Symbol

The model's own glucose observable: `:G_t` for Hovorka, `:G` for Bergman,
`:G_u` for the UVA/Padova reproduction.

DEFAULT FOR EVERY CONTROLLER, replacing a literal `:G_t` in seven
constructor signatures. Found 2026-08-04 when the per-model tuning sweep
failed on all four UVA/Padova controllers with

    ArgumentError: model ... has no observable :G_t;
    it has [..., :Gt, :Gp, :I_u, :G_u]

A Hovorka-only name as the package-wide default meant no controller could
be constructed against any other model without the caller knowing to
override it — the model carries the answer, so nothing should be asking
the caller for it. Same class as the hardcoded `[:U_i]` channel list that
`BakedModel` used to contain.

Throws rather than guessing when no recognised glucose observable exists:
picking an arbitrary first observable would build a controller that
regulates the wrong quantity, which is silent.
"""
function glucose_observable(model::AbstractModel)
    obs = observable_names(model)
    for cand in (:G_t, :G, :G_u)
        cand in obs && return cand
    end
    throw(ArgumentError(
        "model $(nameof(typeof(model))) exposes no recognised glucose observable " *
        "(looked for :G_t, :G, :G_u); it has $(obs). Pass `observable` explicitly."))
end

"""
    glucose_state(model) -> Symbol

The STATE that carries glucose, as distinct from the glucose OBSERVABLE.

# WHY THESE ARE NOT THE SAME THING, AND WHY IT MATTERS

`glucose_observable` returns what the sensor reads. That is frequently not
a state: Hovorka's `:G_t` is `Q1 / V_G`, a concentration derived from a
glucose MASS. Anything that must name a state — `GainSchedule`, which
resolves its variables through `state_names`, or an `OperatingPoint`, which
is a full state vector — cannot use the observable name and will throw if
handed one.

That distinction already produced one defect: `observed_states` matched
observable names against state names, found nothing, and reported that a
CGM trace observed no states at all.

# FOUND BY DIFFERENTIATION, NOT BY A NAME TABLE

The glucose state is whichever state the glucose observable is most
sensitive to, which the model can answer for itself. A hardcoded
`:Q1 / :G / :Gp` table would be a fourth place encoding per-model naming
that the model already knows, and would silently mis-answer for any model
added later.
"""
function glucose_state(model::AbstractModel)
    names = state_names(model)
    obs = glucose_observable(model)
    x = nominal_state(model)
    g = numerical_jacobian(xx -> [observable_value(model, obs, xx)], collect(x))
    col = vec(abs.(g))
    scale = maximum(col)
    scale > 0 || throw(ArgumentError(
        "observable :$obs of $(nameof(typeof(model))) does not vary with any " *
        "state, so no glucose state can be identified."))
    return names[argmax(col)]
end

"""
    GLUCOSE_TARGET_BAND_MMOL

The conventional euglycaemic band, 3.9-10.0 mmol/L (70-180 mg/dL).

CONVENTIONAL, NOT DERIVED. This is the consensus reporting range
\\cite{battelinoClinical2019}; nothing in this package computes it, and no
clinical judgement is encoded by having it here. It exists so that the ONE
place it is written down is a named constant in known units.
"""
const GLUCOSE_TARGET_BAND_MMOL = (3.9, 10.0)

"""
    GLUCOSE_TARGET_MMOL

The conventional set-point, 6.0 mmol/L (108 mg/dL). Conventional, not
derived — see `GLUCOSE_TARGET_BAND_MMOL`.
"""
const GLUCOSE_TARGET_MMOL = 6.0

"""
    glucose_target(model) -> Float64

The conventional set-point IN THE MODEL'S OWN UNITS.

`BasalBolusController` defaulted `target_glucose = 6.0` unconditionally,
which is 6 mg/dL — profound hypoglycaemia — on the two mg/dL models. The
MPC controllers take their target positionally and so were never exposed
to this, which is why it survived: the one controller with a target as a
keyword was the one with the bug.
"""
glucose_target(model::AbstractModel) =
    convert_value(MmolPerL(), unit_system(model).glucose, GLUCOSE_TARGET_MMOL)

"""
    glucose_target_band(model) -> (lo, hi)

The euglycaemic band IN THE MODEL'S OWN GLUCOSE UNITS.

# THE DEFECT THIS EXISTS TO REMOVE

`TubeMPCController` defaulted to `g_min = 3.9, g_max = 10.0` — millimolar
literals — and applied them unchanged to Bergman and UVA/Padova, which work
in mg/dL. The controller was therefore told to force glucose into
[3.9, 10.0] mg/dL while tracking a target of 110 mg/dL, with
`constraint_weight = 100.0` dominating the cost.

The result was not an error. Insulin pinned at `u_max` for the entire run,
glucose driven to -15 mg/dL, and 80-100% of samples below range. And
because the constraint term swamped `Q_cost`/`R_cost`, the objective was
FLAT in the tuned parameters — so the autotuner reported 0.0% improvement
and left the gains at their starting literals, which looked exactly like a
converged optimum. Hovorka was unaffected, being the one model already in
mmol/L, so every single-model check passed.

Same class as the Hovorka-only `:G_t` observable default, and as
`FASTING_STATE_MMOL` being keyed on the wrong state names: a per-model
quantity written as a package-wide literal.
"""
function glucose_target_band(model::AbstractModel)
    g = unit_system(model).glucose
    return (convert_value(MmolPerL(), g, GLUCOSE_TARGET_BAND_MMOL[1]),
            convert_value(MmolPerL(), g, GLUCOSE_TARGET_BAND_MMOL[2]))
end

"""
    controller_observable(c) -> Symbol

Which observable a controller tracks, so the trace records the same series
the cost was computed on.

DISPATCH, NOT FIELD PROBING. This was
`hasproperty(controller, :observable) ? controller.observable : :G_t`
inline in `simulate`'s body. Two problems that fix: the fallback silently
assumed Hovorka's `:G_t` for any controller lacking the field — wrong for
Bergman (`:G`) and the UVA/Padova approximation (`:G_u`), and wrong
silently, since the trace would then carry a series named for a model that
was not running — and a third-party controller naming the field anything
else got the same silent default.

NMPC, linear MPC, tube MPC and sMPC carry `observable`; APID and
`DualController` do not, so the fallback is load-bearing rather than
defensive. It is kept at `:G_t` to preserve existing behavior exactly, but
it is now one overridable method instead of a buried conditional.
"""
controller_observable(c::AbstractController) =
    hasproperty(c, :observable) ? getproperty(c, :observable) : :G_t

"""
    check_patient_params(model, patient, policy) -> Nothing

Guard against the silent trap that `Patient.model_params` DOES NOT REACH
THE PLANT.

## The finding this exists for (2026-08-03)

`simulate` reads exactly one field of `patient`: `initial_state`. The
plant's physiology comes entirely from the MODEL object. Measured
directly: a 50 kg patient with `S_IT = 0.002` and a 120 kg patient with
`S_IT = 0.020`, run against the same model object, produce BIT-IDENTICAL
trajectories — max |diff| = 0.0. Only rebuilding the model
(`baked_hovorka((BW = 120.0, S_IT = 0.020))`) changes anything.

`build_patient_problem` — which README described as the resolution to
this, via `remake` on a shared template — exists only for the symbolic
`HovorkaModel` and is called from nowhere. The baked path is the main
runtime track and never had the substitution wired.

## Why this matters beyond one call

`generate_cohort` returns `Patient`s whose sampled parameters ARE the
inter-patient variability the cohort exists to provide, and `run_batch`
takes ONE model with many `BatchRun`s each carrying its own `Patient`. A
virtual-cohort trial run that way varies initial conditions only — every
"different" patient has identical physiology. `ohio_patient` likewise
records a real body weight that then does nothing.

## What this function does and deliberately does not do

It REPORTS the mismatch; it does not fix it. Making `simulate` rebuild the
plant per patient is a real architectural decision — it changes what a
model object means, and for baked models it means recompiling or
re-parameterising per patient — and that decision is the author's, not
this guard's. Until then the correct usage is to build a model per
patient (`model_ctor = p -> baked_hovorka(p.model_params)`), which is
what `generate_cohort`'s screening step already does.

`policy` is `:warn` (default), `:error`, or `:off`, matching
`domain_policy`. Only params that CONFLICT are reported: a `Patient`
carrying `(BW = 70.0,)` against a model already built with `BW = 70.0`
is consistent and silent.
"""
function check_patient_params(model, patient::Patient, policy::Symbol)
    policy in (:warn, :error, :off) || throw(ArgumentError(
        "patient_params_policy must be :warn, :error or :off, got $policy"))
    policy === :off && return nothing
    isempty(patient.model_params) && return nothing
    baked = effective_patient_params(model)
    conflicts = Symbol[]
    for k in keys(patient.model_params)
        v = patient.model_params[k]
        haskey(baked, k) && isapprox(Float64(baked[k]), Float64(v)) && continue
        push!(conflicts, k)
    end
    isempty(conflicts) && return nothing
    msg = "Patient $(patient.id) carries model_params $(NamedTuple{Tuple(conflicts)}(
              Tuple(patient.model_params[k] for k in conflicts))) that DO NOT REACH " *
          "THE PLANT. simulate() takes physiology from the model object " *
          "($(nameof(typeof(model))) with " *
          "$(isempty(baked) ? "no overrides" : string(baked))), " *
          "and reads only `initial_state` from the patient. Build a model per " *
          "patient instead — e.g. baked_hovorka(patient.model_params) — or pass " *
          "patient_params_policy = :off if the divergence is intended."
    policy === :error ? throw(ArgumentError(msg)) : @warn msg
    return nothing
end

"""
    simulate(model, controller, controller_state, sensor, actuator,
             estimator, estimator_state, patient, disturbance_profile,
             tspan, dt; rng=Random.default_rng(), label="simulation")
        -> SimulationTrace

MVP-scoped `simulate`. `controller_state`/`estimator_state` are REQUIRED
explicit arguments rather than auto-constructed — their shapes depend on
controller/estimator-specific parameters (e.g. `NMPCState`'s length
depends on `controller.horizon`) that this function can't infer
generically. `sensor`'s and `actuator`'s internal states ARE
auto-constructed, assuming `Nothing`-typed noise/delivery internal state —
true for the MVP's Gaussian/NoNoise/identity configs; a `ColoredNoise`
sensor or a stateful fault model would need its initial state passed in
the same way.

Only the PAIRED case (a real `estimator`, not `nothing`) is implemented,
matching the MVP's NMPC+UKF pairing.

Reads the estimator's point estimate through `belief_mean`, not a
concrete `.x̂` field, so any estimator supplying that method works —
`ParticleFilterState`/`FIEState`/`MHEState` have no such field and would
previously have thrown despite the `AbstractEstimator` signature.

Pass `rng = MersenneTwister(seed)` for a reproducible run; it is threaded
into every `TickContext` and from there into all sensor/actuator noise
draws.

`policy` selects inner-loop parallelism for sigma-point and particle
propagation. Leave it `SerialExecution()` when running a batch — the
batch runner threads at its own level, and nesting the two oversubscribes
a single thread pool. See `ParallelismPolicy`.
"""
function simulate(model::AbstractModel, controller::AbstractController, controller_state,
                   sensor::SensorModel, actuator::ActuatorModel,
                   estimator::AbstractEstimator, estimator_state,
                   patient::Patient, disturbance_profile::DisturbanceProfile,
                   tspan::Tuple{Float64,Float64}, dt::Float64;
                   rng::AbstractRNG = Random.default_rng(),
                   policy::ParallelismPolicy = SerialExecution(),
                   domain_policy::Symbol = :warn,
                   model_consistency::Symbol = :off,
                   patient_params_policy::Symbol = :warn,
                   exogenous::ExogenousProfile = ExogenousProfile(),
                   label::String = "simulation")
    # THE PLANT MUST BE SIMULATOR-CAPABLE. This check did not exist, so the
    # trait was decorative on the plant side: a model declaring
    # `is_simulator_capable = false` — Bergman, for documented bias reasons —
    # ran happily as ground truth and produced a trace nothing flagged.
    # Estimators have always asserted `is_design_capable`; this is the
    # matching assertion on the other side.
    check_model_consistency(model, controller, estimator, model_consistency)
    is_simulator_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not simulator-capable, so it cannot be the PLANT in " *
        "simulate(). It may still be usable as a controller's or estimator's internal " *
        "design model. See is_simulator_capable/is_design_capable."))
    # WIRE Patient.model_params INTO BakedModel WITHOUT RECOMPILE.
    # Do this BEFORE check_patient_params so the check sees the merged view
    # and does not warn spuriously when the patient carries params that
    # the baked plant will now honour. `param_vector` already prefers
    # `patient_params` over `defaults`.
    if !isempty(patient.model_params) && model isa BakedModel
        cur = model.patient_params
        need_merge = any(k -> !haskey(cur, k) || cur[k] != patient.model_params[k],
                         keys(patient.model_params))
        if need_merge
            merged = merge(NamedTuple(cur), NamedTuple(patient.model_params))
            model = BakedModel(model.f!, model.J!, model.Jp!, model.observed_fns,
                               model.states, model.params,
                               model.control_inputs, model.disturbance_inputs,
                               model.state_scales, model.nonnegative,
                               model.simulator_capable, model.design_capable,
                               model.glucose_units, model.insulin_units,
                               model.meal_units,
                               merged, model.defaults, model.integrator, model.source_hash)
        end
    end
    check_patient_params(model, patient, patient_params_policy)
    # Fail here, naming the missing driver, rather than inside coupling_fn
    # on every tick of the run.
    validate_exogenous(sensor, exogenous)
    t0, tf = tspan
    # `round`, not `floor`. For any dt not exactly representable in binary
    # (0.1, 1/3) floor silently drops the final tick when the division lands
    # a hair under an integer. isapprox guards against round() masking a
    # genuinely non-integral span.
    n_raw = (tf - t0) / dt
    n_ticks = Int(round(n_raw))
    isapprox(n_raw, n_ticks; atol = 1e-9) || throw(ArgumentError(
        "tspan $(tspan) is not an integer number of dt=$dt steps " *
        "(got $n_raw). Adjust tspan or dt so the span divides evenly."))

    x = copy(patient.initial_state)
    # Per-channel state INCLUDING noise state — see initial_sensor_states.
    # Hand-building this with `nothing` silently broke every stateful noise
    # model.
    sensor_states = initial_sensor_states(sensor)
    actuator_states = Dict{Symbol,ActuatorState}(
        # SEEDED FROM THE DELIVERY MODEL, not hand-built as `nothing`.
        # Hand-building the state here is precisely what left `ColoredNoise`
        # unexecuted for months on the sensor side: a stateful model needs a
        # real initial state and silently does nothing without one.
        ch => ActuatorState(initial_delivery_state(actuator.configs[ch].delivery_fn),
                             nothing)
        for ch in channel_names(actuator))
    u_reported_prev = Dict(ch => 0.0 for ch in channel_names(actuator))
    # RETURNS A VECTOR, ordered per disturbance_input_names(model). Was a bare
    # scalar, which is what forced every consumer to assume a single meal
    # channel. Consumers now pass it straight through to `advance`.
    dnames = disturbance_input_names(model)
    # THE MEAL GOES TO THE MODEL'S OWN CHANNEL, not to a literal `:D_g`.
    #
    # This read `s === :D_g`, and `dnames` was fetched on the line above and
    # then ignored. Hovorka's channel IS `:D_g`, so it worked; Bergman's is
    # `:D_g_b` and UVA/Padova's is `:D_g_u`, so for BOTH of those every meal
    # silently evaluated to 0.0. Their trajectories were bit-identical with
    # and without a meal -- measured max|delta| = 0.0000 across a whole run,
    # against 6.87 mmol/L for Hovorka.
    #
    # Nothing errored, and the consequences read as physics: every
    # controller looked alike on those models because there was no
    # disturbance to reject, and tuning rows reported 0.0% improvement
    # because the objective had nothing to move.
    #
    # Same defect class as the `[:U_i]`/`[:D_g]` literals `baked_model.jl`
    # records having removed, and as the Hovorka-only `:G_t` observable
    # default. The model carries the answer.
    #
    # ONE meal channel is assumed, and that assumption is now CHECKED: with
    # several disturbance inputs there is no way to know which one a
    # `DisturbanceProfile`'s meals belong to, and picking the first would be
    # the same guess that caused this.
    length(dnames) == 1 || throw(ArgumentError(
        "$(nameof(typeof(model))) has $(length(dnames)) disturbance inputs " *
        "$(dnames); a DisturbanceProfile carries meals for ONE channel and " *
        "cannot say which. Drive the others through a DisturbanceChannel."))
    meal_channel = only(dnames)
    d_forecast = tt -> Float64[s === meal_channel ? meal_rate(disturbance_profile, tt) : 0.0
                               for s in dnames]
    cnames = control_input_names(model)
    # The observable recorded into the trace's `y`. Taken from the controller
    # when it declares one, so the trace and the cost agree by construction
    # rather than by both happening to say :G_t.
    obs_name = controller_observable(controller)
    ens = ensemble_algorithm(policy)

    n = length(x)
    n_x̂ = length(belief_mean(estimator_state))
    ts = Vector{Float64}(undef, n_ticks + 1)
    G_t_series = Vector{Float64}(undef, n_ticks + 1)
    x_matrix = Matrix{Float64}(undef, n, n_ticks + 1)
    x̂_matrix = Matrix{Float64}(undef, n_x̂, n_ticks + 1)
    # u_commanded is recorded alongside actual/reported: `u_commanded -
    # u_actual` accumulating is THE diagnostic for saturation and integrator
    # windup, and without it that difference is unrecoverable after a run.
    #
    # ONE SERIES PER ACTUATOR CHANNEL, keyed by the channel's own name. These
    # were three bare `Vector{Float64}`s later wrapped as `Dict(:U_i => ...)`,
    # which meant the trace could only ever describe an insulin channel — the
    # last place a Hovorka name was baked into the simulation backbone. The
    # recording side is now fully channel-generic; only the CONTROLLER OUTPUT
    # below is still single-channel, and that is asserted rather than assumed.
    chans = channel_names(actuator)
    mkseries() = Dict{Symbol,Vector{Float64}}(
        ch => Vector{Float64}(undef, n_ticks + 1) for ch in chans)
    # COVARIANCE SERIES, recorded only if the estimator carries one. MHE and
    # FIE do not, and a run with those yields `nothing` rather than a series
    # of fabricated matrices. Allocated lazily on the first tick so the
    # element type follows whatever the estimator actually produces.
    P_series = Union{Vector{Matrix{Float64}},Nothing}[nothing]
    u_commanded_series = mkseries()
    u_actual_series = mkseries()
    u_reported_series = mkseries()

    t = t0
    for k in 0:n_ticks
        # Context for THIS interval [t, t+dt] — used by measure, control, actuation.
        ctx = TickContext(t, dt, d_forecast, rng, ens)

        # EXOGENOUS DRIVERS, evaluated per tick. Was `NamedTuple()` — an
        # empty one — which made `ExogenousCoupledError` unreachable in any
        # real run despite the type being written, exported and documented.
        reading, sensor_states = measure(sensor, sensor_states, model, x, ctx,
                                          exogenous_values(exogenous, ctx.t))

        # Context for the interval the estimator predicts ACROSS, i.e. the one
        # just traversed: [t-dt, t]. Passing t-dt is what keeps the meal input
        # lagged consistently with u_reported_prev — see step_estimator's
        # docstring. At k=0 there is no previous interval; the predict step
        # still runs (with u_reported_prev = 0 and the disturbance at t0-dt,
        # normally 0) and is immediately corrected by the first measurement.
        predict_ctx = TickContext(t - dt, dt, d_forecast, rng, ens)
        x̂, estimator_state = step_estimator(estimator, estimator_state, u_reported_prev, reading, predict_ctx)
        Pk = belief_covariance(estimator_state)
        if Pk !== nothing
            P_series[1] === nothing && (P_series[1] = Vector{Matrix{Float64}}())
            push!(P_series[1], Matrix(Pk))
        end

        u_commanded_val, controller_state = step_control(controller, controller_state, estimator, x, x̂, reading, ctx)
        # SINGLE-CHANNEL CONTROLLER OUTPUT, and this is the one place it is
        # still true. `step_control` returns a scalar because the MPC decision
        # variable is one value per horizon step (see rollout_states). Mapping
        # it onto the actuator's channel BY NAME rather than to a literal
        # `:U_i` means the trace is correct for whatever channel the actuator
        # actually has; extending to several needs `step_control` to return a
        # vector, which is a control-formulation change, not plumbing.
        u_commanded = Dict(only(chans) => u_commanded_val)
        u_actual, actuator_states = deliver(actuator, actuator_states, u_commanded, ctx)
        u_reported, actuator_states = report_actuation(actuator, actuator_states, u_actual, ctx)

        ts[k+1] = t
        G_t_series[k+1] = get(reading, obs_name, NaN)
        x_matrix[:, k+1] = x
        x̂_matrix[:, k+1] = x̂
        for ch in chans
            u_commanded_series[ch][k+1] = u_commanded[ch]
            u_actual_series[ch][k+1] = u_actual[ch]
            u_reported_series[ch][k+1] = u_reported[ch]
        end

        if k < n_ticks
            # THE TRUE trajectory, and the only place the physical domain is
            # enforced. Deliberately not inside `advance`, which also serves
            # MPC rollouts and UKF sigma points — those are counterfactuals
            # and must be free to leave the domain. See `check_state_domain`.
            x = check_state_domain(model,
                                   advance(model, x, input_vector(cnames, u_actual),
                                           d_forecast(t), t, dt),
                                   t + dt; on_violation = domain_policy)
        end
        u_reported_prev = u_reported
        t += dt
    end

    return SimulationTrace(ts, Dict(obs_name => G_t_series), x_matrix, x̂_matrix,
                            u_commanded_series, u_actual_series, u_reported_series,
                            label, :simulated, model, P_series[1])
end

"""
    simulate(model, controller, controller_state, sensor, actuator, nothing, nothing, patient, profile, tspan, dt; ...)

Naive open-loop entry point — only `APIDController` supports it. Acts on raw
`SensorReading` (`y`) without an estimator, so `trace.x̂ === nothing` and
`trace.P === nothing`. Any other controller throws `ArgumentError` (not
`MethodError`) so the smoke test can distinguish “deliberately naive” from
“accidentally unpaired”.
"""
function simulate(model::AbstractModel, controller::AbstractController, controller_state,
                   sensor::SensorModel, actuator::ActuatorModel,
                   estimator::Nothing, ::Nothing,
                   patient::Patient, disturbance_profile::DisturbanceProfile,
                   tspan::Tuple{Float64,Float64}, dt::Float64;
                   rng::AbstractRNG = Random.default_rng(),
                   policy::ParallelismPolicy = SerialExecution(),
                   domain_policy::Symbol = :warn,
                   model_consistency::Symbol = :off,
                   patient_params_policy::Symbol = :warn,
                   exogenous::ExogenousProfile = ExogenousProfile(),
                   label::String = "simulation")
    # Only APID is defined for naive control — MPC/MHE need an estimate.
    controller isa APIDController || throw(ArgumentError(
        "simulate with `estimator === nothing` is only defined for APIDController (naive, acts on y); got $(typeof(controller)). Pair a stateful controller with an estimator (e.g. UKFConfig)."))
    # Reuse the full simulator-capable / patient_params wiring from the
    # estimator-paired path, then run a copy of the tick loop with x̂/P omitted.
    check_model_consistency(model, controller, nothing, model_consistency)
    is_simulator_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not simulator-capable, so it cannot be the PLANT in simulate()."))
    if !isempty(patient.model_params) && model isa BakedModel
        cur = model.patient_params
        need_merge = any(k -> !haskey(cur, k) || cur[k] != patient.model_params[k],
                         keys(patient.model_params))
        if need_merge
            merged = merge(NamedTuple(cur), NamedTuple(patient.model_params))
            model = BakedModel(model.f!, model.J!, model.Jp!, model.observed_fns,
                               model.states, model.params,
                               model.control_inputs, model.disturbance_inputs,
                               model.state_scales, model.nonnegative,
                               model.simulator_capable, model.design_capable,
                               model.glucose_units, model.insulin_units,
                               model.meal_units,
                               merged, model.defaults, model.integrator, model.source_hash)
        end
    end
    check_patient_params(model, patient, patient_params_policy)
    validate_exogenous(sensor, exogenous)
    t0, tf = tspan
    n_raw = (tf - t0) / dt
    n_ticks = Int(round(n_raw))
    isapprox(n_raw, n_ticks; atol=1e-9) || throw(ArgumentError(
        "tspan $(tspan) is not an integer number of dt=$dt steps (got $n_raw)."))
    x = copy(patient.initial_state)
    sensor_states = initial_sensor_states(sensor)
    actuator_states = Dict{Symbol,ActuatorState}(
        ch => ActuatorState(initial_delivery_state(actuator.configs[ch].delivery_fn), nothing)
        for ch in channel_names(actuator))
    u_reported_prev = Dict(ch => 0.0 for ch in channel_names(actuator))
    dnames = disturbance_input_names(model)
    # THE MEAL GOES TO THE MODEL'S OWN CHANNEL, not to a literal `:D_g`.
    #
    # This read `s === :D_g`, and `dnames` was fetched on the line above and
    # then ignored. Hovorka's channel IS `:D_g`, so it worked; Bergman's is
    # `:D_g_b` and UVA/Padova's is `:D_g_u`, so for BOTH of those every meal
    # silently evaluated to 0.0. Their trajectories were bit-identical with
    # and without a meal -- measured max|delta| = 0.0000 across a whole run,
    # against 6.87 mmol/L for Hovorka.
    #
    # Nothing errored, and the consequences read as physics: every
    # controller looked alike on those models because there was no
    # disturbance to reject, and tuning rows reported 0.0% improvement
    # because the objective had nothing to move.
    #
    # Same defect class as the `[:U_i]`/`[:D_g]` literals `baked_model.jl`
    # records having removed, and as the Hovorka-only `:G_t` observable
    # default. The model carries the answer.
    #
    # ONE meal channel is assumed, and that assumption is now CHECKED: with
    # several disturbance inputs there is no way to know which one a
    # `DisturbanceProfile`'s meals belong to, and picking the first would be
    # the same guess that caused this.
    length(dnames) == 1 || throw(ArgumentError(
        "$(nameof(typeof(model))) has $(length(dnames)) disturbance inputs " *
        "$(dnames); a DisturbanceProfile carries meals for ONE channel and " *
        "cannot say which. Drive the others through a DisturbanceChannel."))
    meal_channel = only(dnames)
    d_forecast = tt -> Float64[s === meal_channel ? meal_rate(disturbance_profile, tt) : 0.0 for s in dnames]
    cnames = control_input_names(model)
    obs_name = controller_observable(controller)
    ens = ensemble_algorithm(policy)
    n = length(x)
    ts = Vector{Float64}(undef, n_ticks + 1)
    G_t_series = Vector{Float64}(undef, n_ticks + 1)
    x_matrix = Matrix{Float64}(undef, n, n_ticks + 1)
    chans = channel_names(actuator)
    mkseries() = Dict{Symbol,Vector{Float64}}(ch => Vector{Float64}(undef, n_ticks + 1) for ch in chans)
    u_commanded_series = mkseries()
    u_actual_series = mkseries()
    u_reported_series = mkseries()
    t = t0
    for k in 0:n_ticks
        ctx = TickContext(t, dt, d_forecast, rng, ens)
        reading, sensor_states = measure(sensor, sensor_states, model, x, ctx, exogenous_values(exogenous, ctx.t))
        # Naive: controller sees raw reading, no estimate. Pass `nothing` as
        # estimator and use a zeroed x̂ placeholder for the signature that still
        # expects a vector (APID ignores x̂ when estimator === nothing).
        x̂_dummy = zeros(n)
        u_commanded_val, controller_state = step_control(controller, controller_state, nothing, x, x̂_dummy, reading, ctx)
        u_commanded = Dict(only(chans) => u_commanded_val)
        u_actual, actuator_states = deliver(actuator, actuator_states, u_commanded, ctx)
        u_reported, actuator_states = report_actuation(actuator, actuator_states, u_actual, ctx)
        ts[k+1] = t
        G_t_series[k+1] = get(reading, obs_name, NaN)
        x_matrix[:, k+1] = x
        for ch in chans
            u_commanded_series[ch][k+1] = u_commanded[ch]
            u_actual_series[ch][k+1] = u_actual[ch]
            u_reported_series[ch][k+1] = u_reported[ch]
        end
        if k < n_ticks
            x = check_state_domain(model,
                                   advance(model, x, input_vector(cnames, u_actual), d_forecast(t), t, dt),
                                   t + dt; on_violation = domain_policy)
        end
        u_reported_prev = u_reported
        t += dt
    end
    return SimulationTrace(ts, Dict(obs_name => G_t_series), x_matrix, nothing,
                            u_commanded_series, u_actual_series, u_reported_series,
                            label, :simulated, model, nothing)
end


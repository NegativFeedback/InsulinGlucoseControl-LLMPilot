# src/models/hovorka.jl
#
# The Hovorka equations, term by term:  tex/main.tex [TEX:hovorka-eqs]
# The piecewise EGP/uptake terms:  tex/main.tex [TEX:hovorka-piecewise]
#
# Adapted from the user-provided reference implementation
# (ProjectCoreModelV2.jl). Physics/equations are UNCHANGED — only the
# module wrapper was removed so this can be `include`d into the parent
# InsulinGlucoseControl module, and a thin `HovorkaModel <: AbstractModel`
# wrapper + `state_names` accessor were added at the bottom so the sensor
# architecture (src/sensors/) can enumerate observable states generically
# instead of hardcoding them. Nothing below the "--- wrapper ---" line
# existed in the original file.

#Define new unit - non-SI International Unit U
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@hovorkaNonlinear2004]   the source paper for these equations AND
#                             for the NMPC controller paired with them.
#                             NOTE refs.bib duplicates this as
#                             hovorkaNonlinear2004a — dedupe in Zotero.
#                             This is also the paper to check the Q1
#                             mass-balance question flagged below against.
#   [@wilinskaInsulin2005b]   insulin kinetics in T1D, continuous and
#                             bolus delivery — the subcutaneous absorption
#                             model behind the s1/s2/I_t chain here
#   [@wilinskaSimulation2008] comparison of simulation models for
#                             in-silico closed-loop testing; the standard
#                             justification for using Hovorka as a
#                             simulator rather than only as a design model
#   [@wilinskaSimulation2010] the synthetic-cohort parameter distributions,
#                             for generating virtual patients from this
#                             model rather than a single parameter set
@dimension IU "IU" InternationalUnits
@refunit  U "U" MedicationStandardUnit IU true

# `@__MODULE__`, NOT a named module. This file used to be included into
# InsulinGlucoseControl; it is now included into ext/IGCSymbolicExt.jl.
# Naming the core explicitly means the extension evaluates into a CLOSED
# module, which Julia rejects: "Evaluation into the closed module
# InsulinGlucoseControl breaks incremental compilation". `@__MODULE__`
# registers the custom IU dimension wherever this file is included, so it
# is correct in both places.
Unitful.register(@__MODULE__)
#Hovorka (2004) Model Implementation

@parameters BW = 70 [unit=u"kg"] #patient bodyweight assumed - Hovorka et al repeatedly assumes a BW value implicitly for dimensionality to work
#Model Constants (table 1, Hovorka 2004)
@parameters k12 = 0.066 [unit=u"minute^-1"] #Transfer Rate
@parameters ka1 = 0.006 [unit=u"minute^-1"] #Deactivation Rate
@parameters ka2 = 0.06 [unit=u"minute^-1"] #Deactivation Rate
@parameters ka3 = 0.03 [unit=u"minute^-1"] #Deactivation Rate
@parameters ke = 0.138 [unit=u"minute^-1"] #Insulin Elimination Rate from Plasma
@parameters VI = 0.12 [unit=u"L*kg^-1"] #Insulin Distribution Volume
@parameters VG = 0.16 [unit=u"L*kg^-1"] #Glucose Disttribution Volume
@parameters AG = 0.8 [unit=u"NoUnits"] #Carbohydrate Bioavailability
@parameters tmaxG = 40 [unit=u"minute"] #Time-to-Max of Carbohydrate absorption

#Model Parameters (table 2, Hovorka 2004)
@parameters S_IT = 0.00512 [unit=u"L*minute^-1*mU^-1"] #Insulin sensitivity of distribution/transport
@parameters S_ID = 0.00082 [unit=u"L*minute^-1*mU^-1"] #Insulin sensitivity of disposal
@parameters S_IE = 0.052 [unit=u"L*minute^-1*mU^-1"] #Insulin sensitivity of Endogenous Glucose Production (EGP)
@parameters EGP0 = 0.0161 [unit=u"mmol*kg^-1*minute^-1"] #EGP extrapolated to zero insulin concentration
@parameters F01 = 0.0097 [unit=u"mmol*kg^-1*minute^-1"] #Non-Insulin-dependent glucose flux - split conditional handled in the equation
#@parameters Fr = 0 [unit=u"mmol*kg^-1*minute^-1"] #Renal glucose elimination, assumed 0 here for non-hypergycemic linearizing assumption
@parameters tmaxI = 55 [unit=u"minute"] #Time-to-Maximum of absorption of subcutaneous injected short-acting insulin

#Model Constants (derived from relationships defined in table 2 and table 2 description (b) - not properly defined explicitly in paper, Hovorka 2004)
@parameters kb1 = (ka1*S_IT) [unit=u"L*minute^-2*mU^-1"] #Activation Rate
@parameters kb2 = (ka2*S_ID) [unit=u"L*minute^-2*mU^-1"] #Activation Rate
@parameters kb3 = (ka3*S_IE) [unit=u"L*minute^-1*mU^-1"] #Activation Rate

#Time variables
@independent_variables t [unit=u"minute"]

#Internal States
@variables G_t(t) [unit=u"mmol*L^-1"] #Glucose plasma concentration, output
@variables I_t(t) [unit=u"mU*L^-1"] #Insulin plasma concentration, output in alternate case
@variables Q1(t) [unit=u"mmol"] #Accessible glucose mass (compartment 1)
@variables Q2(t) [unit=u"mmol"] #Inaccessible glucose mass (compartment 2)
@variables x1(t) [unit=u"minute^-1"] #Action 1 of insulin on glucose kinetics
@variables x2(t) [unit=u"minute^-1"] #Action 2 of insulin on glucose kinetics
@variables x3(t) [unit=u"NoUnits"] #Action 3 of insulin on glucose kinetics
@variables s1(t) [unit=u"mU"] #Insulin Absorption depot 1
@variables s2(t) [unit=u"mU"] #Insulin Absorption depot 2
@variables U_g(t) [unit=u"mmol*minute^-1"] #Glucose infusion derived from "meals"
@variables G1(t) [unit=u"mmol"] # gut compartment 1
@variables G2(t) [unit=u"mmol"] # gut compartment 2

#Inputs
@variables U_i(t) [unit=u"mU*minute^-1", input = true] #insulin input, u_i(t)
#@variables U_g_direct(t) [unit=u"mmol*minute^-1", input = true] #glucose control input for "toy" case, direct glucose absorption, not from original paper
@variables D_g(t) [unit=u"mmol*minute^-1", input = true] #meal disturbance
#Define Differentiation operation
D = Differential(t)

#Internal State ODEs
eqs = [
    # FLAGGED FIX (was a silent correctness bug, not a syntax error):
    # lines below previously ended with `\` as a line-continuation
    # character. Julia has NO backslash continuation — `\` is the
    # left-division operator (`2 \ 6 == 3.0`). The original therefore
    # PARSED CLEANLY but evaluated as a chain of left-divisions,
    # roughly ((term1 \ (+k12*Q2)) \ (+ifelse(...))) + U_g + ...,
    # instead of summing the terms. It would have loaded and run,
    # producing wrong Q1 dynamics with no error. Continuation is now
    # by trailing `+`, which is how Julia actually continues a line.
     D(Q1) ~ -(ifelse(G_t >= 4.5, F01, F01*G_t/4.5) / (VG*G_t) + x1)*Q1 +  #split conditional added for F01; +x1 — see REVIEW note below
             k12*Q2 +
             ifelse(G_t >= 9.0, -0.003*(G_t - 9.0)*VG*BW, 0.0) +      #split conditional added for Fr
             U_g + EGP0*BW*(1-x3),
    # ── FOR REVIEW: `- x1*Q1` ADDED (2026-08-01) ─────────────────────
    # Derivation, measured evidence and open-verification note:
    #   tex/main.tex  \S Hovorka mass balance   [TEX:hovorka-massbalance]
    # The `+ x1` inside the bracket above is an addition to this file,
    # made on request. Previously D(Q1) carried no x1 term while D(Q2)
    # gained `+ x1*Q1`, so glucose entered compartment 2 without leaving
    # compartment 1 and the two-compartment mass balance did not close.
    # Hovorka (2004) Eq. 1 is
    #     dQ1/dt = -[F01c/(VG*G) + x1]Q1 + k12*Q2 - FR + UG + EGP0(1-x3)
    # and the bracketed form above now matches it term for term.
    #
    # WHY IT MATTERED, measured before the change: with the term absent,
    # x1 injected mass into Q2 without removing it from Q1 while k12*Q2
    # returned it, closing a positive feedback loop through insulin. Open
    # loop with no meal, u_i held at 100 mU/min, the effect of insulin on
    # glucose INVERTED SIGN between 30 and 60 minutes and then diverged:
    #     t=30min   G_t 17.357 vs 17.367 at u=0   (-0.01%)
    #     t=60min   G_t 19.872 vs 19.133          (+3.9%)
    #     t=120min  G_t 48.32  vs 20.554          (+135%)
    #     t=480min  G_t 4.0e13 vs 22.743
    # Total glucose mass Q1+Q2 also grew faster at higher insulin (233.6
    # vs 218.8 mmol at 60 min, no meal), which is the mass-balance leak
    # showing up directly.
    #
    # This is a MODELLING change and has not been independently verified
    # against the paper by the author — confirm before relying on any
    # result produced with it, and re-check that the sign and magnitude
    # of insulin's effect are now physiologically sensible.
     D(Q2) ~ x1*Q1 - (k12+x2)*Q2,
     D(x1) ~ -ka1*x1 + kb1*I_t,
     D(x2) ~ -ka2*x2 + kb2*I_t,
     D(x3) ~ -ka3*x3 + kb3*I_t,
     D(s1) ~ U_i - (s1/tmaxI),
     D(s2) ~ (s1/tmaxI) - (s2/tmaxI),
     D(I_t) ~ (s2/(tmaxI*VI*BW)) - ke*I_t,
  # Replace the U_g algebraic equation with:
     D(G1) ~ AG * D_g - G1/tmaxG,   # D_g here is mmol/min meal rate, not a bolus
     D(G2) ~ G1/tmaxG- G2/tmaxG,
    # U_g becomes:
     U_g ~ G2/tmaxG,    #from G(t) = Q1(t)/VG from Hovorka (2004) equation 1 (incorrectly transcribed in the paper)
    # FLAGGED ADDITION (not in the original reference file): G_t is used
    # throughout the equations above (the F01/Fr split-conditionals) but
    # was never actually DEFINED by an equation — the system was
    # underdetermined and would not construct. This equation is added
    # based on the comment directly above (`G(t) = Q1(t)/VG`), which is
    # exactly Hovorka's own G(t) = Q1(t)/VG relationship. Please confirm
    # this is correct — everything downstream (ODEProblem construction,
    # sensing G_t) depends on it, and I'm not fully certain this is what
    # was originally intended versus some other resolution.
     G_t ~ Q1/(VG*BW)
    ]
# ── PROPOSED FIX, applied — please confirm against Hovorka (2004) ────
# Was `G_t ~ Q1/VG`. The units DECLARED IN THIS FILE make that wrong:
#   Q1  [mmol]      VG [L*kg^-1]      G_t [mmol*L^-1]
#   Q1/VG      -> mmol*kg/L   (not a concentration)
#   Q1/(VG*BW) -> mmol/L      (matches G_t's declared unit)
# Every other term in D(Q1) already carries BW — EGP0*BW, the Fr term's
# VG*BW, and D(I_t)'s VI*BW — and the F01 term closes dimensionally only
# with the BW form. So this reads as a transcription slip, not a per-kg
# convention choice.
#
# The consequence was severe and silent: at the MVP's initial Q1 = 100,
# `Q1/VG` gives G_t = 625 mmol/L against a physiological 4-10. That is
# what produced NMPC stage costs of 1e6-4e7 (3*(625-6)^2 ~ 1.1e6) and made
# every solve look non-convergent — the controller was tracking a setpoint
# ~100x away from a plant reading nonsense. The smoke test could not catch
# it: it asserts only `isfinite` and `> 0`.
#
# This is the equation the file's own FLAGGED ADDITION note asked to have
# confirmed. Revert if Hovorka's convention is per-kg Q1 — but then
# EGP0*BW and VI*BW need the BW removed for consistency.
#System Construction
@named Hovorka_et_al = System(eqs,t)   # was ODESystem — deprecated in MTK v10+

#Simplifies and checks dimensionality
# was `structural_simplify(Hovorka_et_al, (inputs=[U_i, D_g]))`. Both the
# function and the positional io form are deprecated in MTK v10+; `inputs`
# is now a keyword. WATCH THE STATE ORDERING after this change — the
# post-compile unknown order is load-bearing for every state vector in the
# package, and test/test_smoke.jl testset 1 @info's it precisely so a shift
# is visible rather than silent.
HovorkaModel_sys = mtkcompile(Hovorka_et_al; inputs = [U_i, D_g])

@unpack x1, x2, x3, s1, s2, Q1, Q2, G1, G2, G_t, I_t, U_i, D_g = Hovorka_et_al

# --- wrapper ---
#
# Everything below is new: a thin AbstractModel wrapper so this model can
# be passed into `simulate` alongside Bergman/UVA-Padova once those exist,
# and so `SensorModel` can enumerate states BY SYMBOL rather than by
# hardcoded index (per instruction: observability must not be hardcoded
# unless the model structurally demands it).
#
# `HovorkaTrace` is built ONCE here, at module-load time, from the
# un-simplified `Hovorka_et_al` and the simplified `HovorkaModel_sys` —
# this is the model-STRUCTURAL tier described in InsulinGlucoseControl.jl:
# fixed for every patient that ever uses this model, never rebuilt per
# patient. It records which named variables (x1, x2, x3, s1, s2, Q1, Q2,
# G1, G2, G_t, I_t) survive `structural_simplify` as true ODE unknowns,
# and which (U_g, defined by U_g ~ G2/tmaxG) are reduced to algebraic/
# observed — eliminated from the integrated state vector but still
# symbolically recoverable via `eliminated_defs`.
const HovorkaTrace = trace_states(Hovorka_et_al, HovorkaModel_sys)

# HovorkaModel can serve EITHER role — a capability declared via traits,
# not a disjoint subtype (see is_simulator_capable/is_design_capable in
# InsulinGlucoseControl.jl; an earlier draft wrongly made this
# `<: SimulatorModel` exclusively). If anything it leans toward the
# design role: 10 states with a fixed physiological structure is already
# a simplification relative to full patient physiology, closer to "a
# model a controller could reason over" than to an irreducible ground
# truth. Both are declared true below since it's usable either way.
"""
    HovorkaModel{P<:NamedTuple} <: AbstractModel

The Hovorka (2004) glucose-insulin model, wrapped for this package's
`AbstractModel` interface.

Declares BOTH capability traits true (`is_simulator_capable` and
`is_design_capable`): it can generate ground truth, and it can serve as a
controller's or estimator's internal model. If anything it leans toward
the design role — a fixed 10-state structure is already a simplification
relative to full patient physiology.

# Fields
- `sys::System`: the `mtkcompile`d MTK system, shared by all patients
- `trace::ModelStateTrace`: which variables survive simplification; shared, built once
- `patient_params::P`: per-patient overrides, applied at call time rather than baked in
"""
struct HovorkaModel{P<:NamedTuple} <: AbstractModel
    sys::System
    trace::ModelStateTrace      # shared across all patients — see above
    patient_params::P           # per-patient overrides (BW, S_IT, etc.) — applied at call-time, not baked into the struct.
                                 # Parameterized over P rather than annotated bare ::NamedTuple —
                                 # a bare NamedTuple type is itself a UnionAll (not concrete
                                 # without its {names,types} parameters), so an unparameterized
                                 # field is the same type-instability as ::Any, just less obviously.
end

HovorkaModel(patient_params::NamedTuple) = HovorkaModel(HovorkaModel_sys, HovorkaTrace, patient_params)

is_simulator_capable(::HovorkaModel) = true
is_design_capable(::HovorkaModel) = true

"""
    state_names(m::HovorkaModel)

Returns the model's true ODE state variables (post `structural_simplify`,
via `m.trace.post_simplify_states`) as symbols, for generic sensor
construction. Does NOT distinguish "physically measurable" states from
purely internal ones (e.g. x1, x2, x3 are insulin action states with no
physical sensor) — that judgment is a modeling decision for whoever
constructs a `SensorModel` against this list, not something this function
should silently filter. Any state eliminated by `structural_simplify`
(currently just U_g) is absent here — that's the "unless a given model
demands it" exception to "never hardcode observability," made explicit
via the trace rather than silently dropped.
"""
state_names(m::HovorkaModel) = m.trace.post_simplify_states

"""
    control_input_names(m::HovorkaModel) = [:U_i]
    disturbance_input_names(m::HovorkaModel) = [:D_g]

Hovorka has exactly two structural inputs (declared in `structural_simplify`
above): `U_i` (insulin infusion rate) is the one controller-actuated
channel — what `ActuatorModel` validates against; `D_g` (meal glucose
rate) is a disturbance, not actuator-mediated, and belongs to a
`DisturbanceProfile` instead.
"""
control_input_names(m::HovorkaModel) = [:U_i]
disturbance_input_names(m::HovorkaModel) = [:D_g]

"""
    build_patient_problem(model::HovorkaModel, patient::Patient, tspan)

Option A wrapped in C: a single canonical `ODEProblem` template is built
ONCE (lazily, on first use, cached in `_HOVORKA_TEMPLATE_PROBLEM`) from
`model.sys`, and each patient's problem is produced via
`remake(template; u0=..., p=...)` — cheap, since it never re-runs
`structural_simplify` per patient. `remake` itself is what makes
state-vector dimensionality structurally invariant across patients
(parameter VALUES can differ, the parameter/state SET cannot) — asserted
explicitly here via `model.trace`, not left as an assumption.

VERIFIED 2026-08-12, AND THE ANSWER IS THAT NOTHING CHECKS THEM. This uses
plain `Float64` values for `u0`/`p`, matching the reference file's own
convention (`@parameters BW = 70 [unit=u"kg"]` — a bare default, not
`70u"kg"`). The open question here used to be whether the `[unit=...]`
annotations act as a dimensional-consistency check at system-definition
time. They do not, for three independent reasons:

  * Nothing in this package calls `check_units` or `validate`.
  * `ModelingToolkit.check_units` is a NO-OP STUB in 11.37.1 —
    `check_units(_...) = true` in ModelingToolkitBase's `unit_check.jl`.
    It returns `true` for any argument, including nonsense. The working
    implementation moved to `MTKDynamicQuantitiesExt`, loaded only when
    DynamicQuantities is imported.
  * These annotations are UNITFUL, and Unitful is no longer a dependency
    of ModelingToolkit at all. The live checker is DynamicQuantities-based.

So the 37 annotations below are DOCUMENTATION, not validation. They are
worth keeping as such — they record the intended dimension of every
quantity — but no test or build step confirms the equations are
dimensionally consistent, and a wrong one would not be caught here.
Getting a real check means adding DynamicQuantities and porting the
annotations to it; see `test/test_units_bridge.jl` for the pinned
behaviour.
"""
function build_patient_problem(model::HovorkaModel, patient::Patient, tspan)
    assert_dimensionality(model.trace, patient.initial_state, patient.id)
    u0 = _hovorka_u0_map(model, patient.initial_state)
    p = _hovorka_param_map(model.patient_params)
    p[U_i] = 0.0  # overwritten every control tick by `advance` below via remake
    p[D_g] = 0.0
    return remake(_hovorka_template_problem(); u0 = u0, p = p, tspan = tspan)
end

"""
    advance(model::HovorkaModel, x, u_actual, d_g_rate, t, dt) -> x_next

NEW GENERIC FUNCTION, not part of the original design discussion — added
because the documented functor contract (`model(x, u_actual, d, t) -> ẋ`,
a raw derivative) doesn't match what an MTK-based model actually wants to
expose for integration: MTK's own compiled `remake`/`solve` machinery is
more natural and robust here than manually integrating a bare derivative
function. `advance` is the real per-tick integration primitive used by
`simulate()`'s loop, UKF's sigma-point propagation, and NMPC's rollout;
the bare functor call promised in `AbstractModel`'s docstring is NOT
implemented for `HovorkaModel` — `advance` supersedes it for every
practical MVP purpose. Flagging this as a real (if low-risk, easily
revisited) architectural decision made without asking first, purely
because the MVP couldn't proceed without picking something here.

Zero-order-hold (piecewise-constant) semantics: `u_actual` (insulin) and
`d_g_rate` (meal glucose rate through `D_g`) are held CONSTANT over
`[t, t+dt]` — the standard digital-control assumption, consistent with
"how should meals enter Hovorka's dynamics" being decided as a rate
pulse through `D_g` rather than a discrete state jump.
"""
function advance(model::HovorkaModel, x::AbstractVector{<:Real},
                  u_actual::AbstractVector{<:Real}, d_g_rate::AbstractVector{<:Real},
                  t::Real, dt::Real)
    u0 = _hovorka_u0_map(model, collect(float.(x)))
    p = _hovorka_param_map(model.patient_params)
    _write_inputs!(p, model, u_actual, d_g_rate)
    prob = remake(_hovorka_template_problem(); u0 = u0, p = p, tspan = (t, t + dt))
    sol = solve(prob, Tsit5(); save_everystep = false, save_start = false)
    # `sol.u[end]`, NOT `sol[end]`. In current SciMLBase an ODESolution
    # indexes as a flattened array, so `sol[end]` returns the LAST SCALAR
    # (hence `MethodError: no method matching Vector{Float64}(::Float64)`),
    # while `sol.u[end]` is the final state VECTOR. propagate_ensemble
    # below already used the correct form; this is now consistent with it.
    #
    # The ordering assumption formerly flagged VERIFY LOCALLY here is now
    # checked in test/test_smoke.jl rather than assumed.
    # NO domain check here. `advance` is used for hypothetical propagation
    # (MPC rollouts, UKF sigma points) as well as for the true state, and a
    # counterfactual leaving the physical domain must score badly rather than
    # raise. `simulate` checks the true trajectory instead — see
    # `check_state_domain`.
    return Vector{Float64}(sol.u[end])
end

"""
    nonnegative_states(::HovorkaModel)

ALL ten Hovorka states are physically non-negative: `Q1`/`Q2` are glucose
masses, `s1`/`s2` are subcutaneous insulin depot contents, `I_t` is a plasma
concentration, `G1`/`G2` are gut compartment masses, and `x1`/`x2`/`x3` are
insulin ACTIONS, which are activations rather than signed quantities.

Declared explicitly rather than inferred. Nothing in the equations or in
MTK's metadata says a state is non-negative, so this is model knowledge that
has to be stated by whoever knows the model.
"""
nonnegative_states(m::HovorkaModel) = registry_model(:hovorka).nonnegative_states
glucose_units(m::HovorkaModel) = registry_model(:hovorka).glucose_units
insulin_units(m::HovorkaModel) = registry_model(:hovorka).insulin_units
meal_units(m::HovorkaModel) = registry_model(:hovorka).meal_units

"""
    propagate_ensemble(model::HovorkaModel, states, u_actual, d_g_rate, t, dt;
                       ensemble_alg = EnsembleSerial())

`EnsembleProblem`-backed batch propagation: builds ONE `ODEProblem` for the
shared parameters and interval, then varies `u0` across trajectories via
`prob_func`.

Two wins over calling `advance` in a loop:

  1. The parameter map (`_hovorka_param_map`, which allocates a `Dict`) is
     built once for the whole ensemble instead of once per trajectory.
     With 21 sigma points that is a 21x reduction in that allocation.
  2. `ensemble_alg` can be `EnsembleThreads()` to run trajectories in
     parallel — chosen by `ParallelismPolicy`, never hardcoded, so it
     cannot nest inside batch-level threading.

`safetycopy = false` is safe here because `prob_func` calls `remake`, which
returns a fresh problem rather than mutating the prototype.

VERIFY LOCALLY: assumes `states[i]` is ordered per
`trace.post_simplify_states`, matching `advance`'s own assumption about
`sol.u[end]`. The first trajectory is built through the symbolic `u0map`
so MTK fixes the ordering; the rest are plain vectors in that same order.
"""
function propagate_ensemble(model::HovorkaModel, states::Vector{Vector{Float64}},
                            u_actual::AbstractVector{<:Real},
                            d_g_rate::AbstractVector{<:Real}, t::Real, dt::Real;
                            ensemble_alg = EnsembleSerial())
    isempty(states) && return Vector{Float64}[]

    p = _hovorka_param_map(model.patient_params)
    _write_inputs!(p, model, u_actual, d_g_rate)
    base = remake(_hovorka_template_problem();
                  u0 = _hovorka_u0_map(model, states[1]), p = p, tspan = (t, t + dt))

    # SciMLBase changed the EnsembleProblem callback signature from
    # `(prob, i, repeat)` to `(prob, ctx)`, where `ctx::EnsembleContext`
    # carries the per-trajectory metadata: `ctx.sim_id` is the unique index
    # in 1:trajectories and `ctx.repeat` the repeat count. The old arity
    # fails with "no method matching (::var\"#N#M\")(::ODEProblem,
    # ::EnsembleContext)". Requires SciMLBase 3.x; see [compat].
    prob_func = (prob, ctx) -> remake(prob; u0 = states[ctx.sim_id])
    ens = EnsembleProblem(base; prob_func = prob_func, safetycopy = false)
    sols = solve(ens, Tsit5(), ensemble_alg; trajectories = length(states),
                 save_everystep = false, save_start = false)
    # `sols.u`, NOT `sols`. Same SciMLBase flattening as `sol.u[end]` above:
    # an EnsembleSolution now iterates as a flattened array, so `for sol in
    # sols` yields Float64 scalars rather than ODESolutions (hence
    # "FieldError: type Float64 has no field u"). `sols.u` is the vector of
    # per-trajectory solutions.
    return [Vector{Float64}(sol.u[end]) for sol in sols.u]
end

# --- parameter/state symbol maps and helpers ---
#
# Maps patient_params/state-vector Symbols to the actual MTK symbolic
# variables defined above (BW, k12, ... are Julia variables bound to Num
# objects in THIS file's scope already). Excludes kb1/kb2/kb3 — see
# _hovorka_param_map below for why those are computed explicitly rather
# than left to MTK's parameter-dependency resolution.
const HOVORKA_PARAM_SYMS = Dict{Symbol,Any}(
    :BW => BW, :k12 => k12, :ka1 => ka1, :ka2 => ka2, :ka3 => ka3, :ke => ke,
    :VI => VI, :VG => VG, :AG => AG, :tmaxG => tmaxG,
    :S_IT => S_IT, :S_ID => S_ID, :S_IE => S_IE, :EGP0 => EGP0, :F01 => F01, :tmaxI => tmaxI,
)

const HOVORKA_PARAM_DEFAULTS = Dict{Symbol,Float64}(
    :BW => 70.0, :k12 => 0.066, :ka1 => 0.006, :ka2 => 0.06, :ka3 => 0.03, :ke => 0.138,
    :VI => 0.12, :VG => 0.16, :AG => 0.8, :tmaxG => 40.0,
    :S_IT => 0.00512, :S_ID => 0.00082, :S_IE => 0.052, :EGP0 => 0.0161, :F01 => 0.0097, :tmaxI => 55.0,
)

"""
    HOVORKA_INPUT_SYMS

Maps input NAMES to the MTK symbolic variables they stand for, so
`_write_inputs!` can go from a positional vector to a `pmap` entry without
any call site naming `U_i` or `D_g` literally.
"""
const HOVORKA_INPUT_SYMS = Dict{Symbol,Any}(:U_i => U_i, :D_g => D_g)

"""
    _write_inputs!(p, model, u, d) -> p

Writes control and disturbance inputs into a parameter map, positionally per
`control_input_names(model)` / `disturbance_input_names(model)`.

This is the whole of what made `advance` single-channel: it used to be
`p[U_i] = u_actual; p[D_g] = d_g_rate` with both names written literally, so
the signature could only ever carry one of each. Driving it off the model's
own name lists means adding an input to the model is a registry edit rather
than an edit here.
"""
function _write_inputs!(p::AbstractDict, model::HovorkaModel,
                         u::AbstractVector{<:Real}, d::AbstractVector{<:Real})
    cn, dn = control_input_names(model), disturbance_input_names(model)
    length(u) == length(cn) || throw(DimensionMismatch(
        "got $(length(u)) control input(s) but the model has $(length(cn)): $cn"))
    length(d) == length(dn) || throw(DimensionMismatch(
        "got $(length(d)) disturbance input(s) but the model has $(length(dn)): $dn"))
    @inbounds for (i, s) in pairs(cn)
        p[HOVORKA_INPUT_SYMS[s]] = Float64(u[i])
    end
    @inbounds for (i, s) in pairs(dn)
        p[HOVORKA_INPUT_SYMS[s]] = Float64(d[i])
    end
    return p
end

const HOVORKA_STATE_SYMS = Dict{Symbol,Any}(
    :Q1 => Q1, :Q2 => Q2, :x1 => x1, :x2 => x2, :x3 => x3,
    :s1 => s1, :s2 => s2, :I_t => I_t, :G1 => G1, :G2 => G2,
)

"""
    state_scales(m::HovorkaModel)

Per-state physiological magnitudes, read from this model's `MODEL_REGISTRY`
entry so the symbolic and baked paths cannot disagree.

Previously this was a `HOVORKA_STATE_SCALES` constant here plus a
`hovorka_scaled_covariance(m::HovorkaModel, ...)` helper — which meant the
BAKED path, the main runtime track, had no way to get scaled covariances at
all. The registry is the single declaration; the generator emits it into the
artifact, and `state_scales` reaches it identically on either path. Use the
generic `scaled_covariance(model, fraction)` to build one.
"""
state_scales(m::HovorkaModel) = registry_model(:hovorka).state_scales


"""
    _hovorka_param_map(patient_params) -> Dict{Any,Float64}

Merges `HOVORKA_PARAM_DEFAULTS` with `patient_params` overrides, keyed by
the actual MTK symbolic variables (not plain symbols) for use in
`u0map`/`pmap` arguments to `remake`/`ODEProblem`.

`kb1`/`kb2`/`kb3` (activation rates, derived as `ka_i * S_I*`) are
DELIBERATELY ABSENT from the returned map. They are declared as
`@parameters kb1 = (ka1*S_IT)`, i.e. with an expression default, which
modern ModelingToolkit treats as a BINDING RELATION — a bound parameter,
whose value is determined solely by its binding and which therefore
cannot be assigned.

This previously set them explicitly, as a hedge against not being able to
verify whether MTK recomputes them when `ka1`/`S_IT` are overridden. That
hedge was itself the bug: MTK now raises

    AssertionError: Expected an `Initial` parameter to exist for variable
    `kb3` ... An initial condition was provided for a bound parameter.
    Bound parameters cannot be given initial conditions.

and in doing so answers the original question — bindings ARE resolved from
their relation, so an overridden `S_IT` propagates into `kb1` for free.
The propagation is verified in test/test_smoke.jl rather than assumed,
which is what the hedge was standing in for.
"""
function _hovorka_param_map(patient_params::NamedTuple)
    vals = copy(HOVORKA_PARAM_DEFAULTS)
    for (k, v) in pairs(patient_params)
        haskey(vals, k) || throw(ArgumentError(
            "unknown Hovorka parameter $k in patient_params — valid keys are $(keys(HOVORKA_PARAM_DEFAULTS))"))
        vals[k] = Float64(v)
    end
    # kb1/kb2/kb3 intentionally not set — bound parameters, see docstring.
    return Dict{Any,Float64}(HOVORKA_PARAM_SYMS[k] => v for (k, v) in vals)
end

"""
    _hovorka_u0_map(model, x) -> Dict{Any,Float64}

Maps a plain state Vector (ordered per `model.trace.post_simplify_states`)
into the symbolic `u0map` `remake`/`ODEProblem` expects.
"""
function _hovorka_u0_map(model::HovorkaModel, x::AbstractVector{<:Real})
    return Dict{Any,Float64}(
        HOVORKA_STATE_SYMS[model.trace.post_simplify_states[i]] => x[i]
        for i in eachindex(x)
    )
end

const _HOVORKA_TEMPLATE_PROBLEM = Ref{Any}(nothing)

function _hovorka_template_problem()
    if _HOVORKA_TEMPLATE_PROBLEM[] === nothing
        default_u0 = Dict{Any,Float64}(v => 0.0 for v in values(HOVORKA_STATE_SYMS))
        default_p = _hovorka_param_map(NamedTuple())
        default_p[U_i] = 0.0
        default_p[D_g] = 0.0
        # 3-arg form with a merged operating point. The 4-arg
        # ODEProblem(sys, u0, tspan, p) is deprecated in current MTK and
        # routes through a shim that was part of the kb3 failure path.
        _HOVORKA_TEMPLATE_PROBLEM[] =
            ODEProblem(HovorkaModel_sys, merge(default_u0, default_p), (0.0, 1.0))
    end
    return _HOVORKA_TEMPLATE_PROBLEM[]
end

# See observable_names' full docstring in InsulinGlucoseControl.jl.
# Default (no eliminated variables recoverable) falls back to state_names;
# HovorkaModel adds its eliminated-but-recoverable variables (currently G_t).
observable_names(m::AbstractModel) = state_names(m)
observable_names(m::HovorkaModel) = vcat(m.trace.post_simplify_states, collect(keys(m.trace.eliminated_defs)))

"""
    observable_value(model::HovorkaModel, sym, x) -> Float64

Resolves either a true state (direct vector lookup) or a recoverable
eliminated variable's current value. PRAGMATIC MVP SHORTCUT, not a
general symbolic-evaluation mechanism: only `:G_t` is special-cased
(`Q1/VG`) rather than generically evaluating `trace.eliminated_defs[sym]`
via Symbolics substitution — trades generality for something I could
reason about and get right without being able to run Julia to check a
generic symbolic-substitution path. Worth generalizing later if
Bergman/UVA-Padova introduce their own eliminated variables that need the
same treatment.
"""
# WIDENED from `x::Vector{Float64}` to `AbstractVector{<:Real}`. The narrow
# signature made a `@view` into a MethodError, which bit when metrics tried to
# derive an observable from each COLUMN of a trace's state matrix — the natural
# expression `observable_value(m, :G_t, @view x[:, k])` failed and had to
# materialize the column instead. Nothing in the body needs a concrete Vector,
# and accepting `<:Real` also lets ForwardDiff duals through, which matters if
# the MPC gradient is ever switched from finite differences to AD.
function observable_value(model::HovorkaModel, sym::Symbol, x::AbstractVector{<:Real})
    idx = findfirst(==(sym), model.trace.post_simplify_states)
    if idx !== nothing
        return x[idx]
    elseif sym === :G_t
        q1_idx = findfirst(==(:Q1), model.trace.post_simplify_states)
        q1_idx === nothing && error("G_t needs Q1, which is not in this model's true state vector")
        vg = get(model.patient_params, :VG, HOVORKA_PARAM_DEFAULTS[:VG])
        bw = get(model.patient_params, :BW, HOVORKA_PARAM_DEFAULTS[:BW])
        # Must match the `G_t ~ Q1/(VG*BW)` equation exactly — these are two
        # independent transcriptions of one relationship, and they silently
        # disagreed before. See the note beside that equation.
        return x[q1_idx] / (vg * bw)
    else
        throw(ArgumentError("cannot resolve observable $sym for HovorkaModel — not a true state and not " *
                             "one of the special-cased eliminated variables (currently only :G_t)"))
    end
end

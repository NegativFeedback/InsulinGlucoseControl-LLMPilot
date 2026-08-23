# src/dual_control/dual_controller.jl
#
# The probe budget and the lambda tradeoff:  tex/main.tex [TEX:probe-budget]
#
# Dual control as its OWN controller category (per instruction), distinct
# from the APID/NMPC/tube-MPC/sMPC family — it owns its own internal
# estimator and FIM tracker rather than participating in the external
# controller/estimator pairing.
# ── LITERATURE (canonical sources for the manual refactor) ───────────
#   [@heirungDual2017a]     dual adaptive MPC
#   [@bayardImplicit2010]   implicit dual control via particle filtering
#                           and forward dynamic programming
#   [@larssonApplicationoriented2016]  dual control with excitation,
#                           closed-loop, application-oriented criterion
#   [@peronContinuous2020]  continuous-time stochastic dual control
#   [@engellOptimal2023]    OED to safe system identification
#
# NOT YET IN refs.bib:
#   Filatov & Unbehauen, *Adaptive Dual Control* — the book-length
#   treatment of the field this contribution sits in. Zero author hits
#   in refs.bib currently; this is the most conspicuous single gap.
#   Freeman's AP dual-control work is likewise absent (the two `freeman`
#   hits are a different Freeman) and remains the closest prior art.

# A REJECTED DESIGN, recorded because the shape it rejects is the one most
# people reach for first. An earlier sketch had `DualController` OWN its
# estimator and FIM tracker:
#
#     struct DualController{E<:AbstractEstimator}
#         library::Vector{<:AbstractController}
#         internal_estimator::E
#         fim::FIMTracker
#     end
#
# The shipped type below COMPOSES with an externally supplied controller
# and estimator instead. Owning them would have made the dual controller
# incomparable with every other controller in the suite: the paired-vs-naive
# comparison, which is the whole experimental claim, needs both arms to run
# the same estimator. An owned estimator makes that comparison impossible to
# state, never mind measure.
#
# CONSEQUENCE OF COMPOSING, still true of the shipped type: the probe is
# re-selected each tick from (ŷ, t) and the selection carries no state, so
# `internal_state` in the unified contract is legitimately `Nothing` at the
# simulate() level:
#
#   step_control(c::DualController, ::Nothing, ::Any, x, x̂, y, ctx::TickContext)
#       -> (u, nothing)
#
# Canonical signature: see the TickContext docstring in
# InsulinGlucoseControl.jl. Selection body: minmax_selection.jl.

# ═════════════════════════════════════════════════════════════════════
# IMPLEMENTATION — WIRING TEST
# ═════════════════════════════════════════════════════════════════════
#
# `DualController` wraps a NOMINAL controller and adds a probe chosen by
# value-of-information selection (see minmax_selection.jl). Per tick:
#
#   1. ask the inner controller for the nominal action;
#   2. age every state by one tick;
#   3. score every (waveform, scale) option — reward = information value of
#      the states it is pretended to inform, cost = the design model's
#      predicted output deviation;
#   4. apply nominal + first sample of the winner, clamped to the actuator
#      box;
#   5. reset the age of the states the winner informed.
#
# WRAPPING RATHER THAN REPLACING. The header above says dual control "owns
# its own internal estimator and FIM tracker rather than participating in
# the external controller/estimator pairing". This implementation
# deliberately does the opposite — it composes with any `AbstractController`
# and uses the loop's existing estimator. That is a real divergence from the
# stated design, made because the wiring question worth answering first is
# "does a probe layer compose with what already exists?", and the answer is
# more useful if it does not require a parallel stack. Revisit when the
# probe needs estimator internals the loop does not expose (a posterior
# covariance, for instance) — at that point owning the estimator stops being
# optional.
#
# NOT IMPLEMENTED HERE, and each would change results rather than polish
# them: a FIM-based reward (see oed_fim.jl), minmax over model realisations,
# a probe that persists across ticks rather than being re-selected, and any
# guarantee that the chosen probe is persistently exciting.

"""
    DualController(inner, model, library, information_value; kwargs...)

Probing layer over a nominal controller.

- `inner`   any `AbstractController`; supplies the nominal action
- `model`   the DESIGN model used to predict probe cost. Must be
            design-capable — asserted, mirroring every estimator config.
- `library` a `WaveformLibrary`; must contain the passthrough element so
            "do not probe" is always available
- `information_value` per-state value scalars for the VoI reward

`lambda` trades information against output disruption. It is the one knob
that decides whether this behaves as a controller that occasionally probes
or a prober that occasionally controls, and it has no defensible default —
1.0 is a starting point, not a recommendation.
"""
struct DualController{C<:AbstractController,M<:AbstractModel} <: AbstractController
    inner::C
    model::M
    library::WaveformLibrary
    reward::AbstractProbeReward
    lambda::Float64
    u_max::Float64
    observable::Symbol
end

"""
    DualController(inner, model, library, reward; kwargs...)

`reward` is an `AbstractProbeReward` — `ValueOfInformationReward` (cheap,
a stand-in) or `FisherInformationReward` (the real measure, ~2 sensitivity
rollouts per option). An `InformationValue` is accepted directly and wrapped
as VoI, so every existing call site keeps working unchanged.
"""
DualController(inner::AbstractController, model::AbstractModel,
                library::WaveformLibrary, iv::InformationValue; kwargs...) =
    DualController(inner, model, library, ValueOfInformationReward(iv); kwargs...)

function DualController(inner::AbstractController, model::AbstractModel,
                         library::WaveformLibrary, reward::AbstractProbeReward;
                         lambda::Real = 1.0, u_max::Real = 100.0,
                         observable::Union{Symbol,Nothing} = nothing)
    is_design_capable(model) || throw(ArgumentError(
        "model $(typeof(model)) is not design-capable — a dual controller predicts probe " *
        "cost with it, the same requirement every estimator config asserts."))
    # `observable` defaults to `nothing` and is resolved from the MODEL,
    # not to a literal `:G_t`. See glucose_observable in
    # simulation/backbone.jl for why the Hovorka-only default was wrong.
    observable === nothing && (observable = glucose_observable(model))
    observable in observable_names(model) || throw(ArgumentError(
        "model $(typeof(model)) has no observable :$observable; it has $(observable_names(model))"))
    any(w -> w.label === PASSTHROUGH_LABEL, library.waveforms) || throw(ArgumentError(
        "library has no passthrough element, so the controller could not choose NOT to " *
        "probe. A dual controller that must always inject is not one — see " *
        "passthrough_waveform."))
    length(control_input_names(model)) == 1 || throw(ArgumentError(
        "DualController is single-channel; model has $(control_input_names(model))."))
    return DualController{typeof(inner),typeof(model)}(
        inner, model, library, reward, Float64(lambda), Float64(u_max), observable)
end

"""
    DualControlState(inner_state, n_states)

Inner controller's state, plus the AGE of each state's information and a
record of the last probe.

Age lives here rather than in the controller config for the same reason
every other component's memory does: it changes per tick. `last_*` fields
are carried so a trace can report which probe fired and why.
"""
struct DualControlState{S}
    inner::S
    age::Vector{Float64}
    budget::Float64
    total_commanded::Float64
    total_delivered::Float64
    last_label::Symbol
    last_scale::Int
    last_reward::Float64
    last_cost::Float64
end

DualControlState(inner, n_states::Int) =
    DualControlState(inner, zeros(n_states), 0.0, 0.0, 0.0, PASSTHROUGH_LABEL, 1, 0.0, 0.0)

"""
    step_control(c::DualController, state, estimator, x_true, x̂, y, ctx)

Nominal action, plus a probe paid for out of a TOTALIZED BUDGET.

## Why a budget, and not simply nominal + probe

Insulin actuation is ONE-DIRECTIONAL: `u >= 0`, and there is no way to
remove insulin already delivered. An additive probe therefore cannot be
zero-mean in effect, for two compounding reasons:

  1. RECTIFICATION — `clamp(u_nom + probe, 0, u_max)` destroys the negative
     half of any excursion that would go below zero, so what survives is
     biased upward. Measured: at `u_nom = 2` with amplitude 8 this alone
     added +1.12 to the mean.
  2. FIRST-SAMPLE-ONLY APPLICATION — selection re-runs every tick and
     applies `shape[1]`, receding-horizon style. But a waveform is zero-mean
     ACROSS ITS PROFILE, and `shape[1]` is positive for most of the library.
     Applying only the first sample discards every compensating negative
     sample, so probing adds insulin on essentially every probe tick. This
     was the dominant effect, and it is why an earlier version nearly
     doubled mean insulin (5.07 -> 9.44) with TIR unchanged.

Neither is fixed by choosing nicer waveforms. The fix is structural: the
probe may only REDISTRIBUTE insulin the nominal controller already asked
for, never add to it.

## The budget

`budget` accumulates unspent nominal insulin: every tick it gains
`u_nom * dt` worth of allowance and loses `u * dt` for what was actually
delivered. It is floored at zero and is the ONLY source of headroom above
nominal, which gives the invariant

    sum(u_delivered) * dt  <=  sum(u_nominal) * dt      (always)

So a probe can only push delivery ABOVE nominal after it has first banked by
delivering BELOW nominal. That is the physically honest statement for a
one-directional actuator: you probe by shaping WHEN insulin arrives, not by
adding more. It also makes probes intrinsically doublet-like without the
waveform library having to enforce it.

`budget` determines the SCALE: only scales whose first sample is affordable
this tick are offered to the selector, so the choice of amplitude is made
against what can actually be delivered rather than clamped afterwards.
"""
function step_control(c::DualController, state::DualControlState,
                       estimator::AbstractEstimator, x_true::Vector{Float64},
                       x̂::Vector{Float64}, y::SensorReading, ctx::TickContext)
    u_nom, inner_state = step_control(c.inner, state.inner, estimator, x_true, x̂, y, ctx)

    # Everything gets staler by one tick before selection, so a state
    # informed on this tick starts from zero rather than one.
    age = state.age .+ 1.0

    # HEADROOM above nominal is exactly the banked allowance, converted from
    # accumulated insulin to a rate over this interval.
    headroom = state.budget / ctx.dt
    u_cap = min(c.u_max, u_nom + headroom)

    w, scale, _, reward, cost = select_probe(
        c.model, c.library, c.reward, age, x̂, u_nom,
        ctx.d_forecast(ctx.t), ctx.t, ctx.dt;
        observable = c.observable, lambda = c.lambda, u_max = c.u_max,
        u_cap = u_cap)

    u = clamp(u_nom + probe_amplitude(c.library, w, scale, 1), 0.0, u_cap)

    # Bank what was withheld, spend what was drawn. Floored at zero so an
    # actuator clamp at u = 0 (nominal below zero is impossible, but u_cap
    # can bite) never manufactures allowance.
    budget = max(0.0, state.budget + (u_nom - u) * ctx.dt)

    names = state_names(c.model)
    for s in w.informs
        i = findfirst(==(s), names)
        i === nothing || (age[i] = 0.0)
    end

    return u, DualControlState(inner_state, age, budget,
                                state.total_commanded + u_nom * ctx.dt,
                                state.total_delivered + u * ctx.dt,
                                w.label, scale, reward, cost)
end

"""
    probe_summary(state::DualControlState) -> NamedTuple

What the last tick chose and why. Exposed because a dual-control trace is
uninterpretable without it: "glucose did X" says nothing unless you can also
say which probe was active and what it was scored on.
"""
probe_summary(s::DualControlState) =
    (label = s.last_label, scale = s.last_scale,
     reward = s.last_reward, cost = s.last_cost,
     max_age = isempty(s.age) ? 0.0 : maximum(s.age),
     budget = s.budget,
     total_commanded = s.total_commanded,
     total_delivered = s.total_delivered,
     # <= 0 always, by construction. Positive would mean the probe layer
     # manufactured insulin the controller never asked for.
     excess = s.total_delivered - s.total_commanded)

# src/simulation/trace.jl
#
# The shared data shape metrics/ and visualization/ both consume,
# regardless of whether the underlying data is real (OhioT1DM) or
# simulated (a `simulate()` run) — this is what lets both categories
# treat "compare real patient data against a simulated controller" as an
# ordinary case rather than something needing source-specific branches.
#
# PARTLY SETTLED. `model` was added deliberately (2026-08-02) so metrics can
# derive an observable from the true state matrix; the `u_*` dicts are keyed
# by ACTUATOR CHANNEL rather than a hardcoded :U_i, so they describe whatever
# channels a run actually had. Those two are decisions, not sketches.
#
# STILL PROVISIONAL: `y` currently holds exactly one series — whichever
# observable the controller tracked — because `simulate` records one. Nothing
# in the type prevents several, and multi-sensor runs will want them.
# `u_actual`/`u_reported` ARE consumed — `plot_control_input` iterates them
# per channel, so the channel-keyed shape is exercised end to end.
# `u_commanded` is NOT read anywhere, even though backbone.jl records it
# specifically so `u_commanded - u_actual` can expose saturation and
# integrator windup. That diagnostic exists in the data and has no consumer.

"""
    SimulationTrace

    t          :: Vector{Float64}
    y          :: Dict{Symbol,Vector{Float64}}                  — sensor readings over time
    x          :: Union{Matrix{Float64},Nothing}                 — true state over time; only
                                                                   available for SIMULATED data,
                                                                   never for real patient data
                                                                   (a real patient has no ground truth)
    x̂          :: Union{Matrix{Float64},Nothing}                 — estimator belief over time,
                                                                   if an estimator was used
    u_actual   :: Union{Dict{Symbol,Vector{Float64}},Nothing}
    u_reported :: Union{Dict{Symbol,Vector{Float64}},Nothing}
    label      :: String                                          — for comparison plots, e.g.
                                                                   "Patient 3 (real)" vs "APID sim"
    source     :: Symbol                                          — e.g. :ohiot1dm, :simulated
    model      :: Union{AbstractModel,Nothing}                    — the model that produced `x`,
                                                                   or `nothing` for real data
    P          :: Union{Vector{Matrix{Float64}},Nothing}          — estimator covariance per tick,
                                                                   or `nothing` if the estimator
                                                                   carries none (MHE, FIE) or the
                                                                   trace is real data

`model` is what lets a metric derive an observable from the raw state
matrix instead of only reading what a sensor happened to record. Without
it, `metrics(...; source = :x)` had to throw: `x` is a bare matrix of state
values, and turning a column into `G_t` needs the model that defines `G_t`.
It is `nothing` for real patient data, where there is no model and no `x`
either — so the two absences coincide and `source = :x` is correctly
unavailable for exactly the traces that have no ground truth.

Holding a model reference also means a trace is self-describing about which
observables it can produce (`observable_names(trace.model)`), which is what
lets metrics and plotting stop hardcoding `:G_t`.

Real patient data will generally have `x === nothing` (no ground truth
exists) but still populates `y`; simulated data can populate everything.
Metrics/plots that need `x` specifically (rather than `y`) should handle
`x === nothing` as a real, expected case, not an error condition.
"""
struct SimulationTrace
    t::Vector{Float64}
    y::Dict{Symbol,Vector{Float64}}
    x::Union{Matrix{Float64},Nothing}
    x̂::Union{Matrix{Float64},Nothing}
    u_commanded::Union{Dict{Symbol,Vector{Float64}},Nothing}
    u_actual::Union{Dict{Symbol,Vector{Float64}},Nothing}
    u_reported::Union{Dict{Symbol,Vector{Float64}},Nothing}
    label::String
    source::Symbol
    model::Union{AbstractModel,Nothing}
    P::Union{Vector{Matrix{Float64}},Nothing}
end

"""
    SimulationTrace(t, y, x, x̂, u_commanded, u_actual, u_reported, label, source)

Nine-argument form, leaving `model = nothing`. Kept so real-data traces —
which genuinely have no model — read naturally, and so the field could be
added without touching every construction site at once.
"""
SimulationTrace(t, y, x, x̂, u_commanded, u_actual, u_reported, label, source) =
    SimulationTrace(t, y, x, x̂, u_commanded, u_actual, u_reported, label, source,
                     nothing, nothing)

"""
    SimulationTrace(t, y, x, x̂, u_commanded, u_actual, u_reported, label, source, model)

Ten-argument form, leaving `P = nothing`.

EVERY EXISTING CALL SITE KEEPS WORKING. The covariance series was added
without changing the shape anyone already constructs: an estimator that
carries no covariance (MHE, FIE) yields `nothing`, and so does a
hand-built or real-data trace. Metrics that need `P` say so rather than
assuming it is there — see `estimator_report`.
"""
SimulationTrace(t, y, x, x̂, u_commanded, u_actual, u_reported, label, source, model) =
    SimulationTrace(t, y, x, x̂, u_commanded, u_actual, u_reported, label, source,
                     model, nothing)

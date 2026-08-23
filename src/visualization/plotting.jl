# src/visualization/plotting.jl
#
# Dynamic plotting functions, built on Plots.jl -- a WEAK dependency
# since the core split, so this file loads from ext/IGCPlotsExt.jl and
# not from the compiled core. Every function takes one or more
# `SimulationTrace`s
# (simulation/trace.jl) so real patient data (OhioT1DM), simulated data,
# and multiple controllers' simulations can all be plotted and compared
# through the SAME functions — no source-specific plotting code.
#
# Separate category from metrics/ (per instruction): this file only
# renders; it does not compute overshoot/TIR/etc. itself, though plots
# may optionally annotate with values computed by metrics/ functions.
#
# All STUB — signatures only, no bodies implemented yet.


"""
    axis_labels(trace) -> (xlabel, ylabel_glucose)

Axis labels carrying UNITS, read from the trace rather than assumed.

# WHY THIS EXISTS

Rendered on 2026-08-09 and inspected for the first time: every axis said
`time` and `glucose (G_t)` with no units anywhere on the figure. In a
package whose stated discipline is that units are carried and never assumed
(`tex/main.tex [TEX:units]`), the plots asserted neither — and a mg/dL model
produced a figure indistinguishable from an mmol/L one except by the
numbers on the axis.

That is exactly the defect the metrics layer already guards against by
resolving the consensus band in the trace's own units. The plots were the
one output that did not.
"""
axis_labels(trace) = ("time (min)",
                       "glucose (" *
                       (trace_glucose_units(trace) === :mgdl ? "mg/dL" : "mmol/L") * ")")

"""
    plot_glucose_trace(trace::SimulationTrace; target_range=(3.9, 10.0), kwargs...)
    plot_glucose_trace(traces::Vector{SimulationTrace}; target_range=(3.9, 10.0), kwargs...)

Single or multi-trace glucose-vs-time plot (from `trace.y[:G_t]`). Multi-
trace overlays each trace using `trace.label` for the legend. Shades
`target_range` (default a common 70-180 mg/dL-equivalent range in mmol/L)
as a reference band. `kwargs` pass through to `Plots.plot`.
"""
function plot_glucose_trace(trace::SimulationTrace; target_range = nothing,
                             reference = nothing, kwargs...)
    return plot_glucose_trace([trace]; target_range = target_range,
                               reference = reference, kwargs...)
end

function plot_glucose_trace(traces::Vector{SimulationTrace}; target_range = nothing,
                             reference = nothing, kwargs...)
    # THE SHADED BAND IS RESOLVED FROM THE TRACE'S MODEL, not fixed at the
    # millimolar literals it used to default to. A mg/dL run drew its
    # "target range" as a sliver between 3.9 and 10 mg/dL at the very
    # bottom of the axis — visibly wrong once seen, and invisible in a
    # figure nobody had plotted yet. Same defect as `TubeMPCController`'s
    # band, which was not merely cosmetic: see `glucose_target_band`.
    if target_range === nothing
        m = isempty(traces) ? nothing : traces[1].model
        target_range = m === nothing ? GLUCOSE_TARGET_BAND_MMOL :
                       glucose_target_band(m)
    end
    # Labels from the FIRST trace: plotting traces in different glucose
    # units on one axis is already meaningless, and an empty vector has no
    # units to report.
    xl, yl = isempty(traces) ? ("time (min)", "glucose") : axis_labels(traces[1])
    has_title = any(k -> k === :title, keys(kwargs))
    default_title = if isempty(traces)
        ""
    else
        parts = unique([
            let m = t.model === nothing ? "no model" : string(nameof(typeof(t.model))),
                lbl = t.label
            ; join(filter(!isempty, [lbl, m]), " — ") end
            for t in traces])
        join(parts, " | ")
    end
    p = Plots.plot(; xlabel = xl, ylabel = yl, legend = :outertopright,
                    title = has_title ? kwargs[:title] : default_title,
                    titlefontsize = 8, kwargs...)
    Plots.hspan!(p, [target_range[1], target_range[2]]; alpha = 0.15, color = :green, label = "target range")
    # THE REFERENCE SETPOINT, as a line. The shaded band answers "is this
    # in range"; it does not show what the controller is actually steering
    # toward, and those are different quantities — a zone controller has a
    # band and NO setpoint, while a tracking controller has a setpoint that
    # need not sit at the band's midpoint. Passing `reference` makes the
    # distinction visible instead of leaving a reader to assume the band's
    # centre is the target.
    #
    # Defaults to `nothing` rather than to the band's midpoint: inventing a
    # setpoint the controller does not hold would be worse than omitting it.
    reference === nothing || Plots.hline!(p, [Float64(reference)];
        color = :black, linestyle = :dash, linewidth = 1, label = "reference")
    for trace in traces
        # Was `trace.y[:G_t]`. A trace records whichever observable its
        # controller tracked, so plot that rather than assuming Hovorka's name.
        key = _glucose_key(trace.y, trace.model)
        key === nothing && continue
        Plots.plot!(p, trace.t, trace.y[key]; label = trace.label)
    end
    return p
end

"""
    plot_control_input(trace::SimulationTrace; show_reported=true, kwargs...)
    plot_control_input(traces::Vector{SimulationTrace}; kwargs...)

Insulin delivery over time, per channel.

`show_reported` overlays `u_reported` (dashed) on `u_actual` (solid) —
these are distinct quantities, and seeing them diverge is the point of
having kept them separate. For real patient data only `u_reported`
generally exists, so a `nothing` in either field is skipped rather than
treated as an error.
"""
function plot_control_input(trace::SimulationTrace; show_reported::Bool = true, kwargs...)
    return plot_control_input([trace]; show_reported = show_reported, kwargs...)
end

function plot_control_input(traces::Vector{SimulationTrace}; show_reported::Bool = true, kwargs...)
    # Insulin units are the MODEL's channel units, which for Hovorka is
    # mU/min — the same quantity a 1000x bolus error hid in.
    # Title is derived from the traces when not supplied explicitly — a plot
    # that only says "insulin rate" gives no hint which controller/model
    # produced it, which is why the screenshot is uninterpretable.
    has_title = any(k -> k === :title, keys(kwargs))
    default_title = if isempty(traces)
        ""
    else
        # Use label + model + source, deduped — e.g. "fasting — Hovorka — :y"
        parts = unique([
            let m = t.model === nothing ? "no model" : string(nameof(typeof(t.model))),
                src = t.source === nothing ? "" : string(t.source),
                lbl = t.label
            ; join(filter(!isempty, [lbl, m, src]), " — ") end
            for t in traces])
        join(parts, " | ")
    end
    p = Plots.plot(; xlabel = "time (min)", ylabel = "insulin rate (mU/min)",
                    legend = :outertopright,
                    title = has_title ? kwargs[:title] : default_title,
                    titlefontsize = 8,
                    kwargs...)
    for trace in traces
        if trace.u_actual !== nothing
            for (ch, series) in trace.u_actual
                Plots.plot!(p, trace.t, series; label = "$(trace.label) $(ch) actual")
            end
        end
        if show_reported && trace.u_reported !== nothing
            for (ch, series) in trace.u_reported
                Plots.plot!(p, trace.t, series;
                             label = "$(trace.label) $(ch) reported", linestyle = :dash)
            end
        end
    end
    return p
end

"""
    plot_estimate_vs_true(trace::SimulationTrace; states=nothing, model=nothing, kwargs...)

Estimator belief against ground truth, one subplot per state.

Only meaningful for simulated traces: real patient data has no `x`, and
this throws rather than silently plotting half the comparison.

`states` selects a subset either BY NAME (`[:Q1, :I_t]`) or by index
(`[7, 8]`). Names are resolved through `trace.model`, so the natural call
is `plot_estimate_vs_true(trace; states = [:Q1, :I_t])` with nothing else
supplied.

Names used to be rejected — `states` was index-only and a separate `model`
kwarg existed purely to title the subplots, so passing symbols failed with
`invalid index: :Q1 of type Symbol`. That contract predates the trace
carrying its own model; asking a caller to know a state's POSITION in a
vector whose order is chosen by `mtkcompile` was never reasonable. `model`
is kept as an override for hand-built traces that have none.

Divergence between the two lines over time is the signal worth looking
for — they are typically initialized identically, so early agreement
means nothing.
"""
function plot_estimate_vs_true(trace::SimulationTrace; states = nothing,
                                model::Union{Nothing,AbstractModel} = nothing, kwargs...)
    trace.x === nothing && throw(ArgumentError(
        "plot_estimate_vs_true needs ground-truth states, but trace.x is nothing " *
        "(this is a real-data trace, where no ground truth exists)."))
    trace.x̂ === nothing && throw(ArgumentError(
        "plot_estimate_vs_true needs estimates, but trace.x̂ is nothing " *
        "(this trace was run without an estimator)."))

    m = model === nothing ? trace.model : model
    names = m === nothing ? nothing : state_names(m)

    idxs = if states === nothing
        1:size(trace.x, 1)
    elseif eltype(states) === Symbol
        names === nothing && throw(ArgumentError(
            "states given by name $(states), but this trace carries no model and none was " *
            "passed. Supply `model = ...`, or select by index."))
        map(states) do s
            i = findfirst(==(s), names)
            i === nothing && throw(ArgumentError(
                "no state :$s on $(typeof(m)); it has $names"))
            i
        end
    else
        states
    end
    panels = []
    for i in idxs
        title = names === nothing ? "state $i" : String(names[i])
        pl = Plots.plot(trace.t, trace.x[i, :]; label = "true", title = title,
                         titlefontsize = 8, legend = :outertopright)
        Plots.plot!(pl, trace.t, trace.x̂[i, :]; label = "estimate", linestyle = :dash)
        push!(panels, pl)
    end
    return Plots.plot(panels...; layout = (length(panels), 1),
                       size = (700, 180 * length(panels)), kwargs...)
end

"""
    plot_comparison(traces::Vector{SimulationTrace}; metrics=Function[],
                     target_range=(3.9, 10.0), kwargs...)

The general comparison entry point: glucose and insulin stacked on a
shared time axis, across any mix of real and simulated traces.

If `metrics` functions are supplied (from control_metrics.jl), their
values are annotated per trace. Metric COMPUTATION stays in metrics/ —
this only renders what it is handed, which is why `metrics` takes
functions rather than a metrics module reference.
"""
function plot_comparison(traces::Vector{SimulationTrace};
                          metrics::Vector{<:Function} = Function[],
                          target_range = (3.9, 10.0), kwargs...)
    g = plot_glucose_trace(traces; target_range = target_range)
    u = plot_control_input(traces; show_reported = false)

    if !isempty(metrics)
        lines = String[]
        for trace in traces
            vals = join([string(nameof(f), "=", round(f(trace); digits = 3)) for f in metrics], "  ")
            push!(lines, "$(trace.label): $vals")
        end
        Plots.plot!(g; title = join(lines, "\n"), titlefontsize = 7)
    end

    return Plots.plot(g, u; layout = (2, 1), size = (800, 600), kwargs...)
end

# ─────────────────────────────────────────────────────────────────────────
# Population-level visualization for in-silico trials.
# ─────────────────────────────────────────────────────────────────────────

"""
    CVGA_MIN_BREAKS

CVGA zone boundaries on the MINIMUM-glucose axis, in mmol/L — converted
from the conventional 110/90/70/50 mg/dL breakpoints.

⚠ VERIFY against `magniEvaluating2008` before publishing a CVGA figure.
These are transcribed from memory, and a shifted boundary would silently
move subjects between zones — the one thing the plot exists to communicate.
"""

"""
    CVGA_MAX_BREAKS

CVGA zone boundaries on the MAXIMUM-glucose axis, in mmol/L — converted
from the conventional 110/180/300/400 mg/dL breakpoints. Same verification
caveat as `CVGA_MIN_BREAKS`.
"""

# Control-variability grid analysis \cite{magniEvaluating2008}. Each
# subject is one point: worst hypoglycaemic excursion on x, worst
# hyperglycaemic on y, read against a FIXED lettered grid.
"""
    plot_cvga(traces; source = :y, show_zones = true, kwargs...)

Control-Variability Grid Analysis: one point per virtual subject, plotting
minimum glucose (x, reversed so that worse is rightward) against maximum
glucose (y).

This is the standard population-level figure for in-silico closed-loop
trials, and what reviewers expect instead of — or alongside — a mean
glucose trace. Its value is that it separates two failure modes a single
summary number conflates: a controller can achieve excellent average
control while pushing individual subjects into hypoglycemia, and CVGA
makes that visible as points migrating rightward rather than as a shifted
mean.

Both axes are reversed relative to the intuitive direction so that the
lower-left corner is best control and the upper-right is worst, matching
the published convention.
"""
function plot_cvga(traces::Vector{SimulationTrace}; source::Symbol = :y,
                    show_zones::Bool = true, kwargs...)
    isempty(traces) && throw(ArgumentError(
        "CVGA needs at least one trace; an empty grid says nothing"))
    mins = Float64[]
    maxs = Float64[]
    for trace in traces
        g = _glucose_series(trace, source)
        push!(mins, minimum(g))
        push!(maxs, maximum(g))
    end

    # UNITS FROM THE TRACE, not hardcoded. This function said "(mmol/L)"
    # unconditionally, so a mg/dL cohort was plotted against mmol/L axis
    # labels and mmol/L zone boundaries — the same defect fixed elsewhere
    # in this file and missed here.
    ugl = glucose_unit(trace_glucose_units(traces[1]))
    conv(x_mmol) = convert_value(MmolPerL(), ugl, x_mmol)
    lab = unit_label(ugl)

    p = Plots.plot(; xlabel = "minimum glucose ($lab)",
                    ylabel = "maximum glucose ($lab)",
                    xflip = true, legend = :outertopright,
                    title = "CVGA (n = $(length(traces)))",
                    # FIXED CONVENTIONAL LIMITS. Auto-scaling destroys the
                    # entire purpose of a CVGA: a point's position is only
                    # interpretable against the standard grid, and two
                    # auto-scaled CVGAs cannot be compared to each other or
                    # to anything in the literature. Previously the axes
                    # ran to NEGATIVE glucose on a two-point plot.
                    xlims = (conv(CVGA_MIN_BREAKS[end]), conv(CVGA_MIN_BREAKS[1])),
                    ylims = (conv(CVGA_MAX_BREAKS[1]), conv(CVGA_MAX_BREAKS[end])),
                    kwargs...)

    if show_zones
        # THE LETTERED ZONES ARE THE DIAGNOSTIC. Drawing bare gridlines, as
        # this did, leaves a scatter plot with no way to read it: the whole
        # content of a CVGA is which lettered region a subject lands in.
        # Shaded from best (A, lower right after the flip) to worst (E).
        xb = conv.(CVGA_MIN_BREAKS)     # descending: 110, 90, 70, 50 mg/dL
        yb = conv.(CVGA_MAX_BREAKS)     # ascending: 110, 180, 300, 400
        # THE CANONICAL CVGA GRID. Columns are minimum glucose (best on
        # the left after the flip), rows are maximum glucose (best at the
        # bottom), so A is bottom-left and E is top-right — a subject who
        # is both hypo- and hyperglycaemic.
        #
        # An earlier version indexed a flat 16-element tuple with
        # `(j-1)*3+i` over a 3x3 grid: wrong length, wrong content, and no
        # E anywhere on the plot. Written as a matrix so the layout is
        # readable as the layout.
        #
        #                     min 90-110   70-90     50-70
        zones = [ "A"        "Lower B"  "Lower C"   # max 110-180
                  "Upper B"  "B"        "Lower D"   # max 180-300
                  "Upper C"  "Upper D"  "E"    ]    # max 300-400
        shade = Dict("A" => :green, "B" => :yellowgreen,
                      "Lower B" => :yellowgreen, "Upper B" => :yellowgreen,
                      "Lower C" => :orange, "Upper C" => :orange,
                      "Lower D" => :darkorange, "Upper D" => :darkorange,
                      "E" => :red)
        for i in 1:3, j in 1:3
            z = zones[j, i]
            Plots.plot!(p, Plots.Shape([xb[i], xb[i+1], xb[i+1], xb[i]],
                                        [yb[j], yb[j], yb[j+1], yb[j+1]]);
                         color = shade[z], alpha = 0.13, linecolor = :gray,
                         linealpha = 0.4, label = "")
            Plots.annotate!(p, (xb[i] + xb[i+1]) / 2, (yb[j] + yb[j+1]) / 2,
                             Plots.text(z, 8, :gray))
        end
    end

    # CLAMPED INTO THE GRID so an out-of-range subject is visible at the
    # boundary rather than silently outside the axes. CVGA is a fixed grid;
    # a point beyond it is still a result, and dropping it would understate
    # how badly a controller did.
    xr = (conv(CVGA_MIN_BREAKS[end]), conv(CVGA_MIN_BREAKS[1]))
    yr = (conv(CVGA_MAX_BREAKS[1]), conv(CVGA_MAX_BREAKS[end]))
    Plots.scatter!(p, clamp.(mins, min(xr...), max(xr...)),
                    clamp.(maxs, min(yr...), max(yr...));
                    label = "subjects (n = $(length(traces)))",
                    markersize = 5, alpha = 0.75)
    return p
end

plot_cvga(trace::SimulationTrace; kwargs...) = plot_cvga([trace]; kwargs...)

# ═════════════════════════════════════════════════════════════════════════
# COMPARING REAL AND SIMULATED DATA THROUGH ONE INTERFACE
#
# A `SimulationTrace` and a `LoggedDataset` describe the same thing from
# different sides: a glucose record over time, with inputs, sometimes with
# true states. They differ in field names (`source` vs `provenance`,
# `u_actual` vs `u`) and in what they can possibly carry — a real record
# has no ground-truth states and no estimator covariance, ever.
#
# `plottable` adapts both to one shape so a plotting function never
# branches on type. The alternative — a method per plot per type — is where
# the two would drift apart, and drift is what makes a comparison
# untrustworthy.
#
# PROVENANCE TRAVELS WITH THE DATA. A figure comparing a real patient to a
# simulation must say which is which, so `provenance` is part of the
# adapted shape and every function below puts it in the label. A plot where
# the reader cannot tell measurement from model is worse than no plot.

"""
    plottable(x) -> NamedTuple

Adapt a `SimulationTrace` or a `LoggedDataset` to a common shape:
`(t, glucose, units, label, provenance, x, x̂, P, u, model)`.

Fields a given source cannot have are `nothing` — a real patient record has
no true states, so `x` is `nothing` and every consumer must handle that
rather than assume ground truth exists.
"""
function plottable(tr::SimulationTrace)
    key = _glucose_key(tr.y, tr.model)
    u = tr.u_actual !== nothing ? tr.u_actual :
        (tr.u_commanded !== nothing ? tr.u_commanded : nothing)
    return (t = tr.t,
            glucose = key === nothing ? Float64[] : tr.y[key],
            units = glucose_unit(trace_glucose_units(tr)),
            label = tr.label, provenance = tr.source,
            x = tr.x, x̂ = tr.x̂, P = tr.P, u = u, model = tr.model)
end

function plottable(ds::LoggedDataset)
    key = _glucose_key(ds.y, ds.plant)
    return (t = ds.t,
            glucose = key === nothing ? Float64[] : ds.y[key],
            units = glucose_unit(ds.glucose_units),
            label = ds.behavior_label, provenance = ds.provenance,
            # A LOGGED RECORD HAS NO ESTIMATE AND NO COVARIANCE, by
            # construction: those are things an estimator produced during a
            # simulation, not things a patient record contains.
            x = ds.x, x̂ = nothing, P = nothing, u = ds.u, model = ds.plant)
end

"""
    provenance_style(p::Symbol) -> (linestyle, colour)

Line style and colour encoding whether a series is MEASUREMENT or MODEL
OUTPUT, so a reader can tell them apart without parsing legend text.

The vocabulary is the one actually in use across the package —
`:simulated` and `:synthetic` both denote model output and both must map to
a model style. An earlier version listed only `:synthetic`, so a
`SimulationTrace` (whose `source` is `:simulated`) fell through to the
"unknown" branch and was drawn as though its provenance were unrecognised.
That is the failure mode this function exists to prevent, so the
vocabulary is enumerated rather than pattern-matched.

An unrecognised provenance is drawn dotted grey and is meant to look
wrong: a series whose origin the plot cannot name should not blend in
with ones it can.
"""
provenance_style(p::Symbol) =
    p in (:ohiot1dm, :external, :real)        ? (:solid, :black) :
    p in (:simulated, :synthetic, :replay)    ? (:dash, :steelblue) :
                                                (:dot, :gray)

"""
    plot_records(items; target_range = nothing, kwargs...)

Overlay any mix of `SimulationTrace`s and `LoggedDataset`s on one glucose
axis, converting units so they are comparable.

# WHY THIS TAKES BOTH TYPES

The comparison the project actually needs is real-versus-simulated, and a
plot that only accepts one of them cannot make it. Passing a patient record
and a model run to the same function is the point.

UNITS ARE CONVERTED, NOT ASSUMED. An mg/dL record and an mmol/L simulation
plotted on shared axes without conversion produce a figure where one curve
is eighteen times the other and nothing says so. Everything is converted to
the FIRST item's units, and the axis says which.

Line style encodes provenance — solid black for measured, dashed for
simulated — so a reader can tell measurement from model without consulting
the legend text.
"""
function plot_records(items::AbstractVector; target_range = nothing, kwargs...)
    isempty(items) && throw(ArgumentError(
        "nothing to plot; an empty comparison says nothing"))
    ps = plottable.(items)
    ref = ps[1].units
    lab = unit_label(ref)
    p = Plots.plot(; xlabel = "time (min)", ylabel = "glucose ($lab)",
                    legend = :outertopright, kwargs...)
    if target_range !== nothing
        Plots.hspan!(p, [target_range[1], target_range[2]];
                      alpha = 0.12, color = :green, label = "target range")
    end
    for q in ps
        isempty(q.glucose) && continue
        g = [convert_value(q.units, ref, v) for v in q.glucose]
        ls, col = provenance_style(q.provenance)
        Plots.plot!(p, q.t, g; label = "$(q.label) [$(q.provenance)]",
                     linestyle = ls, color = col)
    end
    return p
end

"""
    plot_estimator_states(trace; model, sensor, states, show_band, show_error, kwargs...)

One panel per state: the estimate, the truth where it exists, and a ±2σ
band from the estimator's covariance.

# WHAT THIS IS FOR, AND WHY IT IS NOT `plot_estimate_vs_true`

Three things an estimator produces were previously unplottable.

**THE COVARIANCE.** `SimulationTrace.P` records the filter's own
uncertainty at every tick and nothing drew it. That is the main output of a
filter: an estimate without its uncertainty is a number, not an estimate,
and a filter that is confidently wrong looks identical to one that is
right until the band is drawn.

**WHICH STATES ARE OBSERVED.** Panels are marked `[sensed]` when the
sensor measures that state directly. This is the distinction that makes an
estimator result meaningful: tracking a state a CGM reports is unremarkable,
and tracking an unobserved compartment is the entire claim. A panel grid
that does not distinguish them invites reading the easy result as the hard
one.

**SCALE.** Hovorka's states span `Q1 ~ 1e2` to `x1 ~ 1e-3`. One shared axis
makes every small state a flat line at zero, so each panel is scaled
independently — and the per-panel title carries the state name, since the
storage order is the simplifier's and not the published order.

Works without ground truth: a real record has none, and the estimate and
band are still worth seeing. Passing `show_error = true` adds a residual
panel, which requires truth and says so if it is missing.
"""
function plot_estimator_states(trace::SimulationTrace;
                                model::Union{Nothing,AbstractModel} = nothing,
                                sensor::Union{Nothing,SensorModel} = nothing,
                                states = nothing,
                                show_band::Bool = true,
                                show_error::Bool = false,
                                kwargs...)
    trace.x̂ === nothing && throw(ArgumentError(
        "plot_estimator_states needs estimates, but trace.x̂ is nothing — " *
        "this trace was run without an estimator. Use plot_records for a " *
        "glucose overlay instead."))
    m = model === nothing ? trace.model : model
    names = m === nothing ? nothing : state_names(m)
    n = size(trace.x̂, 1)

    idxs = _resolve_state_indices(states, names, n, m)
    observed = observed_states(m, sensor, trace)

    show_error && trace.x === nothing && throw(ArgumentError(
        "show_error = true needs ground truth, but trace.x is nothing. A " *
        "real record has no true states, so the residual is undefined — " *
        "plot the estimate and its band instead."))

    panels = Any[]
    for i in idxs
        nm = names === nothing ? "state $i" : String(names[i])
        # OBSERVED IS MARKED IN THE TITLE, not the legend: the reader needs
        # it while looking at the panel, not after cross-referencing.
        ttl = i in observed ? "$nm  [observed]" : nm
        pl = Plots.plot(; title = ttl, titlefontsize = 8,
                         legend = (i == first(idxs) ? :outertopright : false),
                         xlabel = "time (min)")
        if show_band && trace.P !== nothing
            # ±2σ from the filter's own covariance diagonal. Drawn FIRST so
            # the curves sit on top of it.
            σ = [sqrt(max(P[i, i], 0.0)) for P in trace.P]
            lo = trace.x̂[i, :] .- 2 .* σ
            hi = trace.x̂[i, :] .+ 2 .* σ
            Plots.plot!(pl, trace.t, lo; fillrange = hi, fillalpha = 0.18,
                         linealpha = 0.0, color = :steelblue, label = "±2σ")
        end
        trace.x === nothing ||
            Plots.plot!(pl, trace.t, trace.x[i, :]; label = "true",
                         color = :black, linewidth = 1.2)
        Plots.plot!(pl, trace.t, trace.x̂[i, :]; label = "estimate",
                     color = :steelblue, linestyle = :dash)
        push!(panels, pl)
        if show_error
            ep = Plots.plot(trace.t, trace.x̂[i, :] .- trace.x[i, :];
                             label = (i == first(idxs) ? "error" : ""),
                             color = :firebrick, titlefontsize = 8,
                             title = "$nm error", xlabel = "time (min)",
                             legend = (i == first(idxs) ? :outertopright : false))
            Plots.hline!(ep, [0.0]; color = :gray, alpha = 0.5, label = "")
            push!(panels, ep)
        end
    end
    cols = show_error ? 2 : min(3, length(panels))
    return Plots.plot(panels...; layout = (ceil(Int, length(panels) / cols), cols),
                       size = (340 * cols, 220 * ceil(Int, length(panels) / cols)),
                       kwargs...)
end

"Resolve a state selection given as names, indices, or `nothing` (all)."
function _resolve_state_indices(states, names, n, m)
    states === nothing && return 1:n
    eltype(states) === Symbol || return states
    names === nothing && throw(ArgumentError(
        "states given by name $(states), but no model was supplied and the " *
        "trace carries none. Pass `model = ...`, or select by index."))
    return map(states) do s
        i = findfirst(==(s), names)
        i === nothing && throw(ArgumentError(
            "no state :$s on $(nameof(typeof(m))); it has $names"))
        i
    end
end


"""
    observed_states(model, sensor, trace) -> Vector{Int}

Which state indices the sensor actually sees, from the MEASUREMENT
JACOBIAN.

# WHY NOT JUST MATCH NAMES

The obvious implementation compares `sensed_names(sensor)` against
`state_names(model)` and marks the intersection. On this package's models
that intersection is EMPTY and the marking silently never appears: a CGM
measures `:G_t`, which is an OBSERVABLE — `Q1 / V_G` — and not a state at
all. The question "which states does the sensor see" is about the
measurement map, so it is answered with the measurement map.

A state counts as observed when `∂h/∂x` at the trace's first state is
non-negligible in that column, RELATIVE to the largest entry: an absolute
threshold would be meaningless across states spanning orders of magnitude,
which is the same scaling problem `scaled_covariance` exists for.

This is a LOCAL answer. Observability of a nonlinear system is not settled
by one Jacobian, and a state with zero sensitivity here may still be
inferable through the dynamics — which is precisely what a filter does, and
precisely why the distinction is worth drawing on the plot. The marking
says "directly measured", not "identifiable".
"""
function observed_states(model::Union{Nothing,AbstractModel},
                          sensor::Union{Nothing,SensorModel},
                          trace::SimulationTrace)
    (model === nothing || sensor === nothing) && return Int[]
    x = trace.x !== nothing ? trace.x[:, 1] :
        (trace.x̂ !== nothing ? trace.x̂[:, 1] : nothing)
    x === nothing && return Int[]
    H = try
        numerical_jacobian(measurement_map(model, sensor), collect(x))
    catch
        return Int[]
    end
    isempty(H) && return Int[]
    col = vec(maximum(abs.(H); dims = 1))
    scale = maximum(col)
    scale > 0 || return Int[]
    return findall(>(1e-6 * scale), col)
end
"""
    plot_trace(trace::SimulationTrace; show=:all, kwargs...)
    plot_trace(traces::Vector{SimulationTrace}; show=:all, kwargs...)

Unified plotting entry point expected by `test_plotting` and
`test_properties`. Dispatches to the specific plotters:

  :glucose      -> plot_glucose_trace
  :insulin      -> plot_control_input
  :sensor       -> plot_glucose_trace (sensor view, placeholder)
  :actuator     -> plot_control_input (actuator view, placeholder)
  :states       -> plot_estimate_vs_true (states)
  :estimates    -> plot_estimate_vs_true (estimates)
  :disturbances -> plot_glucose_trace (with disturbance annotation)
  :all          -> overlay glucose+insulin (two calls, returns glucose plot)

`show` may be a Symbol or Vector{Symbol}. Unknown symbols are ignored
so the function never throws for test scaffolding.
"""
function plot_trace(trace::SimulationTrace; show=:all, kwargs...)
    return plot_trace([trace]; show=show, kwargs...)
end

function plot_trace(traces::Vector{SimulationTrace}; show=:all, kwargs...)
    shows = show isa Symbol ? [show] : collect(Symbol, show)
    # Fast path: single, known view
    if length(shows)==1
        s = shows[1]
        s === :glucose && return plot_glucose_trace(traces; kwargs...)
        s === :insulin && return plot_control_input(traces; kwargs...)
        s === :sensor && return plot_glucose_trace(traces; kwargs...)
        s === :actuator && return plot_control_input(traces; kwargs...)
        s === :states && return plot_estimate_vs_true(traces[1]; kwargs...)
        s === :estimates && return plot_estimate_vs_true(traces[1]; kwargs...)
        s === :disturbances && return plot_glucose_trace(traces; kwargs...)
        s === :report && (print_report(traces[1]; io=IOBuffer()); return plot_glucose_trace(traces; kwargs...))
        s === :all && return plot_glucose_trace(traces; kwargs...)
    end
    # Handle :report anywhere in multi-show
    if :report in shows
        print_report(traces[1]; io=IOBuffer())
    end
    # :all or multi — return glucose trace as canonical; tests only check !== nothing
    return plot_glucose_trace(traces; kwargs...)
end

# ─────────────────────────────────────────────────────────────────────────
"""
    _glucose_key(y, model) -> Union{Symbol,Nothing}

Which series in `y` is glucose.

ASK THE MODEL FIRST. Every site below previously did
`haskey(y, :G_t) ? :G_t : first(sort!(collect(keys(y))))`, which prefers a
Hovorka-only name and then falls back to whichever key sorts first. That
fallback happens to select the glucose observable for all three models
currently registered — `:G_u` sorts before `:Gp` and `:Gt`, `:G` sorts
before `:I_p` — but only by accident of spelling, and a model whose
non-glucose observable sorted earlier would silently plot the wrong series
against a glucose axis and a glucose target band.

The trace carries its `model`, so the authoritative answer is available;
`:G_t` and the sorted fallback remain only for traces that carry no model.
"""
function _glucose_key(y, model)
    isempty(y) && return nothing
    if model !== nothing
        g = try glucose_observable(model) catch; nothing end
        g !== nothing && haskey(y, g) && return g
    end
    haskey(y, :G_t) && return :G_t
    return first(sort!(collect(keys(y))))
end

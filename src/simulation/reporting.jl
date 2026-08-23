# src/simulation/reporting.jl
#
# Bundles a run's metrics and plots into one artifact.
#
# Deliberately a THIN layer over metrics/ and visualization/ rather than a
# merge of them: both remain independently usable, and this only arranges
# what they already produce. Several published toolkits ship per-run
# reports out of the box, and the absence of one is the main reason
# reviewing a batch currently means calling half a dozen functions by hand.

"""
    report_markdown(trace; source = :y, title = trace.label) -> String

A Markdown summary of one run: the consensus metric table plus the
Kovatchev risk indices.

Markdown rather than HTML or PDF because it drops straight into a
Documenter page, a GitHub comment, or a thesis appendix without a
rendering dependency.
"""
function report_markdown(trace::SimulationTrace; source::Symbol = :y,
                          title::AbstractString = trace.label)
    m = consensus_summary(trace; source = source)
    io = IOBuffer()
    println(io, "# $title\n")
    println(io, "Source: `$(trace.source)` | samples: $(length(trace.t)) | ",
                 "span: $(round(trace.t[1]; digits = 1))–$(round(trace.t[end]; digits = 1))\n")
    println(io, "## Consensus metrics\n")
    println(io, "| Metric | Value | Consensus target |")
    println(io, "|---|---|---|")
    println(io, "| Time in range (3.9–10.0) | $(round(100m[:TIR]; digits = 1))% | > 70% |")
    println(io, "| Time below 3.9 (level 1) | $(round(100m[:TBR_level1]; digits = 1))% | < 4% |")
    println(io, "| Time below 3.0 (level 2) | $(round(100m[:TBR_level2]; digits = 1))% | < 1% |")
    println(io, "| Time above 10.0 (level 1) | $(round(100m[:TAR_level1]; digits = 1))% | < 25% |")
    println(io, "| Time above 13.9 (level 2) | $(round(100m[:TAR_level2]; digits = 1))% | < 5% |")
    println(io, "| Mean glucose | $(round(m[:mean_glucose]; digits = 2)) mmol/L | — |")
    println(io, "| CV | $(round(m[:CV]; digits = 1))% | < 36% |")
    println(io, "| GMI | $(round(m[:GMI]; digits = 2))% | — |")
    println(io, "\n## Risk indices\n")
    println(io, "| Index | Value |")
    println(io, "|---|---|")
    println(io, "| LBGI (hypoglycemic) | $(round(lbgi(trace; source = source); digits = 3)) |")
    println(io, "| HBGI (hyperglycemic) | $(round(hbgi(trace; source = source); digits = 3)) |")
    println(io, "\n> Consensus targets are from the CGM consensus recommendations; ",
                 "verify against the source before citing.")
    return String(take!(io))
end

# CORE-SPLIT 2026-08-21: `write_report` moved to reporting_plots.jl.
#
# Visualization is not part of the compiled core -- Plots drags a video and
# graphics toolchain that has no business in a shared library. That makes
# TEXT reporting load-bearing rather than convenient: a foreign caller must
# be able to obtain the narrative as well as the numbers, since it can no
# longer ask this package to draw anything.
#
# `report_markdown` and `print_report` are pure text and stay here. They are
# what `igc_trace_report` marshals across the C boundary.


"""
    print_report(trace; io=stdout, source=:y) -> Nothing

Prints `report_markdown(trace)` to `io`. Thin wrapper expected by
`test_plotting` / `test_properties` (historical name `print_report`).
"""
function print_report(trace::SimulationTrace; io::IO=stdout, source::Symbol=:y, kwargs...)
    s = report_markdown(trace; source=source)
    # Ensure the output contains "Trace" and a tspan/metrics hint as tests check
    println(io, "Trace: ", trace.label)
    println(io, "tspan: ", trace.t[1], "–", trace.t[end], " (", length(trace.t), " samples)")
    println(io, s)
    return nothing
end

"""
    print_report(traces::Vector{SimulationTrace}; io=stdout, kwargs...)

Prints a combined report for multiple traces.
"""
function print_report(traces::Vector{SimulationTrace}; io::IO=stdout, kwargs...)
    for tr in traces
        print_report(tr; io=io, kwargs...)
        println(io, "---")
    end
    return nothing
end


"""
    write_report(path, traces; ...) -> String

Markdown report PLUS figures. Lives in `ext/IGCPlotsExt.jl` — `using Plots`
provides it. Declared here so the extension has a core generic to extend
rather than defining a function of its own that no caller can find.

`report_markdown` and `print_report` are pure text and need no extension.
"""
function write_report end

# ── PLOTTING GENERICS, IMPLEMENTED BY ext/IGCPlotsExt.jl ─────────────────
#
# These are EXPORTED by the core and defined by the Plots extension. The
# core must declare them for the same reason it declares `trace_states`: a
# bare definition inside the extension creates a function local to that
# module, so `using InsulinGlucoseControl` would export a name the
# extension never filled and every call would be `UndefVarError ... in
# Main` — which is exactly how the suite failed (21 errors across
# plot_trace / plot_records / plot_estimator_states / provenance_style).
#
# Declaring the generic here makes the extension's definitions METHODS on
# the exported function, so they appear the moment `using Plots` happens
# and the export list stays honest either way.
#
# No fallbacks. A MethodError is the right answer to "you did not load
# Plots"; inventing a text-mode plot would be worse than saying so.

"""    plot_trace(trace; kwargs...) — Plots extension."""
function plot_trace end
"""    plot_records(records; kwargs...) — Plots extension."""
function plot_records end
"""    plot_estimator_states(trace; kwargs...) — Plots extension."""
function plot_estimator_states end
"""    plot_glucose_trace(traces; kwargs...) — Plots extension."""
function plot_glucose_trace end
"""    plot_control_input(traces; kwargs...) — Plots extension."""
function plot_control_input end
"""    plot_comparison(traces; kwargs...) — Plots extension."""
function plot_comparison end
"""    plot_cvga(traces; kwargs...) — Plots extension."""
function plot_cvga end
"""    plot_estimate_vs_true(trace; kwargs...) — Plots extension."""
function plot_estimate_vs_true end
"""    provenance_style(p) — Plots extension."""
function provenance_style end
"""    plottable(x) — Plots extension."""
function plottable end
"""    observed_states(trace) — Plots extension."""
function observed_states end
"""    axis_labels(model) — Plots extension."""
function axis_labels end

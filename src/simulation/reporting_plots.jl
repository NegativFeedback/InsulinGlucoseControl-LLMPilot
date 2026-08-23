# src/simulation/reporting_plots.jl -- the PLOTTING half of reporting.
#
# Split from reporting.jl 2026-08-21. Needs Plots, so it is excluded from
# the compiled core and belongs in the Plots extension. `report_markdown`
# and `print_report` stayed behind because they are pure text.


"""
    write_report(path, traces; source = :y, plots = true, title = "Simulation report")

Writes a Markdown report for one or more traces to `path`, and — when
`plots` is true — saves the glucose, control-input, and (for more than one
trace) CVGA figures alongside it, linking them from the document.

Figures are written next to the report using its basename as a prefix, so
a report and its images move together.

Returns the report path.
"""
function write_report(path::AbstractString, traces::Vector{SimulationTrace};
                       source::Symbol = :y, plots::Bool = true,
                       title::AbstractString = "Simulation report")
    stem = first(splitext(path))
    io = IOBuffer()
    println(io, "# $title\n")
    println(io, "Traces: $(length(traces))\n")

    if plots
        g = plot_glucose_trace(traces)
        Plots.savefig(g, "$(stem)_glucose.png")
        println(io, "![glucose]($(basename(stem))_glucose.png)\n")

        u = plot_control_input(traces)
        Plots.savefig(u, "$(stem)_input.png")
        println(io, "![input]($(basename(stem))_input.png)\n")

        if length(traces) > 1
            c = plot_cvga(traces; source = source)
            Plots.savefig(c, "$(stem)_cvga.png")
            println(io, "![cvga]($(basename(stem))_cvga.png)\n")
        end
    end

    for trace in traces
        println(io, report_markdown(trace; source = source), "\n---\n")
    end

    open(path, "w") do f
        write(f, String(take!(io)))
    end
    return path
end

write_report(path::AbstractString, trace::SimulationTrace; kwargs...) =
    write_report(path, [trace]; kwargs...)

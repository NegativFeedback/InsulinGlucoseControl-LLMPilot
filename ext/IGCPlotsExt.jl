# ext/IGCPlotsExt.jl — plotting, as a soft dependency.
#
# Loads on `using Plots`. Out of the core because Plots pulls a video and
# graphics toolchain (x264, libvorbis, xkbcommon, libinput, libdrm) that has
# no business in a shared library — measured at ~600 MiB of artifacts.
#
# The consequence is deliberate and is why the trace read-back API was
# widened: a caller that cannot ask this package to draw must be able to
# obtain everything needed to draw it themselves. `report_markdown` and
# `print_report` stay in the CORE because they are pure text.
module IGCPlotsExt

using Plots
using InsulinGlucoseControl

import InsulinGlucoseControl: _glucose_series, trace_glucose_units, write_report,
    plot_trace, plot_records, plot_estimator_states, plot_glucose_trace,
    plot_control_input, plot_comparison, plot_cvga, plot_estimate_vs_true,
    provenance_style, plottable, observed_states, axis_labels

const _SRC = dirname(dirname(pathof(InsulinGlucoseControl)))

include(joinpath(_SRC, "src", "visualization", "plotting.jl"))
include(joinpath(_SRC, "src", "simulation", "reporting_plots.jl"))

end # module

using Pkg
Pkg.develop(path = joinpath(@__DIR__, ".."))

using Documenter
using DocumenterCitations
using InsulinGlucoseControl

bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style = :numeric)

makedocs(
    sitename = "InsulinGlucoseControl",
    modules = [InsulinGlucoseControl],
    plugins = [bib],
    pages = [
        "Home" => "index.md",
        "Orientation" => "orientation.md",
        "Using the Package" => "using_the_package.md",
        "API Reference (generated)" => "api_reference.md",
        "Models" => "models.md",
        "Sensors & Actuators" => "sensors_actuators.md",
        "Estimation" => "estimation.md",
        "Control" => "control.md",
        "Disturbances" => "disturbances.md",
        "Simulation, Metrics & Visualization" => "simulation_analysis.md",
        "Performance Primer" => "performance_primer.md",
        "References" => "references.md",
    ],
)

# deploydocs stub — no remote configured yet.

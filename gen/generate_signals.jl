# gen/generate_signals.jl — per-model signal libraries, generated and committed.
#
# Same contract as `gen/generate.jl` for baked models: an expensive
# derivation runs offline, its result is emitted as a self-contained Julia
# artifact, and the artifact is committed so the package needs no optimiser
# at load time.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY GENERATE RATHER THAN DESIGN AT RUNTIME
#
# `design_probe` runs a Nelder-Mead search in which every objective
# evaluation integrates the model over the horizon AND propagates an n×n
# transition matrix alongside it. That is far too slow to sit inside a
# control loop, and it is entirely determined by the model plus the spec —
# so it is exactly the shape of thing that should be computed once and
# committed, like the baked RHS.
#
# WHAT THE ARTIFACT MUST CARRY. A waveform on its own is not usable
# evidence. Each emitted library records, per probe: the states it was
# designed to inform, the criterion, the achieved score, the score of the
# nominal input it must beat, and the conditioning of the target block. A
# probe whose score rose while conditioning collapsed traded a state away,
# and that is invisible in the shape alone.
#
# STALENESS. The artifact records `source_hash` over the model's own source
# files, the same mechanism `generate.jl` uses. It does NOT hash the spec,
# because the spec is derived from the model at generation time — a change
# to `default_probe_spec` therefore does NOT invalidate the artifacts, and
# that is a real limitation stated rather than hidden. Regenerate manually
# after touching the spec.
#
# Run:  julia --project=gen gen/generate_signals.jl

using InsulinGlucoseControl
using LinearAlgebra, Random, Printf, Dates
import SHA

const OUT_DIR = joinpath(dirname(@__DIR__), "src", "dual_control", "libraries")

"""
    source_hash(paths) -> String

SHA-256 over the model's source files, sorted so the digest does not depend
on listing order. Duplicated from `gen/generate.jl` rather than imported:
`regenerate.jl` runs each generator as its own process, and including
`generate.jl` here would drag in ModelingToolkit to reuse six lines.
"""
function source_hash(paths::Vector{String})
    ctx = SHA.SHA256_CTX()
    for p in sort(paths)
        SHA.update!(ctx, read(p))
    end
    return bytes2hex(SHA.digest!(ctx))
end

"""
    baked_for(name) -> AbstractModel

The baked model for a registry name. `baked_loader.jl` exposes one
constructor per model rather than a generic one, so the mapping is written
here; a missing entry throws rather than silently skipping a model.
"""
function baked_for(name::Symbol)
    name === :hovorka    && return baked_hovorka((BW = 70.0,))
    name === :bergman    && return baked_bergman()
    name === :uva_padova && return baked_uva_padova()
    throw(ArgumentError(
        "no baked constructor known for :$name. Add it here when a model " *
        "is added to MODEL_REGISTRY with bake = true."))
end

"""
    emit_signal_library(model, spec, hash; out_dir) -> String

Design every (target group × family) pair in `spec` and write the library
artifact. Returns the path written.

The emitted file defines plain `const` arrays and a builder that returns a
`WaveformLibrary`, so loading it costs a parse and nothing else.
"""
function emit_signal_library(model, spec::ProbeSpec, hash::AbstractString;
                              out_dir::AbstractString = OUT_DIR,
                              iterations::Int = 80)
    mkpath(out_dir)
    name = String(spec.model_key)
    U    = uppercase(name)
    sensor = SensorModel(model, [StateSensorConfig(glucose_observable(model), spec.dt)])

    rows = NamedTuple[]
    for grp in spec.target_groups, fam in spec.families
        des = try
            design_probe(model, spec.x0, grp;
                         sensor = sensor, family = fam,
                         constraints = spec.constraints,
                         horizon = spec.horizon, dt = spec.dt,
                         criterion = spec.criterion, iterations = iterations)
        catch err
            @warn("probe design failed; recorded as skipped rather than " *
                  "emitted, so the artifact never contains a probe whose " *
                  "score was not measured",
                  model = spec.model_key, targets = grp,
                  family = nameof(typeof(fam)),
                  exception = first(sprint(showerror, err), 120))
            continue
        end
        peak  = maximum(abs, des.samples)
        shape = peak > 0 ? des.samples ./ peak : des.samples
        push!(rows, (label = Symbol(lowercase(String(nameof(typeof(fam)))), "_",
                                    join(String.(grp), "_")),
                     shape = shape, informs = grp, peak = peak,
                     score = des.score, baseline = des.baseline_score,
                     conditioning = des.conditioning,
                     converged = des.converged))
    end

    path = joinpath(out_dir, "$(name)_signals.jl")
    open(path, "w") do io
        println(io, "# $(name)_signals.jl — GENERATED by gen/generate_signals.jl")
        println(io, "# on $(Dates.today()). Do not edit by hand.")
        println(io, "#")
        println(io, "# Probes designed to maximise information about particular STATES,")
        println(io, "# inferred from the model's glucose observable. Criterion")
        println(io, "# :$(spec.criterion); horizon $(spec.horizon) steps of $(spec.dt) min.")
        println(io, "#")
        println(io, "# `score` is the criterion achieved and `baseline` the same criterion")
        println(io, "# under the nominal input, so improvement is readable directly.")
        println(io, "# `conditioning` is the target block's eigenvalue ratio: a probe whose")
        println(io, "# score rose while this grew traded one direction away for another.")
        println(io)
        println(io, "const ", U, "_SIGNAL_SOURCE_HASH = ", repr(hash))
        println(io, "const ", U, "_SIGNAL_CRITERION = ", repr(spec.criterion))
        println(io, "const ", U, "_SIGNAL_HORIZON = ", spec.horizon)
        println(io, "const ", U, "_SIGNAL_DT = ", spec.dt)
        println(io, "const ", U, "_SIGNAL_X0 = ", repr(spec.x0))
        println(io, "const ", U, "_SIGNAL_CONSTRAINTS = (u_min = ",
                spec.constraints.u_min, ", u_max = ", spec.constraints.u_max,
                ", mean_max = ", spec.constraints.mean_max, ")")
        println(io)
        println(io, "const ", U, "_SIGNAL_LABELS = ", repr([r.label for r in rows]))
        println(io, "const ", U, "_SIGNAL_INFORMS = ", repr([r.informs for r in rows]))
        println(io, "const ", U, "_SIGNAL_PEAKS = ", repr([r.peak for r in rows]))
        println(io, "const ", U, "_SIGNAL_SCORES = ", repr([r.score for r in rows]))
        println(io, "const ", U, "_SIGNAL_BASELINES = ", repr([r.baseline for r in rows]))
        println(io, "const ", U, "_SIGNAL_CONDITIONING = ", repr([r.conditioning for r in rows]))
        println(io, "const ", U, "_SIGNAL_CONVERGED = ", repr([r.converged for r in rows]))
        println(io, "const ", U, "_SIGNAL_SHAPES = [")
        for r in rows
            println(io, "    ", repr(r.shape), ",")
        end
        println(io, "]")
        println(io)
        println(io, "\"\"\"Rebuild this model's designed `WaveformLibrary`.")
        println(io)
        println(io, "The passthrough is prepended unconditionally: a dual controller must")
        println(io, "be able to decline to probe, and a library without it forces injection.")
        println(io, "\"\"\"")
        println(io, "function ", name, "_signal_library(; scales = (1, 2, 4), base_amplitude = 1.0)")
        println(io, "    waves = ProbeWaveform[passthrough_waveform(", U, "_SIGNAL_HORIZON)]")
        println(io, "    for i in eachindex(", U, "_SIGNAL_LABELS)")
        println(io, "        push!(waves, ProbeWaveform(", U, "_SIGNAL_LABELS[i],")
        println(io, "                                   copy(", U, "_SIGNAL_SHAPES[i]),")
        println(io, "                                   copy(", U, "_SIGNAL_INFORMS[i])))")
        println(io, "    end")
        println(io, "    return WaveformLibrary(waves, collect(scales), Float64(base_amplitude))")
        println(io, "end")
    end
    @info "wrote signal library" path probes = length(rows)
    return path
end

function main()
    isempty(ARGS) || @info "ignoring arguments" ARGS
    specs = filter(s -> s.bake, MODEL_REGISTRY)   # same set the RHS is baked for
    for spec in specs
        model = baked_for(spec.name)
        ps    = default_probe_spec(model)
        hash  = source_hash(String.(spec.source_files))
        @info "designing" model = spec.name states = length(state_names(model)) hash
        emit_signal_library(model, ps, hash)
    end
    @info """
    Done. Artifacts in $(OUT_DIR).

    These are DESIGNED probes with recorded scores, replacing
    `random_waveform_library` as the default probe set. A random library is
    a valid probe set but carries no claim: nothing relates its waveforms
    to the states they inform.
    """
end

# The `if` form, not `abspath(PROGRAM_FILE) == @__FILE__ && main()`: the
# parser hands `&& main()` to `@__FILE__` as macro arguments and rejects it
# as an invalid identifier. `gen/generate.jl` records the same trap.
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

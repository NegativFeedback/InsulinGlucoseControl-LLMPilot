# src/dual_control/waveform_library.jl
#
# Probe waveforms and the passthrough requirement:  tex/main.tex [TEX:waveforms]
#
# IMPLEMENTED (2026-08-03), but NOT as the Pareto-frontier library this
# header originally described. What exists is a RANDOM library with an
# invented waveform-to-state mapping, built to exercise the selection
# interfaces — see the fidelity note further down. The mandatory
# passthrough boundary element IS present and is load-bearing: without it
# the controller could not choose to stop probing.
#
# The Pareto-frontier construction remains the target; it needs the OED
# criterion in dual_control/oed_fim.jl applied at library-design time.

# ── LITERATURE (canonical sources for the manual refactor) ───────────
#   [@larssonApplicationoriented2016]  application-oriented dual control
#                              with excitation for closed loop — nearest
#                              published analogue to designing probing
#                              signals against an application cost
#   [@bruggemannForwardlooking2022]  forward-looking persistent excitation
#                              in MPC
#   [@marafiotiPersistently2014]     persistently exciting MPC
#   [@genceliNew1996a], [@fengConstrained1996]  the earlier constrained
#                              predictive control + simultaneous
#                              identification line
#
# For the Pareto-frontier construction itself, the design criterion is an
# experiment-design criterion — see dual_control/oed_fim.jl.
# ═════════════════════════════════════════════════════════════════════
# IMPLEMENTATION — WIRING TEST, NOT A METHOD CLAIM
# ═════════════════════════════════════════════════════════════════════
#
# What follows exercises the dual-control INTERFACES. It is not the
# Pareto-frontier library described above and must not be reported as one.
# Three things are made up, and each is marked at its definition:
#
#   * the waveform SHAPES are random draws, not OED-optimal probes;
#   * the waveform -> state MAPPING is invented. We pretend a given probe
#     informs a given set of states. Nothing derives that, and deriving it
#     is exactly what oed_fim.jl is for;
#   * information value is AGE x VALUE, a stand-in for a real posterior
#     variance reduction.
#
# The point is to find out whether the value-of-information selection loop
# FITS the interfaces this package already has. That is a real question and
# it is answerable without any of the above being correct.

"""
    ProbeWaveform

One candidate probing signal.

- `shape`   per-step multipliers over the probe horizon, normalized so
            `maximum(abs, shape) == 1`. Amplitude comes from the scale
            multiple, so shape and magnitude stay separable.
- `informs` the states this waveform is PRETENDED to inform. Invented —
            see the header.

`shape[1]` is the only sample actually applied on a given tick: selection
re-runs every tick and applies the first element, receding-horizon style,
matching how the MPCs apply only `u[1]`.
"""
struct ProbeWaveform
    label::Symbol
    shape::Vector{Float64}
    informs::Vector{Symbol}
end

"""
    WaveformLibrary(waveforms, scales, base_amplitude)

The candidate set: every `(waveform, scale)` pair is one option.

`scales` are DISCRETE MULTIPLES of `base_amplitude`. Default `(1, 2, 4)` —
doubling, so three options span an order of magnitude. Discrete rather than
continuous because an insulin pump delivers in discrete increments anyway,
so a continuous probe amplitude would be quantized by the actuator; picking
the grid here makes that explicit instead of letting `QuantizedDelivery`
silently round a number the selector thought it had chosen.

THE PASSTHROUGH ELEMENT IS MANDATORY and is inserted automatically: a
zero-shape waveform informing nothing. Without it the controller cannot
choose NOT to probe, and a dual controller that must always inject is not a
dual controller — the whole question is when probing is worth its cost.
"""
struct WaveformLibrary
    waveforms::Vector{ProbeWaveform}
    scales::Vector{Int}
    base_amplitude::Float64
end

"""    PASSTHROUGH_LABEL

Name of the mandatory do-nothing waveform. Every library contains it, so
"apply no probe" is always an option the selector can choose — without it
the controller is forced to perturb even when no probe is informative.
"""
const PASSTHROUGH_LABEL = :passthrough

"""
    passthrough_waveform(len) -> ProbeWaveform

The boundary element: no excitation, informs nothing. Zero reward and zero
cost by construction, so it wins exactly when no probe's information is
worth its predicted disturbance to the output.
"""
passthrough_waveform(len::Int) = ProbeWaveform(PASSTHROUGH_LABEL, zeros(len), Symbol[])

"""
    random_waveform_library(model; n_waveforms, len, rng, scales,
                            base_amplitude, informs_per_waveform) -> WaveformLibrary

Builds a library of RANDOM shapes with an INVENTED state mapping.

Shapes are drawn from four families — pulse, doublet, alternating
(PRBS-like), and sinusoid — because a library of one family would not
exercise the selector's ability to distinguish them. They are not designed,
optimal, or persistently exciting in any verified sense.

Each waveform is assigned `informs_per_waveform` states at random from the
model's own `state_names`, so the mapping is generic over models rather
than hardcoded to Hovorka. Pass `rng` for reproducibility.
"""
function random_waveform_library(model::AbstractModel;
                                  n_waveforms::Int = 6,
                                  len::Int = 4,
                                  rng::AbstractRNG = Random.default_rng(),
                                  scales = (1, 2, 4),
                                  base_amplitude::Real = 1.0,
                                  informs_per_waveform::Int = 2)
    n_waveforms >= 1 || throw(ArgumentError("need at least one waveform, got $n_waveforms"))
    len >= 1 || throw(ArgumentError("waveform length must be >= 1, got $len"))
    all(s -> s >= 1, scales) || throw(ArgumentError("scales must be positive integers, got $scales"))
    names = state_names(model)
    informs_per_waveform <= length(names) || throw(ArgumentError(
        "informs_per_waveform = $informs_per_waveform exceeds the model's $(length(names)) states"))

    families = (:pulse, :doublet, :alternating, :sinusoid)
    wfs = ProbeWaveform[passthrough_waveform(len)]
    for i in 1:n_waveforms
        fam = families[mod1(i, length(families))]
        shape = if fam === :pulse
            v = zeros(len); v[1] = 1.0; v
        elseif fam === :doublet
            v = zeros(len); v[1] = 1.0; length(v) > 1 && (v[2] = -1.0); v
        elseif fam === :alternating
            [isodd(k) ? 1.0 : -1.0 for k in 1:len]
        else
            [sin(2π * (k - 1) / len) for k in 1:len]
        end
        # Random perturbation so two waveforms of one family are not identical.
        shape = shape .+ 0.25 .* randn(rng, len)
        m = maximum(abs, shape)
        m > 0 && (shape ./= m)
        informs = sort(collect(randperm(rng, length(names))[1:informs_per_waveform]))
        push!(wfs, ProbeWaveform(Symbol(fam, :_, i), shape, names[informs]))
    end
    return WaveformLibrary(wfs, collect(Int, scales), Float64(base_amplitude))
end

"""
    library_options(lib) -> Vector{Tuple{ProbeWaveform,Int}}

Every `(waveform, scale)` pair the selector chooses among. The passthrough
element appears ONCE, at scale 1 — scaling zero is still zero, and carrying
duplicates would bias any count over the option set.
"""
function library_options(lib::WaveformLibrary)
    opts = Tuple{ProbeWaveform,Int}[]
    for w in lib.waveforms
        if w.label === PASSTHROUGH_LABEL
            push!(opts, (w, 1))
        else
            for s in lib.scales
                push!(opts, (w, s))
            end
        end
    end
    return opts
end

"""
    probe_amplitude(lib, waveform, scale, k) -> Float64

The probe increment at step `k` of the waveform: `base * scale * shape[k]`.
"""
probe_amplitude(lib::WaveformLibrary, w::ProbeWaveform, scale::Int, k::Int) =
    lib.base_amplitude * scale * w.shape[clamp(k, 1, length(w.shape))]

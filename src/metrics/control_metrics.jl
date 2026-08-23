# src/metrics/control_metrics.jl
#
# Units are carried, not assumed:  tex/main.tex [TEX:units]
# Metric definitions and the CONGA caveat:  tex/main.tex [TEX:metrics]
#
# Control/glycemic performance metrics — its OWN category of functions,
# separate from visualization/ (per instruction). Every function here
# operates on a `SimulationTrace` (simulation/trace.jl) plus whatever
# target/range parameters the metric needs, so the same functions apply
# uniformly to real patient data and simulated data.
#
# SOURCE SELECTION IS SETTLED, and both branches work. Every metric takes
# `source::Symbol = :y`:
#   :y  what the SENSOR recorded — noisy, sampled, held between samples.
#       This is what a real system would log, and the only option for real
#       patient data.
#   :x  the observable derived from the TRUE state via `trace.model`. No
#       sensor noise, no sample-and-hold. Simulated traces only.
# They diverge under sensor noise, so a number computed from one is NOT
# comparable with a number computed from the other — state which was used
# whenever a metric is reported.
#
# `:x` previously threw, because `SimulationTrace` carried no model and `x`
# is a bare state matrix — deriving G_t from a column needs whatever defines
# G_t. The trace now carries the model (2026-08-02), so `:x` is implemented;
# it remains unavailable for real data, which has neither a model nor an `x`.
#
# `observable` is a kwarg on `_glucose_series` rather than a hardcoded :G_t,
# so a model whose glucose observable has a different name works unedited.
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@battelinoClinical2019]  the international consensus on CGM targets
#                             — the authoritative definition of TIR/TAR/
#                             TBR thresholds and the ranges reported
#                             against. Any TIR number in a paper needs
#                             to match these bounds; hard-code them from
#                             here rather than from convention.
#   [@kovatchevGlycemic2019]  glycemic variability assessment, for the
#                             variability metrics alongside TIR
#   [@maahsOutcome2016]       outcome measures for AP trials — what the
#                             clinical literature expects to see reported
"""
    _glucose_series(trace, source; observable = :G_t) -> Vector{Float64}

The series a metric is computed over.

`source = :y` reads what the SENSOR recorded — noisy, sampled, and held
between samples. `source = :x` derives the observable from the TRUE state
via `trace.model`, so it carries no sensor noise or sample-and-hold
artefacts. The two answer different questions: `:y` is what a controller
saw, `:x` is what actually happened, and a TIR computed from one is not
comparable with a TIR computed from the other.

`:x` used to throw, because a `SimulationTrace` had no model reference and
`x` is a bare matrix — turning a column into `G_t` needs whatever defines
`G_t`. The trace now carries the model, so it works for simulated traces
and remains unavailable for real data, which has neither a model nor an `x`.

`observable` defaults to `:G_t` but is not hardcoded: a model whose glucose
observable has another name works by passing it.
"""
function _glucose_series(trace::SimulationTrace, source::Symbol;
                         observable::Union{Symbol,Nothing} = nothing)
    # RESOLVE THE OBSERVABLE FROM THE TRACE when the caller does not name one.
    # Defaulting to :G_t made every metric silently Hovorka-only: a Bergman
    # trace carries :G and a UVA/Padova trace :G_u, and both failed with
    # "trace.y has no :G_t entry". A trace that records exactly one observable
    # is unambiguous, so use it; anything else must be named.
    if observable === nothing
        ks = collect(keys(trace.y))
        length(ks) == 1 || throw(ArgumentError(
            "trace records $(length(ks)) observables $(ks); name one explicitly, " *
            "e.g. time_in_range(trace, lo, hi; observable = :$(isempty(ks) ? :G_t : first(ks)))"))
        observable = only(ks)
    end
    if source === :y
        haskey(trace.y, observable) || throw(ArgumentError(
            "trace.y has no :$observable entry; it has $(collect(keys(trace.y)))"))
        return trace.y[observable]
    elseif source === :x
        trace.x === nothing && throw(ArgumentError(
            "source=:x needs the true state, but this trace has x === nothing " *
            "(normal for real patient data, which has no ground truth). Use source=:y."))
        trace.model === nothing && throw(ArgumentError(
            "source=:x needs a model to derive :$observable from the state matrix, but this " *
            "trace has model === nothing. Traces from simulate() carry one; hand-built and " *
            "real-data traces may not."))
        m = trace.model
        observable in observable_names(m) || throw(ArgumentError(
            "model $(typeof(m)) has no observable :$observable; it has $(observable_names(m))"))
        # Columns are time points — same convention simulate() writes. Views,
        # not copies: `observable_value` takes `AbstractVector` on both model
        # paths, so there is no reason to allocate a column per sample.
        return [observable_value(m, observable, @view trace.x[:, k])
                for k in axes(trace.x, 2)]
    else
        throw(ArgumentError("source must be :y or :x, got $source"))
    end
end

_time_fraction(mask) = count(mask) / length(mask)

"""
    overshoot(trace::SimulationTrace, target::Float64; source::Symbol = :y, observable = nothing) -> Float64

Global peak minus `target` — NOT windowed around a specific disturbance
event (that question, "following a disturbance" meaning windowed vs.
global, is left open per the original docstring; global peak is the
simplest MVP cut).
"""
overshoot(trace::SimulationTrace, target::Float64; source::Symbol = :y, observable = nothing) =
    maximum(_glucose_series(trace, source; observable = observable)) - target

"""
    time_above_range(trace::SimulationTrace, upper_bound::Float64; source::Symbol = :y, observable = nothing) -> Float64

Fraction (0 to 1) of samples above `upper_bound` — a fraction, not
minutes, per the MVP's fixed-tick sampling assumption (no trapezoidal
time-weighting; a non-uniform trace.t would need that, untested here).
"""
time_above_range(trace::SimulationTrace, upper_bound::Float64; source::Symbol = :y, observable = nothing) =
    _time_fraction(_glucose_series(trace, source; observable = observable) .> upper_bound)

"""
    time_below_range(trace::SimulationTrace, lower_bound::Float64; source::Symbol=:y, observable=nothing) -> Float64
"""
time_below_range(trace::SimulationTrace, lower_bound::Float64; source::Symbol = :y, observable = nothing) =
    _time_fraction(_glucose_series(trace, source; observable = observable) .< lower_bound)

"""
    time_in_range(trace::SimulationTrace, lower_bound::Float64, upper_bound::Float64; source::Symbol=:y, observable=nothing) -> Float64
"""
function time_in_range(trace::SimulationTrace, lower_bound::Float64, upper_bound::Float64; source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    return _time_fraction((g .>= lower_bound) .& (g .<= upper_bound))
end

"""
    rise_time(trace::SimulationTrace, target::Float64; source::Symbol=:y, observable=nothing) -> Float64

Time (same units as `trace.t`) to first reach `target`. Returns `Inf` if
never reached.
"""
function rise_time(trace::SimulationTrace, target::Float64; source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    idx = findfirst(>=(target), g)
    return idx === nothing ? Inf : trace.t[idx] - trace.t[1]
end

"""
    settling_time(trace::SimulationTrace, target::Float64, tolerance::Float64; source::Symbol=:y, observable=nothing) -> Float64

Time after which the trace stays within `tolerance` of `target` for the
REMAINDER of the trace (finds the last excursion outside the band, not a
proper "settles and stays for at least N minutes" window — a simpler cut
than some settling-time conventions use). Returns `0.0` if always within
band, `Inf` if it never settles by the end of the trace.
"""
function settling_time(trace::SimulationTrace, target::Float64, tolerance::Float64; source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    within = abs.(g .- target) .<= tolerance
    idx = findlast(==(false), within)
    idx === nothing && return 0.0
    idx == length(within) && return Inf
    return trace.t[idx+1] - trace.t[1]
end

# ─────────────────────────────────────────────────────────────────────────
# Consensus glycemic bands and summary statistics.
#
# Thresholds follow the international CGM consensus (`battelinoClinical2019`
# / `maahsOutcome2016` in the bibliography). Defaults are given in mmol/L,
# the model's unit; the mg/dL originals are noted alongside since the
# clinical literature is written in those.
#
# ⚠ VERIFY THE GMI COEFFICIENTS against the source before publishing, for
# the same reason as the Kovatchev constants: they are transcribed from
# memory, and an error would be invisible in results while biasing every
# reported number.
# ─────────────────────────────────────────────────────────────────────────

"""
    TIR_LOWER

Lower bound of the consensus target range: 3.9 mmol/L (70 mg/dL).
"""
const TIR_LOWER = 3.9

"""
    TIR_UPPER

Upper bound of the consensus target range: 10.0 mmol/L (180 mg/dL).
"""
const TIR_UPPER = 10.0

"""
    TBR_LEVEL2

Level-2 hypoglycemia threshold: 3.0 mmol/L (54 mg/dL).

Level 1 is the band between this and `TIR_LOWER` — an excursion that
warrants attention; level 2 warrants action. Reporting a single TBR number
collapses that distinction, which is why the consensus separates them.
"""
const TBR_LEVEL2 = 3.0

"""
    TAR_LEVEL2

Level-2 hyperglycemia threshold: 13.9 mmol/L (250 mg/dL). Hyperglycemic
counterpart to `TBR_LEVEL2`.
"""
const TAR_LEVEL2 = 13.9

"""
    time_below_range_level1(trace; lower = TIR_LOWER, level2 = TBR_LEVEL2, source = :y) -> Float64

Fraction of samples in the level-1 hypoglycemic band `[level2, lower)` —
low, but not yet clinically significant.
"""
function time_below_range_level1(trace::SimulationTrace; lower::Float64 = TIR_LOWER,
                                  level2::Float64 = TBR_LEVEL2, source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    return _time_fraction((g .>= level2) .& (g .< lower))
end

"""
    time_below_range_level2(trace; level2 = TBR_LEVEL2, source = :y) -> Float64

Fraction of samples below 3.0 mmol/L — clinically significant
hypoglycemia. This is the number that should dominate any safety
assessment.
"""
time_below_range_level2(trace::SimulationTrace; level2::Float64 = TBR_LEVEL2,
                         source::Symbol = :y, observable = nothing) =
    _time_fraction(_glucose_series(trace, source; observable = observable) .< level2)

"""
    time_above_range_level1(trace; upper = TIR_UPPER, level2 = TAR_LEVEL2, source = :y) -> Float64

Fraction of samples in the level-1 hyperglycemic band `(upper, level2]`.
"""
function time_above_range_level1(trace::SimulationTrace; upper::Float64 = TIR_UPPER,
                                  level2::Float64 = TAR_LEVEL2, source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    return _time_fraction((g .> upper) .& (g .<= level2))
end

"""
    time_above_range_level2(trace; level2 = TAR_LEVEL2, source = :y) -> Float64

Fraction of samples above 13.9 mmol/L — clinically significant
hyperglycemia.
"""
time_above_range_level2(trace::SimulationTrace; level2::Float64 = TAR_LEVEL2,
                         source::Symbol = :y, observable = nothing) =
    _time_fraction(_glucose_series(trace, source; observable = observable) .> level2)

"""
    mean_glucose(trace; source = :y) -> Float64

Mean glucose in mmol/L.
"""
mean_glucose(trace::SimulationTrace; source::Symbol = :y, observable = nothing) =
    (g = _glucose_series(trace, source; observable = observable); sum(g) / length(g))

"""
    coefficient_of_variation(trace; source = :y) -> Float64

Glycemic variability as CV% = 100 · σ/μ. The consensus stability target is
below 36%.

Preferred over raw standard deviation because it is comparable across
subjects with different mean glucose — an SD of 2 mmol/L means something
very different at a mean of 6 than at a mean of 14.
"""
function coefficient_of_variation(trace::SimulationTrace; source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    n = length(g)
    n > 1 || return NaN
    mu = sum(g) / n
    sd = sqrt(sum(abs2, g .- mu) / (n - 1))
    return 100.0 * sd / mu
end

# UNIT-AWARE, AND `observable` IS ACTUALLY USED. This read
# `mean_glucose(trace; source) * 18.0182` — a bare literal applied
# unconditionally, so an mg/dL trace was converted to mg/dL a SECOND time.
# Measured on one trajectory expressed both ways (one-off 2.4): 6.09 in
# mmol/L against 53.48 in mg/dL, the latter back-solving to a mean of
# ~2098 mg/dL. Bergman and UVA/Padova are both mg/dL, so this was wrong on
# two of the three models. `observable` was accepted and silently dropped.
"""
    gmi(trace; source = :y) -> Float64

Glucose Management Indicator, in NGSP percent: an estimate of the HbA1c a
given mean glucose would be expected to produce.

    GMI(%) = 3.31 + 0.02392 · mean_glucose_mg_dL

Useful because HbA1c is the outcome clinical trials are powered on, while
a simulation produces glucose traces — GMI is the bridge. Note it is an
*estimate* from mean glucose alone and is blind to variability, so it
should be reported alongside CV rather than instead of it.

The equivalent IFCC form is `GMI(mmol/mol) = 12.71 + 4.70587 · mean_mmol_L`;
the two agree after the standard NGSP/IFCC conversion.
"""
gmi(trace::SimulationTrace; source::Symbol = :y, observable = nothing) =
    3.31 + 0.02392 * to_mgdl(mean_glucose(trace; source = source,
                                          observable = observable),
                             trace_glucose_units(trace))

"""
    consensus_summary(trace; source = :y) -> Dict{Symbol,Float64}

The standard consensus reporting set in one call: TIR, both TBR levels,
both TAR levels, mean glucose, CV%, and GMI.

Reported in the NATURAL polarity (higher TIR is better), unlike
`trace_metrics`, which converts to the badness convention objectives
require. This one is for reading and for results tables; that one is for
optimizers.
"""
function consensus_summary(trace::SimulationTrace; source::Symbol = :y, observable = nothing)
    return Dict{Symbol,Float64}(
        :TIR         => time_in_range(trace, TIR_LOWER, TIR_UPPER; source = source),
        :TBR_level1  => time_below_range_level1(trace; source = source),
        :TBR_level2  => time_below_range_level2(trace; source = source),
        :TAR_level1  => time_above_range_level1(trace; source = source),
        :TAR_level2  => time_above_range_level2(trace; source = source),
        :mean_glucose => mean_glucose(trace; source = source),
        :CV          => coefficient_of_variation(trace; source = source),
        :GMI         => gmi(trace; source = source),
    )
end

# ═════════════════════════════════════════════════════════════════════
# UNITS
# ═════════════════════════════════════════════════════════════════════
#
# Every consensus threshold and every published index below is defined for
# ONE unit system. `TIR_LOWER = 3.9` is mmol/L; the GMI regression and the
# Kovatchev risk transform are stated in mg/dL. Applied to a mg/dL trace,
# the mmol/L band returns a plausible number that is wrong — which is worse
# than an error, because nothing announces it.
#
# So metrics resolve units from the trace's model and convert. A trace with
# no model falls back to mmol/L and SAYS SO in the report rather than
# silently assuming.

"""Milligrams per decilitre in one millimole per litre of glucose."""
const MGDL_PER_MMOL_GLUCOSE = 18.0182

"""    to_mgdl(g, units) -> same shape as `g`

Convert glucose to mg/dL, given the units it is currently in. A no-op when
`units === :mgdl`, so it is safe to call unconditionally — which is the
point: every call site converts rather than branching, and a wrong branch
is how a mmol/L band came to be applied to a mg/dL trace.
"""
to_mgdl(g, units::Symbol) = units === :mgdl ? g : g .* MGDL_PER_MMOL_GLUCOSE
"""    to_mmoll(g, units) -> same shape as `g`

Convert glucose to mmol/L. No-op when already `:mmoll`; see `to_mgdl`.
"""
to_mmoll(g, units::Symbol) = units === :mmoll ? g : g ./ MGDL_PER_MMOL_GLUCOSE

"""
    trace_glucose_units(trace) -> Symbol

Units of this trace's glucose series, from its model. `:mmoll` when the
trace carries no model — stated in `metrics_report` rather than assumed
silently.
"""
trace_glucose_units(trace::SimulationTrace) =
    trace.model === nothing ? :mmoll : glucose_units(trace.model)

# ═════════════════════════════════════════════════════════════════════
# VARIABILITY AND RISK INDICES FROM THE LITERATURE
# ═════════════════════════════════════════════════════════════════════

"""
    glucose_sd(trace; source, observable) -> Float64

Standard deviation of the glucose series, in the trace's own units.
Reported alongside CV because the consensus target is stated on CV but SD
is what a reader needs to reconstruct it.
"""
function glucose_sd(trace::SimulationTrace; source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    n = length(g)
    n < 2 && return 0.0
    μ = sum(g) / n
    return sqrt(sum((x - μ)^2 for x in g) / (n - 1))
end

"""
    mage(trace; source, observable) -> Float64

Mean Amplitude of Glycemic Excursions: the mean size of those peak-to-nadir
swings LARGER THAN ONE STANDARD DEVIATION, which is what distinguishes MAGE
from simply averaging every wiggle.

  Service, F.J. et al. "Mean amplitude of glycemic excursions, a measure of
  diabetic instability." Diabetes 19(9):644-655, 1970.
  DOI: 10.2337/diab.19.9.644    NOT in docs/src/refs.bib.

Turning points are found on the raw series with no smoothing. Published
implementations differ on smoothing and on whether to count ascending or
descending excursions; this counts both. Two implementations of MAGE
routinely disagree by 10-20%, so compare MAGE only against itself.

Returns 0.0 when no excursion exceeds 1 SD — a flat trace has no
excursions, which is different from an undefined value.
"""
function mage(trace::SimulationTrace; source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    length(g) < 3 && return 0.0
    sd = glucose_sd(trace; source = source, observable = observable)
    sd == 0 && return 0.0
    # Interior turning points, plus both endpoints.
    turns = Float64[g[1]]
    for k in 2:length(g)-1
        if (g[k] - g[k-1]) * (g[k+1] - g[k]) < 0
            push!(turns, g[k])
        end
    end
    push!(turns, g[end])
    amps = [abs(turns[k+1] - turns[k]) for k in 1:length(turns)-1]
    big = filter(>(sd), amps)
    return isempty(big) ? 0.0 : sum(big) / length(big)
end

"""
    conga(trace, n_hours; source, observable) -> Float64

CONtinuous Overlapping Net Glycemic Action: the SD of differences between
readings `n_hours` apart. Captures variability on a chosen timescale, which
plain SD cannot.

  McDonnell, C.M. et al. "A novel approach to continuous glucose analysis
  utilizing glycemic variation." Diabetes Technol. Ther. 7(2):253-263, 2005.
  DOI: 10.1089/dia.2005.7.253    NOT in docs/src/refs.bib.

Requires a uniform sample grid. When `trace.t` is non-uniform the fixed
lag is ill-defined, so the function returns `NaN` rather than a silently
biased number. Returns 0.0 if the trace is shorter than the lag.
"""
function conga(trace::SimulationTrace, n_hours::Real = 1.0;
                source::Symbol=:y, observable=nothing)
    g = _glucose_series(trace, source; observable = observable)
    n = length(trace.t)
    n < 2 && return 0.0
    # Guard: conga is defined for a uniform grid. Detect non-uniform spacing
    # explicitly so a variable-step trace does not get a silently wrong lag.
    dt0 = trace.t[2] - trace.t[1]
    dt0 > 0 || return NaN
    for k in 2:n-1
        isapprox(trace.t[k+1] - trace.t[k], dt0; rtol=1e-6, atol=1e-9) || return NaN
    end
    lag = round(Int, n_hours * 60 / dt0)
    (lag < 1 || lag >= length(g)) && return 0.0
    d = [g[k+lag] - g[k] for k in 1:length(g)-lag]
    length(d) < 2 && return 0.0
    μ = sum(d) / length(d)
    return sqrt(sum((x - μ)^2 for x in d) / (length(d) - 1))
end

"""
    j_index(trace; source, observable) -> Float64

`0.324 * (mean + SD)^2` with both in mg/dL — a single number combining level
and variability.

  Wojcicki, J.M. "J-index. A new proposition of the assessment of current
  glucose control in diabetic patients." Horm. Metab. Res. 27(1):41-42, 1995.
  DOI: 10.1055/s-2007-979906    NOT in docs/src/refs.bib.

Unit-sensitive: the constant is calibrated for mg/dL, so the series is
converted first.
"""
function j_index(trace::SimulationTrace; source::Symbol = :y, observable = nothing)
    g = to_mgdl(_glucose_series(trace, source; observable = observable),
                trace_glucose_units(trace))
    n = length(g); n == 0 && return NaN
    μ = sum(g) / n
    sd = n < 2 ? 0.0 : sqrt(sum((x - μ)^2 for x in g) / (n - 1))
    return 0.324 * (μ + sd)^2 / 1000
end

"""
    m_value(trace, target_mgdl; source, observable) -> Float64

Schlichtkrull's M-value: mean of `|10·log10(g/target)|^3` over the series,
in mg/dL. Penalizes deviation asymmetrically, weighting hypoglycemia more
heavily than hyperglycemia of the same ratio.

  Schlichtkrull, J.; Munck, O.; Jersild, M. "The M-value, an index of
  blood-sugar control in diabetics." Acta Med. Scand. 177:95-102, 1965.
  DOI: 10.1111/j.0954-6820.1965.tb01810.x    NOT in docs/src/refs.bib.

`target_mgdl` defaults to 120 mg/dL, the value in the original paper.
"""
function m_value(trace::SimulationTrace, target_mgdl::Real = 120.0;
                  source::Symbol=:y, observable=nothing)
    g = to_mgdl(_glucose_series(trace, source; observable = observable),
                trace_glucose_units(trace))
    isempty(g) && return NaN
    vals = [abs(10 * log10(max(x, 1e-9) / target_mgdl))^3 for x in g]
    return sum(vals) / length(vals)
end

# ═════════════════════════════════════════════════════════════════════
# CONTROL-THEORETIC ERROR INTEGRALS
# ═════════════════════════════════════════════════════════════════════
#
# These discriminate where TIR cannot. A trajectory that leaves the target
# band at sample two and never returns pins TIR at 1/N regardless of what
# the controller does — measured on this project's own Hovorka runs, where
# nine different controller/estimator pairs all reported 0.0204. The error
# integrals separated them cleanly.

"""
    iae(trace, target; source, observable) -> Float64

Integral of |error| over time, trapezoidal, in glucose-units x minutes.
The workhorse discriminator when TIR saturates.
"""
function iae(trace::SimulationTrace, target::Real; source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    return _trapz(trace.t, abs.(g .- target))
end

"""
    ise(trace, target; source, observable) -> Float64

Integral of squared error — penalizes large excursions more than many small
ones, so it separates a controller that overshoots badly once from one that
tracks poorly throughout. IAE does not.
"""
function ise(trace::SimulationTrace, target::Real; source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    return _trapz(trace.t, (g .- target) .^ 2)
end

"""
    itae(trace, target; source, observable) -> Float64

Time-weighted integral of |error|: late error costs more than early error,
so a controller that eventually settles scores better than one that does
not. For a post-meal excursion this is often the most informative of the
three, since every controller looks bad in the first half hour.
"""
function itae(trace::SimulationTrace, target::Real; source::Symbol = :y, observable = nothing)
    g = _glucose_series(trace, source; observable = observable)
    t0 = isempty(trace.t) ? 0.0 : trace.t[1]
    return _trapz(trace.t, (trace.t .- t0) .* abs.(g .- target))
end

"""
    auc_above(trace, threshold; source, observable) -> Float64
    auc_below(trace, threshold; source, observable) -> Float64

Area between the trace and a threshold, counting only the side indicated.
Unlike TAR/TBR — which count SAMPLES — these weight by how far out of range
the excursion went, so a brief spike to 30 and a long plateau at 11 are
distinguishable.
"""
auc_above(trace::SimulationTrace, threshold::Real; source::Symbol = :y, observable = nothing) =
    _trapz(trace.t, max.(_glucose_series(trace, source; observable = observable) .- threshold, 0.0))

"""    auc_below(trace, threshold; source, observable) -> Float64

Area between the glucose trace and `threshold` where glucose is BELOW it,
in (glucose units)·minutes. The hypoglycemic counterpart of `auc_above`;
reported separately because time spent low and time spent high are not
interchangeable clinically.
"""
auc_below(trace::SimulationTrace, threshold::Real; source::Symbol = :y, observable = nothing) =
    _trapz(trace.t, max.(threshold .- _glucose_series(trace, source; observable = observable), 0.0))

"""
    _trapz(t, y) -> Float64

Trapezoidal integral. Handles non-uniform `t`, unlike the sample-counting
the time-in-range family does — those assume a uniform grid and say so.
"""
function _trapz(t::AbstractVector, y::AbstractVector)
    length(t) == length(y) || throw(DimensionMismatch("t and y differ in length"))
    length(t) < 2 && return 0.0
    s = 0.0
    @inbounds for k in 1:length(t)-1
        s += 0.5 * (y[k] + y[k+1]) * (t[k+1] - t[k])
    end
    return s
end

"""
    total_insulin(trace; channel = nothing) -> Float64

Total delivered insulin over the run, integrated over `trace.t`. Reported
with every glycemic metric because a glycemic number is uninterpretable
without the effort that bought it — the mistake this project already made
once, comparing controllers whose actuator effort differed by 2x.

Uses trapezoidal integration (`_trapz`) so non-uniform `t` is handled
correctly — the same rule as `iae`/`ise`/`itae`. `channel` defaults to the
trace's only actuator channel.
"""
function total_insulin(trace::SimulationTrace; channel::Union{Symbol,Nothing} = nothing, observable = nothing)
    trace.u_actual === nothing && return NaN
    ks = collect(keys(trace.u_actual))
    isempty(ks) && return NaN
    ch = channel === nothing ? (length(ks) == 1 ? only(ks) :
         throw(ArgumentError("trace has channels $ks; name one"))) : channel
    u = trace.u_actual[ch]
    return _trapz(trace.t, u)
end

# Evaluates a Kovatchev risk index, returning NaN if the series holds a
# non-positive value the log transform cannot accept. Checked up front rather
# than caught, so a genuine bug inside the index still raises.
#
# THIS DEFINITION AND ITS COMMENT LIVE ABOVE `metrics_report`'s docstring,
# not between it and the function. Verified 2026-08-09: an intervening
# COMMENT orphans a docstring just as an intervening definition does —
# Julia binds a docstring to the next expression only when nothing at all
# separates them. An earlier note here claimed "a comment cannot make it";
# that was wrong, and `metrics_report` was undocumented as a result.
_risk_or_nan(f, g) = (isempty(g) || any(<=(0), g)) ? NaN : f()

"""
    metrics_report(trace; target, source, observable, band, conga_hours,
                   m_target_mgdl) -> Dict{Symbol,Any}

Every implemented metric in one call, plus the context needed to read them.

## Why one report rather than picking a headline number

This project reported TIR across nine controller/estimator pairs and got
0.0204 for all nine — because glucose left the band at sample two under
every one of them and never returned, so TIR was pinned at 1/N and had no
dynamic range at all. The configurations differed substantially; the metric
could not see it. IAE, ITAE and final glucose separated them immediately.

No single metric is safe from that. A report that always carries all of
them, plus `total_insulin` so effort is never invisible, makes the saturated
ones obvious instead of authoritative.

`:units` and `:source` are included deliberately: a glycemic number is
meaningless without knowing whether it came from the sensor (`:y`, with
noise and sample-and-hold) or the true state (`:x`), and in which units.

`band` defaults to the consensus range IN THE TRACE'S OWN UNITS, so a mg/dL
model is scored against 70-180 rather than against 3.9-10.0.
"""
function metrics_report(trace::SimulationTrace;
                         target::Union{Real,Nothing} = nothing,
                         source::Symbol = :y,
                         observable = nothing,
                         band::Union{Tuple{<:Real,<:Real},Nothing} = nothing,
                         conga_hours::Real = 1.0,
                         m_target_mgdl::Real = 120.0)
    u = trace_glucose_units(trace)
    lo, hi = band === nothing ?
        (u === :mgdl ? (TIR_LOWER * MGDL_PER_MMOL_GLUCOSE, TIR_UPPER * MGDL_PER_MMOL_GLUCOSE) :
                       (TIR_LOWER, TIR_UPPER)) : band
    lo2 = u === :mgdl ? TBR_LEVEL2 * MGDL_PER_MMOL_GLUCOSE : TBR_LEVEL2
    hi2 = u === :mgdl ? TAR_LEVEL2 * MGDL_PER_MMOL_GLUCOSE : TAR_LEVEL2
    tgt = target === nothing ? (lo + hi) / 2 : Float64(target)

    g = _glucose_series(trace, source; observable = observable)
    kw = (source = source, observable = observable)

    return Dict{Symbol,Any}(
        # context — never omit; the numbers are unreadable without it
        :units => u, :source => source, :n_samples => length(g),
        :duration_min => isempty(trace.t) ? 0.0 : trace.t[end] - trace.t[1],
        :target => tgt, :band => (lo, hi),

        # consensus time-in-range family (sample fractions)
        :TIR => time_in_range(trace, Float64(lo), Float64(hi); kw...),
        :TAR => time_above_range(trace, Float64(hi); kw...),
        :TBR => time_below_range(trace, Float64(lo); kw...),
        :TAR_level2 => time_above_range(trace, Float64(hi2); kw...),
        :TBR_level2 => time_below_range(trace, Float64(lo2); kw...),

        # level and variability
        :mean_glucose => mean_glucose(trace; kw...),
        :sd => glucose_sd(trace; kw...),
        :cv_percent => coefficient_of_variation(trace; kw...),
        :gmi => gmi(trace; kw...),
        :mage => mage(trace; kw...),
        :conga => conga(trace, conga_hours; kw...),
        :j_index => j_index(trace; kw...),
        :m_value => m_value(trace, m_target_mgdl; kw...),

        # Risk (Kovatchev). GUARDED: the transform takes log(g) and throws a
        # DomainError on non-positive glucose — which faithful Hovorka is
        # EXPECTED to produce under aggressive insulin, since its EGP term is
        # unbounded as published and we reproduce that deliberately. Inside a
        # tuning loop an unguarded call turns "this parameter vector left the
        # physical domain" into a crash instead of a bad score, which is how
        # the autotuner first failed. NaN is dropped by `numeric_metrics`, so
        # the objective simply does not weight risk for such a run — while
        # out_of_range, time_below and the error integrals still penalise it
        # properly.
        :lbgi => _risk_or_nan(() -> lbgi(trace; source = source), g),
        :hbgi => _risk_or_nan(() -> hbgi(trace; source = source), g),

        # control-theoretic — these discriminate when TIR saturates
        :iae => iae(trace, tgt; kw...),
        :ise => ise(trace, tgt; kw...),
        :itae => itae(trace, tgt; kw...),
        :auc_above => auc_above(trace, Float64(hi); kw...),
        :auc_below => auc_below(trace, Float64(lo); kw...),
        :overshoot => overshoot(trace, tgt; kw...),
        :rise_time => rise_time(trace, tgt; kw...),
        :final_glucose => isempty(g) ? NaN : g[end],
        :peak_glucose => isempty(g) ? NaN : maximum(g),
        :nadir_glucose => isempty(g) ? NaN : minimum(g),

        # effort — a glycemic number without this is not comparable
        :total_insulin => total_insulin(trace),
    )
end

# ─────────────────────────────────────────────────────────────────────────
# Glycemia Risk Index (GRI)
#
# Klonoff et al. 2022, J Diabetes Sci Technol 17:1226-1242,
# doi:10.1177/19322968221085273 — `klonoffGlycemia2022`.
#
# Derivation and the unverified-weights argument: tex/main.tex [TEX:gri]
#
# A composite of the five Ambulatory Glucose Profile time-in-zone
# percentages, regressed against the rankings of 330 experienced clinicians
# over 225 CGM tracings (r = 0.95 against those rankings). It is the
# newest composite in this suite and the only one calibrated against
# expert judgement rather than defined by convention.
#
# ═════════════════════════════════════════════════════════════════════════
# THE WEIGHTS BELOW ARE UNVERIFIED
#
# The paper's abstract establishes the STRUCTURE and that is all it
# establishes: two components, one hypoglycemic and one hyperglycemic; each
# gives "greater weight to very low-glucose than to low-glucose" and
# likewise for very high vs high; the two combine into a single index and
# display on a grid divided into five quintile zones.
#
# The NUMERIC COEFFICIENTS are not in the abstract and the full text was
# not available when this was written. The values below are the commonly
# cited ones and they are NOT confirmed against the source. Check them
# before any reported GRI leaves this repository.
#
# Consequences of that, deliberately chosen:
#   * GRI is NOT included in `metrics_report`'s default output. Every other
#     metric here is; this one must be asked for by name, so an unverified
#     number cannot drift into a results table by being present in a dict
#     someone iterated.
#   * The weights are named constants rather than literals, so verifying
#     them is a one-line edit and a grep finds every use.
#
# This mirrors the treatment of the Hovorka `x1*Q1` mass-balance term: the
# reasoning is recorded, the change is usable, and the fact that nobody has
# checked it against the source is stated where it cannot be missed.

"""Zone boundaries in mg/dL, from the Ambulatory Glucose Profile consensus."""
const GRI_VERY_LOW_MGDL  = 54.0
const GRI_LOW_MGDL       = 70.0
const GRI_HIGH_MGDL      = 180.0
const GRI_VERY_HIGH_MGDL = 250.0

"""
GRI component weights. **UNVERIFIED** — see the block above. The ordering
`very_low > low` and `very_high > high` IS established by the abstract; the
magnitudes are not.
"""
const GRI_W_VERY_LOW  = 3.0
"""Weight on time below range but not severely. **UNVERIFIED** — see `GRI_W_VERY_LOW`."""
const GRI_W_LOW       = 2.4
"""Weight on time severely above range. **UNVERIFIED** — see `GRI_W_VERY_LOW`."""
const GRI_W_VERY_HIGH = 1.6
"""Weight on time above range but not severely. **UNVERIFIED** — see `GRI_W_VERY_LOW`."""
const GRI_W_HIGH      = 0.8

"""
    gri_zones(trace; source = :y, observable = nothing) -> NamedTuple

Percentage of time in each of the four GRI risk zones, plus time in range.
Returned separately from the index because the components are what the
paper says are actionable — the single number is a summary, the zones are
what a clinician changes therapy on.

Units are resolved from the trace's model and converted to mg/dL, so this
is correct for a Hovorka (mmol/L) trace and a Bergman (mg/dL) one alike.
"""
function gri_zones(trace::SimulationTrace; source::Symbol = :y,
                    observable::Union{Symbol,Nothing} = nothing)
    g = _glucose_series(trace, source; observable = observable)
    mg = to_mgdl(g, trace_glucose_units(trace))
    n = length(mg)
    n == 0 && throw(ArgumentError("empty glucose series"))
    pct(f) = 100.0 * count(f, mg) / n
    return (very_low  = pct(v -> v < GRI_VERY_LOW_MGDL),
            low       = pct(v -> GRI_VERY_LOW_MGDL <= v < GRI_LOW_MGDL),
            in_range  = pct(v -> GRI_LOW_MGDL <= v <= GRI_HIGH_MGDL),
            high      = pct(v -> GRI_HIGH_MGDL < v <= GRI_VERY_HIGH_MGDL),
            very_high = pct(v -> v > GRI_VERY_HIGH_MGDL))
end

"""
    gri(trace; source = :y, observable = nothing) -> NamedTuple

Glycemia Risk Index and its two components \\cite{klonoffGlycemia2022}.

Returns `(gri, hypo_component, hyper_component, zones)`. The components are
reported alongside the index because the paper is explicit that they
"should be calculated and displayed separately" — they are actionable in
opposite directions, and a single number that is worse can mean either more
hypoglycemia or more hyperglycemia, which call for opposite responses.

`gri` is clamped to [0, 100]: it is a percentile-like score, and the linear
combination can exceed 100 for a tracing worse than anything in the
calibration set.

**The weights are unverified — see the block above `GRI_W_VERY_LOW`.** This
is deliberately absent from `metrics_report` so it cannot enter a results
table without being asked for.
"""
function gri(trace::SimulationTrace; source::Symbol = :y,
              observable::Union{Symbol,Nothing} = nothing)
    z = gri_zones(trace; source = source, observable = observable)
    hypo  = GRI_W_VERY_LOW  * z.very_low  + GRI_W_LOW  * z.low
    hyper = GRI_W_VERY_HIGH * z.very_high + GRI_W_HIGH * z.high
    return (gri = clamp(hypo + hyper, 0.0, 100.0),
            hypo_component = hypo, hyper_component = hyper, zones = z)
end


# ── CVGA GRID BOUNDARIES ─────────────────────────────────────────────────
#
# Moved out of visualization/plotting.jl 2026-08-21. These are plain
# numbers -- the clinical Control-Variability Grid boundaries -- and lived
# next to the drawing code only because that is where the grid is rendered.
# With plotting behind an extension they have to be in the core, or the
# package exports two names that resolve to nothing without Plots.
#
# Exported deliberately: a caller reconstructing a CVGA plot in another
# language needs the same boundaries, and the trace read-back API cannot
# supply what the package does not hold.
"""
    CVGA_MIN_BREAKS

Lower-axis boundaries of the Control-Variability Grid, in mmol/L. The
published grid is defined in mg/dL; converted once here so no call site
divides by 18.0182.
"""
const CVGA_MIN_BREAKS = [110.0, 90.0, 70.0, 50.0] ./ 18.0182
"""
    CVGA_MAX_BREAKS

Upper-axis boundaries of the Control-Variability Grid, in mmol/L.
"""
const CVGA_MAX_BREAKS = [110.0, 180.0, 300.0, 400.0] ./ 18.0182

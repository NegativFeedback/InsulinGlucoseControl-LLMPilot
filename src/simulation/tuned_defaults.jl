# src/simulation/tuned_defaults.jl
#
# Per-model tuned defaults.
#
# ═════════════════════════════════════════════════════════════════════════
# THE PROBLEM THIS EXISTS TO FIX (found 2026-08-04)
#
# Controller gain defaults were SINGLE SCALARS baked into constructor
# signatures — `Q_cost = 1.9, R_cost = 0.0024` on NMPC and sMPC,
# `0.599 / 0.0968` on tube MPC — produced by the since-deleted
# `scripts/tune_defaults.jl`, which tuned against ONE model:
#
#     const MODEL = baked_hovorka((BW = 70.0,))
#
# Those numbers were then applied to every model. Nothing in `src/control/`
# or `src/estimation/` references `glucose_units` at all, so nothing
# adapted.
#
# Hovorka reports glucose in mmol/L; Bergman and the UVA/Padova
# reproduction report mg/dL. A quadratic stage cost weights the SQUARE of
# a glucose error, so the same `Q_cost` produces an effective weight
# differing by
#
#     (18.0156)^2 = 324.6x
#
# between the two unit systems — before considering that the setpoint
# itself differs by 18x (6.0 vs ~110). A "tuned" default carried across
# that boundary is not merely suboptimal; it is a different controller.
#
# ═════════════════════════════════════════════════════════════════════════
# WHAT THIS PROVIDES
#
# A registry keyed by (component, model key). `tuned_defaults` returns the
# entry or `nothing`, and returning `nothing` is deliberate: an untuned
# combination must be visibly untuned, not silently handed another model's
# numbers. That silent hand-off is the bug above.
#
# Entries are produced by `scripts/tune_matrix.jl` and carry their own
# provenance — objective weights, budget, date — because a gain without
# the objective that produced it cannot be evaluated or reproduced.

"""
    TunedEntry

A tuned parameter set together with everything needed to judge it.

    params      :: NamedTuple                — the tuned values
    model_key   :: Symbol                    — which plant they were tuned against
    component   :: Symbol                    — which controller/estimator
    objective   :: Dict{Symbol,Float64}      — the metric weighting optimised
    score       :: Float64                   — objective value attained
    baseline    :: Float64                   — objective value at the prior defaults
    method      :: Symbol
    n_runs      :: Int                       — seeded scenarios per evaluation
    iterations  :: Int
    tspan       :: Tuple{Float64,Float64}
    date        :: String
    provenance  :: Symbol                    — :tuned | :baseline | :placeholder | :inherited

`objective` and `baseline` are fields rather than commentary. A tuned gain
is only meaningful relative to the objective that produced it, and only
useful if it beat what it replaced. LOWER SCORES ARE BETTER: the objective
is a weighted sum of costs (`out_of_range`, `time_below`, `iae`,
`total_insulin`), so `score > baseline` means the tuner found nothing and
`register_tuned!` refuses the entry.

The boundary is `<=`, not `<`, so an exact tie IS installed. That is not a
rounding concession — a tie means the tuner re-derived the incumbent, which
is worth recording with its measured score rather than discarding. See
`provenance = :baseline` below.

`provenance = :baseline` marks a MEASURED but UNIMPROVED default: the
tuner ran this combination and found nothing better than its starting
point, so the starting point is installed along with the score it actually
achieved. This is distinct from `:placeholder`, which is an unmeasured
literal. The distinction matters because "tuning did not help here" and
"nobody has tuned this" look identical in a registry that records only
improvements — which is why every combination now gets an entry.

`provenance = :inherited` marks a value copied from another model's tune.
Nothing produces one automatically; it exists so that if a deliberate
hand-off is ever made it is recorded as such rather than indistinguishable
from a real result.
"""
struct TunedEntry
    params::NamedTuple
    model_key::Symbol
    component::Symbol
    objective::Dict{Symbol,Float64}
    score::Float64
    baseline::Float64
    method::Symbol
    n_runs::Int
    iterations::Int
    tspan::Tuple{Float64,Float64}
    date::String
    provenance::Symbol
end

"""
    TUNED_DEFAULTS :: Dict{Tuple{Symbol,Symbol},TunedEntry}

Keyed by `(component, model_key)`. Populated at load from the generated
`tuned_values.jl` when present.
"""
const TUNED_DEFAULTS = Dict{Tuple{Symbol,Symbol},TunedEntry}()

"""
    model_key(model) -> Symbol

The registry key for a model: its registered name, independent of patient
parameters.

Patient parameters are deliberately NOT part of the key. Gains tuned for a
70 kg patient are a reasonable starting point for a 90 kg one; gains tuned
in mmol/L are not a starting point at all for a mg/dL model. The key
therefore separates on the axis that changes the units and the state
scaling — the model — not on the axis that merely shifts them.
"""
function model_key(model::AbstractModel)
    # MODEL_REGISTRY is a Vector{ModelSpec}; match on the state-name vector,
    # which is the identity that survives baking. Matching on the concrete
    # type does not work: every baked model is a `BakedModel`, so all three
    # would collapse to one key — which is precisely the confusion this
    # registry exists to prevent.
    # MATCHED ON REGISTRY METADATA, not by constructing each spec's model.
    #
    # This used to build every spec's SYMBOLIC model and compare state
    # names. That broke when the symbolic path became an extension:
    # `spec.system` is always `nothing` in the core, so the loop skipped
    # every entry and every baked model fell through to the fallback --
    # `:bakedmodel_mmoll` for all three, which is exactly the collapse this
    # registry exists to prevent.
    #
    # `state_scales` is keyed by state name and lives in the core, so the
    # comparison needs no model construction at all. Sets rather than
    # ordered vectors because a Dict has no order; the three models have
    # disjoint state sets (10 / 3 / 12), so a set match identifies them
    # uniquely. This is also strictly cheaper -- see the note in
    # baked_model.jl objecting to a registry walk that builds models.
    sn = Set(state_names(model))
    for spec in MODEL_REGISTRY
        Set(keys(spec.state_scales)) == sn && return spec.name
    end
    # Fall back to a units-qualified type name rather than a bare one, so an
    # unregistered model at least cannot share a key across unit systems.
    return Symbol(lowercase(String(nameof(typeof(model)))), "_", glucose_units(model))
end

"""
    tuned_defaults(component::Symbol, model) -> Union{TunedEntry,Nothing}

The tuned entry for this component against this model, or `nothing`.

RETURNS `nothing` RATHER THAN A FALLBACK. Substituting another model's
gains is exactly the defect this registry was built to remove, so the
absence is reported and the caller decides. `default_params` applies the
constructor's own literal defaults in that case, which are at least
honestly untuned.
"""
tuned_defaults(component::Symbol, model::AbstractModel) =
    get(TUNED_DEFAULTS, (component, model_key(model)), nothing)

"""
    register_tuned!(entry::TunedEntry)

Insert or replace an entry. Refuses an entry that did not beat its own
baseline, since installing it would make the defaults worse by the very
objective used to choose them.
"""
function register_tuned!(entry::TunedEntry)
    entry.score <= entry.baseline || throw(ArgumentError(
        "refusing to register $(entry.component) for $(entry.model_key): " *
        "tuned score $(entry.score) is worse than the baseline " *
        "$(entry.baseline). The tuner found nothing; keep the existing " *
        "defaults rather than installing a regression."))
    TUNED_DEFAULTS[(entry.component, entry.model_key)] = entry
    return entry
end

"""
    tuned_summary(io = stdout)

Print the registry: what is tuned, against which model, and by how much it
improved. Combinations with no entry are listed as untuned rather than
omitted, so the gaps are visible.
"""
function tuned_summary(io::IO = stdout)
    isempty(TUNED_DEFAULTS) && return println(io,
        "No tuned defaults registered. Run scripts/tune_matrix.jl.")
    comps = sort(unique(first.(keys(TUNED_DEFAULTS))))
    models = sort(unique(last.(keys(TUNED_DEFAULTS))))
    println(io, rpad("component", 22), join(rpad.(String.(models), 22)))
    for c in comps
        print(io, rpad(String(c), 22))
        for m in models
            e = get(TUNED_DEFAULTS, (c, m), nothing)
            print(io, rpad(e === nothing ? "— untuned" :
                  "$(round(100*(1 - e.score/e.baseline); digits=1))% better", 22))
        end
        println(io)
    end
    return nothing
end

"""
    tuned_or(component::Symbol, model, key::Symbol, fallback)

The tuned value for `key`, or `fallback` when this component/model pair has
no tuned entry (or the entry lacks that key).

# WHY CONSTRUCTORS CALL THIS RATHER THAN HARDCODING A LITERAL

The registry existed with five populated entries and **nothing consulted
it**: every constructor used its own literal default, so the tuning results
committed to this repository had no effect unless a caller looked them up
and passed them by hand. That is a tuned default in name only.

Routing the literals through here means the minimum call
`NMPCController(model, 6, 5.0, 6.0)` uses the gains that were actually
tuned for that model, and an explicit argument still wins. The literal
survives as the fallback for a model with no entry, which is the honest
answer — see `tuned_defaults` for why nothing is substituted across models.

`PROVENANCE IS RECOVERABLE`: ask `tuned_defaults(component, model)` whether
a value came from tuning or from the fallback. A run that reports its gains
should report which.
"""
function tuned_or(component::Symbol, model::AbstractModel, key::Symbol, fallback)
    e = tuned_defaults(component, model)
    e === nothing && return fallback
    return haskey(e.params, key) ? getproperty(e.params, key) : fallback
end

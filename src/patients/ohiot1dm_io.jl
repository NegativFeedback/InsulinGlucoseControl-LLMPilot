# src/patients/ohiot1dm_io.jl
#
# OhioT1DM ingestion and its unit conversions:  tex/main.tex [TEX:ohio]
#
# OhioT1DM: real patient time-series (CGM, insulin, meals, exercise logs).
# This is the primary data source for now (not Wilinska 2010, which is a
# published synthetic-cohort parameter-distribution table for generating
# virtual patients, not real trial data — worth adding later since it's
# just enumerable distributions from a paper table, but a separate
# concern from this loader).
#
#
# load_ohiot1dm(path) -> Vector{Patient}   — STUB. Needs a decision on how
# raw .xml records map into `Patient.model_params`/`initial_state` (this
# is the per-patient IC-solving step flagged in the original five-branch
# test suite discussion) and into a `DisturbanceProfile`.

# ── LITERATURE (canonical sources for the manual refactor) ───────────
#   [@marlingOhioT1DM2021]   the dataset paper — record structure, cohort,
#                            and known gaps/artifacts. Read before writing
#                            the .xml parser, not after.
#   [@wilinskaSimulation2010] the synthetic-cohort parameter distributions
#                            referred to above, for the later virtual-
#                            patient path
#   [@zhaoChinese2023a]      a second public T1D dataset, if a second
#                            real-data source is ever wanted
#
# For per-patient parameter fitting from these records, the identifiability
# question decides which parameters can carry a point estimate at all —
# see dual_control/oed_fim.jl.
# ══ IMPLEMENTED WITHOUT THE DATA. READ BEFORE TRUSTING IT ════════════
#
# No OhioT1DM file was available while this was written — deliberately, to
# keep patient data out of the development loop. The schema below comes from
# the dataset publication, NOT from validating against a real record.
# Concretely:
#   * element and attribute NAMES are the most likely thing to be wrong;
#   * the timestamp format is documented as dd-mm-yyyy HH:MM:SS, but
#     day/month ordering silently parses wrong rather than failing;
#   * the 2018-vs-2020 wearable difference is handled STRUCTURALLY (unknown
#     blocks are kept, not rejected), which limits the damage from a wrong
#     guess without removing it.
#
# `validate_ohio_record` exists to be run the FIRST time a real file is
# loaded: it reports what was found against what was expected, so a schema
# mismatch surfaces as a readable diff instead of an empty parse.
#
# NO XML DEPENDENCY. Records are flat <event/> elements inside named blocks
# — no nesting, namespaces or entities — so a real XML parser buys little
# and costs a dependency in a package that already declines `using
# ControlSystems` on namespace grounds. If the true schema needs genuine XML
# handling, that is a reason to add EzXML then, not to have started with it.
#
# UNITS: OhioT1DM glucose is mg/dL and insulin is U, NOT the mU/min Hovorka
# takes. Conversion is the CALLER's job and deliberately not done here —
# bolus-to-rate depends on a delivery window and basal is U/hr, so guessing
# produces a plausible number in the wrong units.

"""Cohort IDs by release. 2020 ADDS to 2018; it does not replace it."""
const OHIO_2018_PATIENTS = (559, 563, 570, 575, 588, 591)
"""Patient IDs in the 2020 OhioT1DM release. Additive to 2018, not a replacement."""
const OHIO_2020_PATIENTS = (540, 544, 552, 567, 584, 596)

"""`dd-mm-yyyy HH:MM:SS` — DAY FIRST, the most dangerous field in the file."""
const OHIO_TIMESTAMP_FORMAT = "dd-mm-yyyy HH:MM:SS"

"""
    OHIO_KNOWN_BLOCKS

Blocks with an assumed schema. Anything else is still parsed and listed in
`unknown_blocks` — the 2018 release uses a Basis Peak band (`basis_*`) and
2020 an Empatica Embrace for some patients, so unfamiliar blocks are
expected rather than exceptional.
"""
const OHIO_KNOWN_BLOCKS = (
    "glucose_level", "finger_stick", "basal", "temp_basal", "bolus", "meal",
    "sleep", "work", "stressors", "hypo_event", "illness", "exercise",
    "basis_heart_rate", "basis_gsr", "basis_skin_temperature",
    "basis_air_temperature", "basis_steps", "basis_sleep", "acceleration")

"""
    OhioRecord

One patient's parsed record. Blocks stay as raw `(name => rows)` string
maps rather than typed structs: which blocks matter depends on the study,
and an unrecognised block should survive rather than be dropped.
"""
struct OhioRecord
    id::String
    weight::Union{Float64,Nothing}
    insulin_type::Union{String,Nothing}
    blocks::Dict{String,Vector{Dict{String,String}}}
    unknown_blocks::Vector{String}
end

"""
    parse_attributes(tag) -> Dict{String,String}

Every `name="value"` pair in a tag. Values stay STRINGS: the schema is
unverified, and eager conversion turns an unexpected field into a parse
error rather than data the caller can inspect.
"""
parse_attributes(tag::AbstractString) =
    Dict{String,String}(m.captures[1] => m.captures[2]
                        for m in eachmatch(r"(\w+)\s*=\s*\"([^\"]*)\"", tag))

"""
    parse_ohio_xml(xml::AbstractString) -> OhioRecord

Parse one record from XML TEXT, not a path. Split from `load_ohio_patient`
so the parser is testable WITHOUT patient data — which is the only way it
could be exercised at all here.
"""
function parse_ohio_xml(xml::AbstractString)
    pm = match(r"<patient\b([^>]*)>", xml)
    pm === nothing && throw(ArgumentError(
        "no <patient> element. Either this is not an OhioT1DM record, or the schema " *
        "differs from the one assumed here — run validate_ohio_record and see the header."))
    attrs = parse_attributes(pm.captures[1])
    blocks = Dict{String,Vector{Dict{String,String}}}()
    unknown = String[]
    for bm in eachmatch(r"<(\w+)>\s*((?:<event\b[^>]*/>\s*)*)</\1>", xml)
        name = bm.captures[1]
        name == "patient" && continue
        blocks[name] = [parse_attributes(em.captures[1])
                        for em in eachmatch(r"<event\b([^>]*)/>", bm.captures[2])]
        name in OHIO_KNOWN_BLOCKS || push!(unknown, name)
    end
    return OhioRecord(get(attrs, "id", "unknown"),
                      haskey(attrs, "weight") ?
                          tryparse(Float64, attrs["weight"]) : nothing,
                      get(attrs, "insulin_type", nothing), blocks, unknown)
end

"""
    parse_ohio_timestamp(s) -> Float64

Minutes since the Unix epoch. Minutes because the rest of the package is in
minutes; an absolute origin so records from different files stay comparable
(`ohio_glucose_series` re-bases to zero).

Day-first is partially enforced by rejecting a first field above 31. Only
partial: `05-03` is valid under both conventions and cannot be caught here.
"""
function parse_ohio_timestamp(s::AbstractString)
    m = match(r"^\s*(\d{1,2})-(\d{1,2})-(\d{4})\s+(\d{1,2}):(\d{2}):(\d{2})", s)
    m === nothing && throw(ArgumentError(
        "timestamp \"$s\" does not match $OHIO_TIMESTAMP_FORMAT"))
    d, mo, y, h, mi, sec = parse.(Int, m.captures)
    d <= 31 || throw(ArgumentError(
        "timestamp \"$s\" has $d in the DAY position; OhioT1DM is day-first. If this " *
        "file is month-first, every record in it is being misread."))
    dt = Dates.DateTime(y, mo, d, h, mi, sec)
    return Dates.value(Dates.Minute(dt - Dates.DateTime(1970, 1, 1)))
end

"""
    ohio_glucose_series(rec) -> (t_minutes_from_start, glucose_mgdl)

Sorted and re-based to zero. GAPS ARE NOT FILLED — OhioT1DM has documented
sensor gaps, and interpolating them manufactures data a metric would then
treat as real.
"""
function ohio_glucose_series(rec::OhioRecord; block::AbstractString = "glucose_level")
    haskey(rec.blocks, block) || throw(ArgumentError(
        "record $(rec.id) has no <$block>; it has $(sort(collect(keys(rec.blocks))))"))
    rows = rec.blocks[block]
    isempty(rows) && return (Float64[], Float64[])
    ts = [parse_ohio_timestamp(r["ts"]) for r in rows]
    gs = [parse(Float64, r["value"]) for r in rows]
    p = sortperm(ts)
    return (ts[p] .- ts[p][1], gs[p])
end

"""
    ohio_time_origin(rec) -> Float64

The record's zero: the first CGM timestamp, in minutes since the epoch.

EVERY series derived from a record must share this origin. `t = 0` in a
meal profile and `t = 0` in a glucose series meaning different instants
puts meals at the wrong point in the simulation, which a plot of the run
will not obviously reveal — glucose still rises after a meal, just not
after the right one.
"""
function ohio_time_origin(rec::OhioRecord; block::AbstractString = "glucose_level")
    haskey(rec.blocks, block) && !isempty(rec.blocks[block]) || throw(ArgumentError(
        "record $(rec.id) has no <$block> to take a time origin from"))
    return minimum(parse_ohio_timestamp(r["ts"]) for r in rec.blocks[block])
end

"""
    ohio_meals(rec; carb_to_mmol, duration, origin) -> DisturbanceProfile

Meals as a profile, converting GRAMS to mmol (180.156 g/mol). The factor is
a keyword, not a constant, because `MealSignal.carb_mass` is documented as
mmol while OhioT1DM records grams — a mismatch that already caused a 10x
error once here. Meal DURATION is not recorded; the assumption is yours.

`start_time` is the recorded timestamp re-based to `ohio_time_origin`, so
meals land on the same clock as `ohio_glucose_series`.

BUG FIXED 2026-08-03 — FOR REVIEW. The first version of this function
called `MealSignal(mass, duration)`, whose two-argument form is
`MealSignal(carb_mass, start_time; duration)`. Every meal therefore
started at t = `duration` (15 min by default) and the recorded timestamps
were discarded entirely: a day of meals collapsed onto one instant. It
survived because the test asserted only `carb_mass`. Surfaced when the
off-policy counterfactual began replaying this profile as the exogenous
input, where meal TIMING is the whole point.
"""
function ohio_meals(rec::OhioRecord; carb_to_mmol::Real = 1000 / 180.156,
                     duration::Real = 15.0, block::AbstractString = "meal",
                     origin::Union{Real,Nothing} = nothing)
    haskey(rec.blocks, block) || return DisturbanceProfile(MealSignal[])
    t0 = origin === nothing ? ohio_time_origin(rec) : Float64(origin)
    meals = MealSignal[]
    for r in rec.blocks[block]
        haskey(r, "carbs") || continue
        c = tryparse(Float64, r["carbs"])
        (c === nothing || c <= 0) && continue
        ts = haskey(r, "ts") ? r["ts"] : get(r, "ts_begin", nothing)
        ts === nothing && continue
        push!(meals, MealSignal(c * carb_to_mmol, parse_ohio_timestamp(ts) - t0;
                                duration = Float64(duration)))
    end
    sort!(meals; by = m -> m.start_time)
    return DisturbanceProfile(meals)
end

"""
    ohio_insulin_series(rec, t; u_per_unit, bolus_duration, origin) -> Vector{Float64}

The behavior policy's ACTIONS: basal plus bolus, as an insulin rate on the
sample grid `t`, in mU/min — the units Hovorka's `U_i` carries.

## Why this exists now and did not before

The header states that unit conversion is the caller's job because
bolus-to-rate needs a delivery window and basal is U/hr, "so guessing
produces a plausible number in the wrong units". That reasoning stands,
which is why every conversion here is an explicit argument rather than a
buried constant:

  * `u_per_unit = 1000` — mU per international unit;
  * basal `value` is U/HR, so it becomes `value * u_per_unit / 60` mU/min
    and is held until the next basal event (basal is a rate that persists,
    not an impulse);
  * a bolus is a DOSE in U, not a rate. Spreading it over `bolus_duration`
    minutes is a modelling choice, stated here and adjustable. A shorter
    window is a taller, briefer spike of the same total mass.

`temp_basal` OVERRIDES basal for its interval where present, which is what
the field means clinically — adding the two would double-count.

The total delivered mass is what a counterfactual is compared against, so
`total_insulin` on the resulting trace is meaningful only if this
conversion is right for the file at hand. Check it against a record's
known daily dose before trusting a comparison.
"""
function ohio_insulin_series(rec::OhioRecord, t::AbstractVector{<:Real};
                              u_per_unit::Real = 1000.0,
                              bolus_duration::Real = 5.0,
                              origin::Union{Real,Nothing} = nothing)
    n = length(t)
    u = zeros(Float64, n)
    n == 0 && return u
    t0 = origin === nothing ? ohio_time_origin(rec) : Float64(origin)

    # Basal: a persisting rate. Sorted, then held forward from each event.
    basal = Tuple{Float64,Float64}[]
    for r in get(rec.blocks, "basal", Dict{String,String}[])
        (haskey(r, "ts") && haskey(r, "value")) || continue
        v = tryparse(Float64, r["value"])
        v === nothing && continue
        push!(basal, (parse_ohio_timestamp(r["ts"]) - t0, v * u_per_unit / 60))
    end
    sort!(basal; by = first)
    for (i, ti) in enumerate(t)
        idx = 0
        for (j, (bt, _)) in enumerate(basal)
            bt <= ti ? (idx = j) : break
        end
        idx > 0 && (u[i] = basal[idx][2])
    end

    # temp_basal overrides for its interval rather than adding to it.
    for r in get(rec.blocks, "temp_basal", Dict{String,String}[])
        (haskey(r, "ts_begin") && haskey(r, "ts_end") && haskey(r, "value")) || continue
        v = tryparse(Float64, r["value"])
        v === nothing && continue
        a = parse_ohio_timestamp(r["ts_begin"]) - t0
        b = parse_ohio_timestamp(r["ts_end"]) - t0
        rate = v * u_per_unit / 60
        for (i, ti) in enumerate(t)
            a <= ti <= b && (u[i] = rate)
        end
    end

    # Bolus: a dose spread over a window, ADDED on top of basal.
    dur = Float64(bolus_duration)
    dur > 0 || throw(ArgumentError("bolus_duration must be positive, got $dur"))
    for r in get(rec.blocks, "bolus", Dict{String,String}[])
        haskey(r, "dose") || continue
        d = tryparse(Float64, r["dose"])
        (d === nothing || d <= 0) && continue
        ts = haskey(r, "ts_begin") ? r["ts_begin"] : get(r, "ts", nothing)
        ts === nothing && continue
        a = parse_ohio_timestamp(ts) - t0
        rate = d * u_per_unit / dur
        for (i, ti) in enumerate(t)
            a <= ti < a + dur && (u[i] += rate)
        end
    end
    return u
end

"""
    ohio_trace(rec) -> SimulationTrace

The CGM record as a trace, so every metric and plot applies to real data
unchanged.

`x`, `x̂`, `P` and `model` are all `nothing`: a real patient has no ground
truth, estimate, covariance or model. That is exactly the case
`metrics(...; source = :x)` and `estimator_report` are documented to refuse
— and why they refuse rather than returning zero. Units are mg/dL, so score
against 70-180, not 3.9-10.0.
"""
ohio_trace(rec::OhioRecord; label::AbstractString = "ohio-$(rec.id)",
            observable::Symbol = :G_t) =
    (ts = ohio_glucose_series(rec);
     SimulationTrace(collect(ts[1]), Dict(observable => collect(ts[2])),
                     nothing, nothing, nothing, nothing, nothing,
                     String(label), :ohiot1dm))

"""
    ohio_patient(rec, initial_state; model_params) -> Patient

Carries the recorded body weight. `initial_state` CANNOT be derived here:
mapping a CGM record onto a full state vector is the per-patient
initial-condition problem, it needs a model, and for Hovorka the insulin and
gut compartments are unobserved. Taken as an argument rather than invented.
"""
ohio_patient(rec::OhioRecord, initial_state::Vector{Float64};
              model_params::NamedTuple = NamedTuple()) =
    Patient(rec.id,
            rec.weight === nothing ? model_params : merge((BW = rec.weight,), model_params),
            copy(initial_state), :ohiot1dm)

"""Read and parse one `.xml`. Thin wrapper; the split keeps the parser testable."""
load_ohio_patient(path::AbstractString) = parse_ohio_xml(read(path, String))

"""
    validate_ohio_record(rec) -> NamedTuple

What was found versus what this parser expected. RUN THIS on the first real
file. Reports rather than asserts, because a schema written from a
publication is likely to be wrong somewhere and the useful response is a
readable diff, not an exception saying only that something was empty.
"""
function validate_ohio_record(rec::OhioRecord)
    found = sort(collect(keys(rec.blocks)))
    counts = Dict(b => length(rec.blocks[b]) for b in found)
    ts_ok = try
        haskey(rec.blocks, "glucose_level") && !isempty(rec.blocks["glucose_level"]) &&
            (parse_ohio_timestamp(rec.blocks["glucose_level"][1]["ts"]); true)
    catch; false end
    n = tryparse(Int, rec.id)
    return (id = rec.id, weight = rec.weight, blocks_found = found, row_counts = counts,
            missing_core_blocks = [b for b in ("glucose_level","basal","bolus","meal")
                                   if !haskey(rec.blocks, b)],
            empty_blocks = [b for b in found if counts[b] == 0],
            unknown_blocks = rec.unknown_blocks, timestamp_parses = ts_ok,
            cohort = n in OHIO_2018_PATIENTS ? :ohio2018 :
                     n in OHIO_2020_PATIENTS ? :ohio2020 : :unrecognised)
end

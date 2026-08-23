# src/units/unit_system.jl
#
# Unit systems, per-model unit flags, and conversion AT INTERFACES.
#
# Unit systems and the interface-conversion rule:
#   tex/main.tex [TEX:unit-systems]
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THIS EXISTS, AND WHAT IT REPLACES
#
# Units were previously tracked as a bare `Symbol` per model
# (`glucose_units(m) === :mmoll`) with free functions to convert glucose
# (`to_mmoll`, `mgdl_to_mmol`). That was enough while every conversion
# happened inside one model's own pipeline, and it stopped being enough the
# moment two models had to meet: a Bergman DESIGN model (mg/dL) driving a
# Hovorka PLANT (mmol/L).
#
# The failure mode there is not an error. It is a controller with
# `target_glucose = 6.0` meaning 6.0 mg/dL against a plant reading mmol/L —
# profound hypoglycaemia, delivered confidently, with nothing to detect it
# because the two models never previously met in the same call.
#
# GLUCOSE WAS NEVER THE ONLY QUANTITY. Insulin is carried in mU/min by
# Hovorka and in international units by every clinical therapy setting; that
# mismatch produced a thousandfold dosing error in `BasalBolusController`
# earlier, found only because two runs differed by 0.04 mmol/L when they
# should have differed visibly. A units system that covers glucose alone
# would have missed it, so this one carries both.
#
# ═════════════════════════════════════════════════════════════════════════
# THE RULE: CONVERT AT INTERFACES, NEVER INSIDE A MODEL
#
# A model computes in its own units, start to finish. Conversion happens
# where two components with different systems meet, and nowhere else.
# Converting inside a model would mean its equations no longer match the
# paper they were transcribed from, which is the property the whole
# fidelity split rests on.

"""
    GlucoseUnit

Glucose concentration units: `MMOL_PER_L` or `MG_PER_DL`.

Represented as singleton types rather than symbols so a wrong unit is a
METHOD ERROR at the call site rather than a silently accepted symbol. The
symbol form (`:mmoll`, `:mgdl`) is retained throughout the package for
compatibility and converts freely — see `glucose_unit`.
"""
abstract type GlucoseUnit end

"""Millimoles per litre. The SI-adjacent convention, used by Hovorka here."""
struct MmolPerL <: GlucoseUnit end

"""Milligrams per decilitre. Used by Bergman and UVA/Padova here."""
struct MgPerDl <: GlucoseUnit end

"""
    InsulinUnit

Insulin units: `MilliUnitsPerMin`, `UnitsPerMin`, or `InternationalUnits`
(a QUANTITY, not a rate).

THE RATE/QUANTITY DISTINCTION IS THE POINT. A bolus is a quantity in
international units; a basal is a rate. Delivering a 4 U bolus over one
five-minute tick is 800 mU/min, and writing the quantity where the rate
belongs is exactly the error that made every bolus a thousandth of its
correct size. Giving them different types makes that mistake expressible
only on purpose.
"""
abstract type InsulinUnit end

"""Milliunits per minute — Hovorka's `U_i` channel."""
struct MilliUnitsPerMin <: InsulinUnit end

"""International units per minute."""
struct UnitsPerMin <: InsulinUnit end

"""International units, a QUANTITY. Clinical therapy settings are in these."""
struct InternationalUnits <: InsulinUnit end

"""
Picomoles per kilogram per minute -- the UVA/Padova infusion channel.

BODY-WEIGHT DEPENDENT, which is why it is its own type. Converting to or
from any per-minute insulin RATE needs the subject's mass, exactly as
crossing between a quantity and a rate needs `dt`. Refusing rather than
defaulting is the same discipline for the same reason: the wrong body
weight here is a silent dosing error, and this channel already produced one
(a weight-rule basal in mU/min delivered unchanged was ~57x too much).

The molar conversion is the standard 1 U = 6000 pmol, so 1 mU = 6 pmol.
"""
struct PmolPerKgPerMin <: InsulinUnit end

"""Picomoles per unit of insulin: 1 U = 6000 pmol, so 1 mU = 6 pmol."""
const PMOL_PER_MILLIUNIT = 6.0

"""
    UnitSystem(glucose, insulin)

The units a component works in. Every model carries one; see
`unit_system`.

Two components with different systems must convert where they meet — see
`convert_value` and `DesignPlantBridge`.
"""
struct UnitSystem{G<:GlucoseUnit, I<:InsulinUnit}
    glucose::G
    insulin::I
end
UnitSystem(; glucose::GlucoseUnit = MmolPerL(),
             insulin::InsulinUnit = MilliUnitsPerMin()) =
    UnitSystem(glucose, insulin)

"""
    glucose_unit(x) -> GlucoseUnit

The `GlucoseUnit` for a symbol (`:mmoll`, `:mgdl`), a `UnitSystem`, or a
model. Bridges the symbol convention already used throughout the package to
the type-based one.
"""
glucose_unit(u::GlucoseUnit) = u
glucose_unit(s::Symbol) =
    s === :mmoll ? MmolPerL() :
    s === :mgdl  ? MgPerDl()  :
    throw(ArgumentError(
        "unknown glucose unit :$s; expected :mmoll or :mgdl. Units are " *
        "carried, never guessed — see tex/main.tex [TEX:units]."))
glucose_unit(u::UnitSystem) = u.glucose

"""    unit_symbol(u::GlucoseUnit) -> Symbol"""
unit_symbol(::MmolPerL) = :mmoll
unit_symbol(::MgPerDl)  = :mgdl

"""    unit_label(u) -> String  — for axis labels and reports."""
unit_label(::MmolPerL) = "mmol/L"
unit_label(::MgPerDl)  = "mg/dL"
unit_label(::MilliUnitsPerMin) = "mU/min"
unit_label(::UnitsPerMin) = "U/min"
unit_label(::InternationalUnits) = "U"
unit_label(::PmolPerKgPerMin) = "pmol/kg/min"

"""
    unit_system(model) -> UnitSystem

The units a model works in.

Glucose comes from the model's own declared `glucose_units`. INSULIN IS
ASSUMED mU/min, and that assumption is stated here rather than hidden:
every model currently in this package uses it, but nothing enforces it, so
a model that did otherwise would be silently mis-served. Making insulin a
declared per-model property is the correct fix and is deferred rather than
guessed — see the note in FEATURES.md.
"""
unit_system(model::AbstractModel) =
    UnitSystem(glucose_unit(glucose_units(model)), insulin_unit(insulin_units(model)))

"""
    insulin_units(model) -> Symbol

The model's declared insulin-channel unit. Defaults to `:mu_per_min` for a
model that declares nothing, which is what `unit_system` used to assume for
EVERY model -- the assumption is retained as a fallback but is now
overridable, and every model in this package states its own.
"""
insulin_units(::AbstractModel) = :mu_per_min


"""
    insulin_unit(s::Symbol) -> InsulinUnit

The `InsulinUnit` for a declared symbol (`:mu_per_min`, `:u_per_min`,
`:pmol_per_kg_min`). Throws rather than guessing, for the same reason
`glucose_unit` does.
"""
insulin_unit(u::InsulinUnit) = u
insulin_unit(s::Symbol) =
    s === :mu_per_min      ? MilliUnitsPerMin() :
    s === :u_per_min       ? UnitsPerMin()      :
    s === :pmol_per_kg_min ? PmolPerKgPerMin()  :
    throw(ArgumentError(
        "unknown insulin unit :$s; expected :mu_per_min, :u_per_min or " *
        ":pmol_per_kg_min. Units are carried, never guessed."))

# ─────────────────────────────────────────────────────────────────────────
# Conversion

"""
    convert_value(from::GlucoseUnit, to::GlucoseUnit, x) -> Float64

Convert a glucose concentration. Identity when the units already match, so
a caller need not branch.

The factor 18.0182 is the molar mass of glucose over 10, and is the same
constant `mgdl_to_mmol` already uses — this dispatches to those functions
rather than restating it, because two copies of a conversion constant is
one copy too many.
"""
convert_value(::G, ::G, x::Real) where {G<:GlucoseUnit} = Float64(x)
convert_value(::MgPerDl, ::MmolPerL, x::Real) = mgdl_to_mmol(x)
convert_value(::MmolPerL, ::MgPerDl, x::Real) = mmol_to_mgdl(x)

"""
    convert_value(from::InsulinUnit, to::InsulinUnit, x; dt = nothing) -> Float64

Convert an insulin quantity or rate.

`dt` (minutes) IS REQUIRED to cross between a quantity and a rate, and is
refused rather than defaulted when missing. A bolus of 4 U is 800 mU/min
over five minutes and 4000 mU/min over one; there is no correct answer
without the interval, and guessing one is precisely the thousandfold error
this type distinction exists to prevent.
"""
convert_value(::I, ::I, x::Real; dt = nothing, bw = nothing) where {I<:InsulinUnit} =
    Float64(x)

# DISAMBIGUATION, found by Aqua. `InternationalUnits -> InternationalUnits`
# matches the identity method above AND both quantity/rate methods below,
# because those are declared against the abstract `InsulinUnit`. Julia has
# no reason to prefer one, so the pairing is stated explicitly rather than
# left to method-order luck — and it is an identity, needing no `dt`.
convert_value(::InternationalUnits, ::InternationalUnits, x::Real; dt = nothing, bw = nothing) =
    Float64(x)
# PER-KILOGRAM CONVERSIONS REQUIRE `bw`, and refuse without it. Same rule
# as `dt` for quantity/rate: there is no correct answer without the mass,
# and defaulting to 70 kg would be a silent dosing error on every other
# subject.
function convert_value(::MilliUnitsPerMin, ::PmolPerKgPerMin, x::Real;
                        dt = nothing, bw = nothing)
    bw === nothing && throw(ArgumentError(
        "converting mU/min to pmol/kg/min needs the subject's body weight: " *
        "pass `bw` in kg. 1 mU = $PMOL_PER_MILLIUNIT pmol, and the per-kg " *
        "normalisation makes the answer mass-dependent."))
    return Float64(x) * PMOL_PER_MILLIUNIT / Float64(bw)
end

function convert_value(::PmolPerKgPerMin, ::MilliUnitsPerMin, x::Real;
                        dt = nothing, bw = nothing)
    bw === nothing && throw(ArgumentError(
        "converting pmol/kg/min to mU/min needs the subject's body weight: " *
        "pass `bw` in kg."))
    return Float64(x) * Float64(bw) / PMOL_PER_MILLIUNIT
end

convert_value(::PmolPerKgPerMin, ::PmolPerKgPerMin, x::Real; dt = nothing, bw = nothing) =
    Float64(x)

convert_value(::UnitsPerMin, ::MilliUnitsPerMin, x::Real; dt = nothing, bw = nothing) = 1000.0 * x

convert_value(f::UnitsPerMin, t::PmolPerKgPerMin, x::Real; dt = nothing, bw = nothing) =
    convert_value(MilliUnitsPerMin(), t, 1000.0 * Float64(x); bw = bw)
convert_value(f::PmolPerKgPerMin, t::UnitsPerMin, x::Real; dt = nothing, bw = nothing) =
    convert_value(f, MilliUnitsPerMin(), x; bw = bw) / 1000.0
convert_value(::MilliUnitsPerMin, ::UnitsPerMin, x::Real; dt = nothing, bw = nothing) = x / 1000.0

function convert_value(::InternationalUnits, to::InsulinUnit, x::Real; dt = nothing, bw = nothing)
    dt === nothing && throw(ArgumentError(
        "converting a QUANTITY (international units) to a RATE needs the " *
        "interval it is delivered over: pass `dt` in minutes. A 4 U bolus " *
        "is 800 mU/min over 5 min and 4000 mU/min over 1 — there is no " *
        "correct answer without it."))
    rate_U_per_min = Float64(x) / Float64(dt)
    return convert_value(UnitsPerMin(), to, rate_U_per_min; bw = bw)
end

function convert_value(from::InsulinUnit, ::InternationalUnits, x::Real; dt = nothing, bw = nothing)
    dt === nothing && throw(ArgumentError(
        "converting a RATE to a QUANTITY (international units) needs the " *
        "interval: pass `dt` in minutes."))
    return convert_value(from, UnitsPerMin(), x; bw = bw) * Float64(dt)
end

"""
    convert_value(from::UnitSystem, to::UnitSystem, x; kind, dt = nothing)

Convert `x` between two systems, with `kind` naming which quantity it is
(`:glucose` or `:insulin`).

`kind` IS REQUIRED because a bare number carries no indication of what it
measures, and picking a default would make a glucose value silently
convertible by an insulin factor.
"""
function convert_value(from::UnitSystem, to::UnitSystem, x::Real;
                        kind::Symbol, dt = nothing, bw = nothing)
    kind === :glucose && return convert_value(from.glucose, to.glucose, x)
    kind === :insulin && return convert_value(from.insulin, to.insulin, x; dt = dt, bw = bw)
    throw(ArgumentError(
        "kind must be :glucose or :insulin, got :$kind. A bare number does " *
        "not say what it measures, so this is not defaulted."))
end

"""
    same_units(a, b) -> Bool

Whether two models or systems agree on every unit. Used by
`DesignPlantBridge` to decide whether conversion is needed at all, and by
tests to assert that a pairing is safe.
"""
same_units(a::UnitSystem, b::UnitSystem) =
    typeof(a.glucose) === typeof(b.glucose) && typeof(a.insulin) === typeof(b.insulin)
same_units(a::AbstractModel, b::AbstractModel) = same_units(unit_system(a), unit_system(b))

# ─────────────────────────────────────────────────────────────────────────
# MEAL UNITS
#
# Appended at end of file: this block was inserted ahead of `insulin_unit`
# and landed between that function's docstring and its definition, which
# makes one docstring document another and fails precompilation. Fifth
# instance of that hazard in this codebase; CONTRIBUTING.md records it.

"""
    MealUnit

Units for a meal QUANTITY on a model's disturbance channel: `MmolGlucose`
or `MgGlucose`.

# WHY THIS EXISTS

Hovorka's `D_g` is declared `mmol/min`; Bergman's `D_g_b` and UVA/Padova's
`D_g_u` are `mg/min`. 50 g of carbohydrate is 277 mmol OR 50 000 mg, so a
meal "amount" carried between models unconverted is wrong by a factor of
1000 — measured end to end at ~1270x in `oneoff/t1_1`, the residual being
genuine differences in distribution volume and absorption.

Exactly the gap insulin had until `PmolPerKgPerMin` was declared, and found
the same way: by asking whether the same physical stimulus produces a
comparable physiological response on every model.
"""
abstract type MealUnit end

"""Millimoles of glucose — Hovorka's `D_g` channel."""
struct MmolGlucose <: MealUnit end

"""Milligrams of glucose — the `D_g_b` and `D_g_u` channels."""
struct MgGlucose <: MealUnit end

"""Molar mass of glucose, g/mol. One source for the constant."""
const GLUCOSE_MOLAR_MASS = 180.156

unit_label(::MmolGlucose) = "mmol"
unit_label(::MgGlucose)   = "mg"

"""
    meal_unit(s::Symbol) -> MealUnit

The `MealUnit` for a declared symbol (`:mmol_per_min`, `:mg_per_min`).
Throws rather than guessing, as `glucose_unit` and `insulin_unit` do.
"""
meal_unit(u::MealUnit) = u
meal_unit(s::Symbol) =
    s === :mmol_per_min ? MmolGlucose() :
    s === :mg_per_min   ? MgGlucose()   :
    throw(ArgumentError(
        "unknown meal unit :$s; expected :mmol_per_min or :mg_per_min."))

"""
    meal_units(model) -> Symbol

The model's declared meal-channel unit. Defaults to `:mmol_per_min`, which
is Hovorka's; every model in this package states its own.
"""
meal_units(::AbstractModel) = :mmol_per_min

convert_value(::M, ::M, x::Real) where {M<:MealUnit} = Float64(x)
convert_value(::MgGlucose, ::MmolGlucose, x::Real) = Float64(x) / GLUCOSE_MOLAR_MASS
convert_value(::MmolGlucose, ::MgGlucose, x::Real) = Float64(x) * GLUCOSE_MOLAR_MASS

"""
    meal_amount(model, grams) -> Float64

`grams` of carbohydrate expressed on `model`'s own meal channel.

GRAMS ARE THE CANONICAL UNIT because that is what a person eats and what a
carb-ratio is written against; every model unit is derived from it. A
scenario written in grams is therefore the same meal everywhere, which is
the property `MealSignal` amounts did not have.
"""
meal_amount(model::AbstractModel, grams::Real) =
    convert_value(MgGlucose(), meal_unit(meal_units(model)),
                  Float64(grams) * 1000.0)

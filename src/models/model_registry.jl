# src/models/model_registry.jl
#
# Simulator- vs design-capable, and why they are traits:  tex/main.tex [TEX:capability-traits]
#
# ONE declarative list of the models this package provides. Everything that
# has to act "for each model" reads it: the code generator, the ordering
# snapshot, the ordering tests, the equivalence tests, the provenance check.
#
# ── WHY THIS EXISTS ──────────────────────────────────────────────────
#
# Without it, adding a model means editing gen/generate.jl, then
# test_ordering.jl, then test_baked_equivalence.jl, then the provenance
# check — four places, each of which someone can forget. The forgetting is
# silent: a new model simply has no ordering test and nobody notices.
#
# With it, adding a model is ONE entry here. Every consumer picks it up
# automatically and starts enforcing the same contracts on it. The registry
# is the thing that makes "no manual review per model" achievable, which is
# the whole point given how many models are planned.
#
# ── WHAT STAYS MANUAL, DELIBERATELY ──────────────────────────────────
#
# Reviewing a generated DIFF stays manual, and should. Automating "the
# artifact is current" is good; automating "the artifact changed and that's
# fine" would defeat the purpose — the diff is precisely where a toolchain
# upgrade silently permuting a state vector becomes visible.

"""
    ModelSpec

Registry entry for one model.

Parameterized on `C`, `P` and `S` rather than annotating `construct::Function`.
A model constructor is normally the TYPE itself (`HovorkaModel`), and in Julia
a `DataType`/`UnionAll` is callable but is NOT a subtype of `Function` — so
`::Function` rejects the most natural thing to register. `::Any` would accept
it at the cost of the same abstract-field instability this codebase avoids
elsewhere; a type parameter accepts both and stays concrete.

- `name`          — short identifier; drives generated file and constant names
- `construct`     — anything callable as `params::NamedTuple -> AbstractModel`;
                    usually the model type itself
- `default_params`— parameters used when tests instantiate it
- `system`        — the `mtkcompile`d symbolic system, or `nothing` for a
                    model with no symbolic backing (hand-written, baked-only,
                    or data-driven). `nothing` means "cannot be baked", not
                    "not a real model" — it still gets ordering coverage.
- `control_inputs`     — inputs an actuator may drive (Hovorka: `[:U_i]`)
- `disturbance_inputs` — inputs that are NOT actuator-mediated (Hovorka: `[:D_g]`)
- `state_scales`       — order-of-magnitude size of each state, in its own
                    units. Not a bound and not an operating point: just "how
                    big is this number normally", which is what a covariance
                    has to be scaled against to mean anything.
- `nonnegative_states` — states that cannot physically be negative
- `glucose_units`  — `:mmoll` or `:mgdl`. NOT cosmetic: the consensus
                    thresholds (3.9/10.0 vs 70/180), the GMI formula and the
                    Kovatchev risk transform are all defined in specific
                    units, so a metric computed against the wrong one is
                    silently wrong rather than merely mislabelled. Hovorka is
                    mmol/L; Bergman and the UVA/Padova approximation are
                    mg/dL.
- `simulator_capable` / `design_capable` — the capability traits. Declared
                    HERE, not only as methods on the symbolic type, because
                    `BakedModel` hardcoded both as `true` and so silently
                    PROMOTED a design-only model to a plant when baked.
                    Bergman is design-only for documented reasons, and baking
                    it quietly made it usable as ground truth.
- `source_files`  — files hashed for provenance; a change here invalidates
                    any generated artifact
- `bake`          — whether to emit a baked artifact. Bake anything that will
                    be ADVANCED in a loop, which includes design-only models:
                    a design model sits inside the MPC rollout and the
                    estimator predict step, the hottest paths there are. The
                    earlier guidance here ("design models may not be worth
                    baking") was wrong and was measured wrong — the live
                    symbolic path leaks 0.037-0.070 MB per `advance` call,
                    i.e. 1.6-3.0 GB per 48-tick run, which OOM-killed an 8 GB
                    machine running a nine-combination sweep.

## Why the control/disturbance partition lives HERE

Ordering is DERIVED wherever possible and DECLARED only where it cannot be.
`mtkcompile` fixes the state order, and `ModelingToolkit.inputs(sys)` fixes
the input set and order — neither is a developer's choice, and both are
snapshot-checked so drift is a failing test rather than a silent permutation.

What MTK genuinely cannot know is which inputs are ACTUATED. `U_i` is an
insulin channel a controller drives; `D_g` is a meal that happens to the
patient. Structurally they are identical — both are `[input = true]`
variables that become parameters after compilation. The distinction is
semantic, so it has to be stated by whoever knows the model.

Declaring it here rather than as a method on the model type means
`gen/generate.jl` can VALIDATE the declaration against the derived input set
at generation time: a typo, or a partition that has gone stale against the
equations, fails while generating instead of producing a model whose
actuator channel silently does not exist. It also fixes a real defect — the
partition used to be hardcoded as `[:U_i]`/`[:D_g]` on the generic
`BakedModel` type, so every baked model would have claimed Hovorka's channel
names regardless of what it actually was.
"""
struct ModelSpec{C,P<:NamedTuple,S}
    name::Symbol
    construct::C
    default_params::P
    system::S
    control_inputs::Vector{Symbol}
    disturbance_inputs::Vector{Symbol}
    state_scales::Dict{Symbol,Float64}
    nonnegative_states::Vector{Symbol}
    simulator_capable::Bool
    design_capable::Bool
    glucose_units::Symbol
    # THE INSULIN CHANNEL'S UNITS. `unit_system` previously ASSUMED mU/min
    # for every model and nothing enforced it; UVA/Padova's input is
    # pmol/kg/min, and a weight-rule basal in mU/min delivered to it
    # unchanged was ~57x too much -- 99% of samples below range, no error.
    insulin_units::Symbol
    # THE MEAL CHANNEL'S UNITS. Hovorka's `D_g` is mmol/min; Bergman's
    # `D_g_b` and UVA/Padova's `D_g_u` are mg/min. 50 g of carbohydrate is
    # 277 mmol OR 50000 mg, so a meal "amount" carried between models
    # without conversion is wrong by ~1000x -- measured at ~1270x end to
    # end in oneoff/t1_1. Same gap insulin had until 2026-08-11.
    meal_units::Symbol
    fidelity::Symbol
    source_files::Vector{String}
    bake::Bool
end

"""
    MODEL_FIDELITIES

The provenance axis, kept SEPARATE from the capability traits
(`is_simulator_capable` / `is_design_capable`). Capability says what a model
can be USED for; fidelity says what it IS relative to the literature, and
the two are independent — an approximation can be perfectly usable as a
simulator while being unciteable as the published model.

  `:faithful`    — reproduces a published model as published. Any deviation
                   is documented at the deviation, not merely in prose.
  `:approximate` — structure INSPIRED BY a published model, but not its
                   equations or parameters. NOT citable as that model.
                   Legitimate for exercising wiring, comparing controllers,
                   and testing that nothing hardcodes another model's names.
  `:extended`    — a faithful model plus deliberate additions (e.g. states
                   carrying identifiable parameters for online sysID).

A result produced with an `:approximate` model must never be reported as a
result for the model it resembles. That is the entire reason this field
exists rather than living in a comment.
"""
# Fidelity taxonomy rationale: tex/main.tex [TEX:fidelity]
"""    MODEL_FIDELITIES

How faithfully a registered model reproduces its source: `:faithful` (an
exact reproduction), `:approximate` (reconstructed, and results are about
THIS implementation), `:extended` (a deliberate modification). Carried in
the type because the distinction is invisible at the call site and decides
what a result may claim.
"""
const MODEL_FIDELITIES = (:faithful, :approximate, :extended)

"""
    fidelity(spec) -> Symbol
    assert_known_fidelity(spec)

Accessor plus validation. Called at generation time so an unrecognised
value fails there rather than silently propagating into an artifact.
"""
fidelity(spec::ModelSpec) = spec.fidelity
function assert_known_fidelity(spec::ModelSpec)
    spec.fidelity in MODEL_FIDELITIES || throw(ArgumentError(
        "model :$(spec.name) declares fidelity :$(spec.fidelity), which is not one of " *
        "$(MODEL_FIDELITIES)."))
    return nothing
end

"""
    MODEL_REGISTRY :: Vector{ModelSpec}

Add a model by adding an entry. Then:

    julia --project=gen gen/generate.jl          # artifacts (bake = true only)
    julia --project=gen gen/snapshot_orderings.jl # ordering snapshot (all models)

and commit what changes. The test suite needs no edit.
"""
const MODEL_REGISTRY = ModelSpec[
    # Deliberately a Vector of the UnionAll: entries have different `C`/`S`
    # types, and this list is walked once at generation and test time, never
    # in a hot loop, so the abstract element type costs nothing here.
    ModelSpec(
        :hovorka,
        nothing,   # symbolic constructor: see SYMBOLIC_MODELS
        (BW = 70.0,),
        nothing,   # compiled system: MTK-only, filled by the extension
        [:U_i],          # control: the insulin infusion channel
        [:D_g],          # disturbance: meal glucose, not actuator-mediated
        # Physiological magnitudes. Q1/Q2 glucose masses (mmol), x1/x2 insulin
        # action rates (min^-1), x3 dimensionless, s1/s2 subcutaneous depots
        # (mU), I_t plasma insulin (mU/L), G1/G2 gut compartments (mmol).
        Dict(:Q1 => 1e2, :Q2 => 1e2, :x1 => 1e-3, :x2 => 1e-3, :x3 => 1e-2,
             :s1 => 1e2, :s2 => 1e2, :I_t => 1e1, :G1 => 1e2, :G2 => 1e2),
        # ALL ten are physically non-negative: masses, depot contents, a
        # concentration, and three insulin ACTIVATIONS.
        [:Q1, :Q2, :x1, :x2, :x3, :s1, :s2, :I_t, :G1, :G2],
        true, true,      # simulator- AND design-capable
        :mmoll,
        :mu_per_min,
        :mmol_per_min,   # D_g, see hovorka.jl [unit=u"mmol*minute^-1"]
        # FAITHFUL to Hovorka (2004), with both deviations documented AT the
        # deviation in hovorka.jl: the added `G_t ~ Q1/(VG*BW)` equation
        # (the system is underdetermined without it) and the restored
        # `-x1*Q1` term in D(Q1), which brings Eq. 1 back to the published
        # form rather than away from it.
        :faithful,
        [joinpath(@__DIR__, "hovorka.jl")],
        true,
    ),
    ModelSpec(
        :bergman,
        nothing,   # symbolic constructor: see SYMBOLIC_MODELS
        NamedTuple(),
        nothing,   # compiled system: MTK-only, filled by the extension
        [:U_i_b],
        [:D_g_b],
        # mg/dL units. G ~ 1e2 mg/dL, X_r ~ 1e-3 min^-1, I_p ~ 1e1 uU/mL.
        Dict(:G => 1e2, :X_r => 1e-3, :I_p => 1e1),
        [:G, :X_r, :I_p],
        # DESIGN-ONLY. The minimal model's biases are systematic and in known
        # directions (see bergman.jl's literature block), which disqualifies it
        # as ground truth. Declared here so the trait survives baking.
        false, true,
        :mgdl,       # the minimal model is conventionally in mg/dL
        # Bergman's input is an exogenous insulin RATE in mU/min; it folds
        # basal into `Ib`, so its exogenous basal requirement is zero.
        :mu_per_min,
        :mg_per_min,     # D_g_b, glucose appearance rate; see bergman.jl
        :faithful,   # published minimal-model equations, transcribed directly
        [joinpath(@__DIR__, "bergman.jl")],
        # BAKED. The earlier reasoning ("design-only, so nothing gains from
        # baking it as a plant") was wrong, and measurably so: a design model
        # sits in the MPC rollout and the estimator predict step, which is the
        # hottest path there is. Live MTK costs 2.59 ms and 0.0366 MB per
        # advance — the latter unreclaimable — so ~1.6 GB per 48-tick run.
        # Baking is what makes it usable at all.
        true,
    ),
    ModelSpec(
        :uva_padova,
        nothing,   # symbolic constructor: see SYMBOLIC_MODELS
        NamedTuple(),
        nothing,   # compiled system: MTK-only, filled by the extension
        [:U_i_u],
        [:D_g_u],
        Dict(:Gp => 1e2, :Gt => 1e2, :Il => 1e0, :Ip_u => 1e0, :I_1 => 1e2,
             :I_d => 1e2, :X_u => 1e2, :Isc1 => 1e2, :Isc2 => 1e2,
             :Qsto1 => 1e4, :Qsto2 => 1e4, :Qgut => 1e4),
        [:Gp, :Gt, :Il, :Ip_u, :I_1, :I_d, :X_u, :Isc1, :Isc2,
         :Qsto1, :Qsto2, :Qgut],
        true, true,      # usable in either role as a wiring exercise; says
                         # nothing about physiological validity — see fidelity
        :mgdl,
        # pmol/kg/min -- see `U_i_u` in uva_padova.jl. NOT mU/min.
        :pmol_per_kg_min,
        :mg_per_min,     # D_g_u, ingested glucose rate; drives Qsto1 (mg)
        # NOT the published simulator. Structural approximation of the S2008
        # core with plausible round-number parameters — see the long header
        # in uva_padova.jl. Never report a result from this as UVA/Padova.
        :approximate,
        [joinpath(@__DIR__, "uva_padova.jl")],
        # BAKED, despite being :approximate. The earlier reasoning — that a
        # committed artifact would lend it "unearned settledness" — does not
        # survive contact with the numbers: live MTK is 5.47 ms and 0.0700 MB
        # per advance, i.e. ~3.0 GB of unreclaimable growth per 48-tick run,
        # and a sweep of nine combinations OOM-killed an 8 GB machine.
        # Fidelity is recorded in the `fidelity` field, which is where that
        # concern belongs; refusing to bake did not communicate it and only
        # made the model unusable.
        true,
    ),
]

"""
    validate_registry()

Checks every entry once at load. `assert_known_fidelity` existed but was
never called, so an unrecognised fidelity would have propagated silently
into an artifact — validation that is defined and not wired is worse than
none, because it reads as covered.
"""
function validate_registry()
    for spec in MODEL_REGISTRY
        assert_known_fidelity(spec)
    end
    return nothing
end

"""
    registry_model(name::Symbol) -> ModelSpec

Look up a spec by name, with an error that lists what IS registered — the
common mistake is a typo or a model that was implemented but never added.
"""
function registry_model(name::Symbol)
    idx = findfirst(s -> s.name === name, MODEL_REGISTRY)
    idx === nothing && throw(ArgumentError(
        "no model :$name in MODEL_REGISTRY; registered: $([s.name for s in MODEL_REGISTRY])"))
    return MODEL_REGISTRY[idx]
end

"""
    registry_state_names(spec::ModelSpec) -> Vector{Symbol}

The live post-compile state ordering for a registered model. This is what
the ordering snapshot records and what the tests compare against, so it is
defined once here rather than reconstructed at each call site.
"""
registry_state_names(spec::ModelSpec) = state_names(spec.construct(spec.default_params))

"""
    bakeable(spec) -> Bool

Whether a registered model can be compiled ahead of time to a `BakedModel`.
False for models whose right-hand side is not expressible as generated
Julia — the code generator refuses rather than emitting something that
compiles and computes the wrong thing.
"""
bakeable(spec::ModelSpec) = spec.bake && spec.system !== nothing

# Fail at load rather than at generation time.
validate_registry()

# ── SYMBOLIC PATH: A SOFT DEPENDENCY ─────────────────────────────────────
#
# The live-symbolic models (Hovorka, Bergman, UVA/Padova) need
# ModelingToolkit, which cannot be in the compiled core: MTK does runtime
# code generation, which `--trim` prohibits, and it segfaults inside its own
# precompile during a PackageCompiler run. So they live in an EXTENSION,
# loaded by `using ModelingToolkit`, and the core carries only metadata.
#
# WHY A DICT RATHER THAN THE ModelSpec FIELDS. Types defined in an
# extension are not reachable as `InsulinGlucoseControl.HovorkaModel`.
# On Julia 1.11+ they CAN be reached via
# `Base.get_extension(InsulinGlucoseControl, :IGCSymbolicExt).HovorkaModel`
# — so this is not impossible, it is just the wrong public interface:
# `get_extension` returns `nothing` when the extension is absent, pushing
# that check onto every caller, and it names an internal module in user
# code. Registering the constructor as a VALUE here keeps the entry point
# (`symbolic_model`) owned by the core, so the not-loaded case produces one
# message written once instead of a `nothing` dereference at each call
# site.
#
# `MODEL_REGISTRY[i].construct` and `.system` stay `nothing`: they are the
# core's view. `registry_construct` / `registry_system` consult this table
# first, so a caller that has loaded the extension sees the symbolic
# handles and one that has not gets a message naming what to load.

const SYMBOLIC_CONSTRUCTORS = Dict{Symbol,Any}()
const SYMBOLIC_SYSTEMS      = Dict{Symbol,Any}()

"""
    symbolic_available() -> Bool

Whether the symbolic extension is loaded. `false` in the compiled library
and in any session that has not done `using ModelingToolkit`.
"""
symbolic_available() = !isempty(SYMBOLIC_CONSTRUCTORS)

"""
    symbolic_model(name::Symbol, params = NamedTuple()) -> AbstractModel

Construct the LIVE-SYMBOLIC model registered under `name`.

Errors with what to load rather than `UndefVarError` when the extension is
absent — the failure is a missing optional dependency, not a missing
symbol, and the message should say so.

    symbolic_model(:hovorka, (BW = 70.0,))

For the compiled path use `baked_hovorka()` and friends, which need no
extension and are what the C library exposes.
"""
function symbolic_model(name::Symbol, params = NamedTuple())
    haskey(SYMBOLIC_CONSTRUCTORS, name) || throw(ArgumentError(
        symbolic_available() ?
        "no symbolic model :$name; registered: $(sort(collect(keys(SYMBOLIC_CONSTRUCTORS))))" :
        "the symbolic path is a package EXTENSION and is not loaded. " *
        "`using ModelingToolkit` loads it, after which symbolic_model(:$name) works. " *
        "The baked path (baked_hovorka(), baked_bergman(), baked_uva_padova()) " *
        "needs no extension and is what the compiled library uses."))
    return SYMBOLIC_CONSTRUCTORS[name](params)
end

"""
    registry_construct(spec) -> constructor or nothing
    registry_system(spec)    -> compiled system or nothing

The spec's symbolic handles, preferring the extension's registration over
the (always `nothing`) core field. Callers that must have them — `gen/`,
baking — should check `symbolic_available()` first.
"""
registry_construct(spec::ModelSpec) = get(SYMBOLIC_CONSTRUCTORS, spec.name, spec.construct)
"""
    registry_system(spec) -> compiled system or nothing

The spec's compiled MTK system, from the symbolic extension's registration
when loaded and `nothing` otherwise. `gen/` uses this to emit baked
artifacts; check `symbolic_available()` before relying on it.
"""
registry_system(spec::ModelSpec)    = get(SYMBOLIC_SYSTEMS,      spec.name, spec.system)

"""
    register_symbolic!(name, construct, system) -> Nothing

Called by the symbolic extension at load. Not for general use: registering
a constructor the core cannot reach makes `symbolic_model` lie.
"""
function register_symbolic!(name::Symbol, construct, system)
    SYMBOLIC_CONSTRUCTORS[name] = construct
    SYMBOLIC_SYSTEMS[name]      = system
    return nothing
end

# ── GENERICS OWNED BY THE CORE, IMPLEMENTED BY THE SYMBOLIC EXTENSION ────
#
# These four were DEFINED in the symbolic model files, not merely extended
# by them. When those files moved to ext/IGCSymbolicExt.jl the core kept
# CALLING them while nothing declared them, so the extension's definitions
# were rejected: "invalid method definition ... exported function
# InsulinGlucoseControl.var_symbol does not exist".
#
# Declaring the generic here is what makes the extension an EXTENSION
# rather than a separate module that happens to define similar names. It
# also fixes a subtler hazard: without the declaration, a core call site
# referencing `trace_states` resolves to nothing at load and fails only
# when reached, which on the baked path might be never — a latent break
# that surfaces on whichever symbolic call someone tries first.
#
# No fallback methods on purpose. A MethodError naming the argument types
# is the honest diagnosis for "you did not load the extension", and
# `symbolic_model` already carries the message that says which one.

"""
    trace_states(model)

State-identity trace across `structural_simplify`. Implemented in
ext/IGCSymbolicExt.jl — `using ModelingToolkit`.
"""
function trace_states end

"""
    var_symbol(v)

The `Symbol` naming an MTK variable. Implemented in ext/IGCSymbolicExt.jl.
"""
function var_symbol end

"""
    assert_dimensionality(trace, x)

Check a state vector against a model's declared dimension. Implemented in
ext/IGCSymbolicExt.jl.
"""
function assert_dimensionality end

"""
    build_patient_problem(model, patient, ...)

Per-patient `ODEProblem` for a symbolic model. Implemented in
ext/IGCSymbolicExt.jl; the baked path uses `advance` and needs no problem
object.
"""
function build_patient_problem end

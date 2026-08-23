# src/models/baked_loader.jl
#
# Loads the PREGENERATED baked artifacts that ship with the package, and
# turns each into a ready-to-use `BakedModel` constructor.
#
# ── WHY THE ARTIFACT IS COMMITTED, NOT GENERATED ON INSTALL ──────────
#
# Generating at install or first-use time would put ModelingToolkit and
# Symbolics back on the RUNTIME dependency list, which is the entire thing
# the baked path exists to avoid. So the artifact is generated once, on a
# developer machine, by `julia --project=gen gen/generate.jl`, and the
# RESULT is committed. A user who installs the package gets the baked path
# with no symbolic stack, no code generation, and no build step.
#
# The cost of that choice is that a committed artifact can go stale. That is
# paid for in test/test_generation.jl, which regenerates into a scratch
# directory on every run and fails if the output differs — the
# `go generate && git diff --exit-code` pattern. Staleness becomes a red
# test rather than a silent wrong answer.
#
# ── WHY THE INCLUDE IS GUARDED ───────────────────────────────────────
#
# `src/models/baked/` is empty in a fresh clone that has never run the
# generator, and the package must still load — otherwise `gen/generate.jl`
# could not run, since it does `using InsulinGlucoseControl` to reach the
# symbolic system. That is a genuine circular dependency, and the guard is
# what breaks it. `baked_models_available()` reports the state so the
# absence is visible rather than mysterious.

"""
    BAKED_ARTIFACT_DIR

Where generated model artifacts live. Populated by
`julia --project=gen gen/generate.jl`.
"""
const BAKED_ARTIFACT_DIR = joinpath(@__DIR__, "baked")

const _BAKED_LOADED = Symbol[]

# One include per artifact. Listed explicitly rather than globbed: an
# artifact appearing in the directory that nothing asked for should NOT be
# silently compiled into the package.
for _nm in (:hovorka, :bergman, :uva_padova)
    let path = joinpath(BAKED_ARTIFACT_DIR, string(_nm, "_baked.jl"))
        if isfile(path)
            include(path)
            push!(_BAKED_LOADED, _nm)
        end
    end
end

"""
    baked_models_available() -> Vector{Symbol}

Which baked artifacts were compiled into this package. Empty means the
generator has never been run against this checkout:

    julia --project=gen gen/generate.jl

A released package is expected to ship with this non-empty.
"""
baked_models_available() = copy(_BAKED_LOADED)

if isdefined(@__MODULE__, :HOVORKA_STATES)

# `@doc` WITH AN EXPLICIT BINDING, not a bare docstring: this definition is
# inside an `if isdefined(...)` block, and Julia only auto-attaches a
# docstring to the following expression at top level. Verified 2026-08-09.
@doc """
    baked_hovorka(patient_params = NamedTuple(); integrator = RK4Integrator(10))

The Hovorka model backed by GENERATED code — no ModelingToolkit at
runtime. Drop-in for `HovorkaModel`: estimators and controllers only ever
call `advance` / `observable_value` / `state_names`, so they cannot tell
the two apart.

`integrator` defaults to `RK4Integrator(10)` rather than a solver, for two
measured reasons:

  * **Memory.** `HovorkaModel.advance` goes through MTK's `remake`/`solve`
    on a RuntimeGeneratedFunction, and Julia cannot free runtime-generated
    compiled methods. Measured 2026-08-01: 0.0575 MB per `advance` call,
    linear, surviving `GC.gc(true)`. At MVP scale (~44,000 calls) that is
    ~2.5 GB of unreclaimable growth, which is what SIGKILLed the demo on an
    8 GB machine. The baked RHS has no codegen in the per-call path.
  * **Gradient quality.** An adaptive solver's step selection shifts with
    the input, so finite-difference gradients of a small objective signal
    are substantially noise — see the solver note in
    `src/control/mpc_common.jl`. A fixed-step integrator is smooth in the
    input, which is what a gradient-based MPC needs.

Pass `integrator = SolverIntegrator(Tsit5())` to get adaptive numerics back
when accuracy matters more than either of the above — but note that
reintroduces the `remake`/`solve` path for `BakedModel` too.

Accuracy under `RK4Integrator` is yours to justify via `substeps`; the
default of 10 is not derived from an error analysis.
"""
baked_hovorka
function baked_hovorka(patient_params::NamedTuple = NamedTuple();
                        integrator::BakedIntegrator = RK4Integrator(10))
    return BakedModel(
        hovorka_f!, hovorka_J!, hovorka_Jp!,
        HOVORKA_OBSERVED,
        copy(HOVORKA_STATES),
        copy(HOVORKA_PARAMS),
        copy(HOVORKA_CONTROL_INPUTS),
        copy(HOVORKA_DISTURBANCE_INPUTS),
        copy(HOVORKA_STATE_SCALES),
        copy(HOVORKA_NONNEGATIVE_STATES),
        HOVORKA_SIMULATOR_CAPABLE, HOVORKA_DESIGN_CAPABLE, HOVORKA_GLUCOSE_UNITS,
        HOVORKA_INSULIN_UNITS,
        HOVORKA_MEAL_UNITS,
        patient_params,
        copy(HOVORKA_DEFAULTS),
        integrator,
        HOVORKA_SOURCE_HASH,
    )
end

else

"""
    baked_hovorka(args...; kwargs...)

Unavailable — no baked artifact is compiled into this build. Run the
generator and reload:

    julia --project=gen gen/generate.jl
"""
function baked_hovorka(args...; kwargs...)
    error("""
    No baked Hovorka artifact in this build. `src/models/baked/` was empty
    when the package loaded, so there is nothing to construct from.

    Generate it, then restart Julia so the package recompiles:
        julia --project=gen gen/generate.jl

    A released package should ship with this already present; an empty
    directory means you are on a source checkout that has not run the
    generator. Use `HovorkaModel(...)` for the symbolic path meanwhile.
    """)
end

end


# ── bergman / uva_padova ─────────────────────────────────────────────
# Same construction as `baked_hovorka`, and the same reason for existing:
# the live symbolic path leaks ~0.04-0.07 MB per `advance` call and cannot
# be used for a sweep. See each model's registry entry.

if isdefined(@__MODULE__, :BERGMAN_STATES)
# `@doc` WITH AN EXPLICIT BINDING, not a bare docstring: this definition is
# inside an `if isdefined(...)` block, and Julia only auto-attaches a
# docstring to the following expression at top level. Verified 2026-08-09 —
# the bare form left all three baked_* constructors undocumented.
@doc """
    baked_bergman(patient_params = NamedTuple(); integrator = RK4Integrator(10))

Bergman minimal model backed by generated code. DESIGN-CAPABLE ONLY, like
its symbolic counterpart — `simulate` refuses it as a plant.
"""
baked_bergman
baked_bergman(patient_params::NamedTuple = NamedTuple();
               integrator::BakedIntegrator = RK4Integrator(10)) =
    BakedModel(bergman_f!, bergman_J!, bergman_Jp!, BERGMAN_OBSERVED,
               copy(BERGMAN_STATES), copy(BERGMAN_PARAMS),
               copy(BERGMAN_CONTROL_INPUTS), copy(BERGMAN_DISTURBANCE_INPUTS),
               copy(BERGMAN_STATE_SCALES), copy(BERGMAN_NONNEGATIVE_STATES),
               BERGMAN_SIMULATOR_CAPABLE, BERGMAN_DESIGN_CAPABLE, BERGMAN_GLUCOSE_UNITS,
        BERGMAN_INSULIN_UNITS,
        BERGMAN_MEAL_UNITS,
               patient_params, copy(BERGMAN_DEFAULTS), integrator, BERGMAN_SOURCE_HASH)
end

if isdefined(@__MODULE__, :UVA_PADOVA_STATES)
# `@doc` WITH AN EXPLICIT BINDING, not a bare docstring: this definition is
# inside an `if isdefined(...)` block, and Julia only auto-attaches a
# docstring to the following expression at top level. Verified 2026-08-09 —
# the bare form left all three baked_* constructors undocumented.
@doc """
    baked_uva_padova(patient_params = NamedTuple(); integrator = RK4Integrator(10))

Structural approximation of the UVA/Padova S2008 core, backed by generated
code. Registry fidelity is `:approximate` — see src/models/uva_padova.jl.
"""
baked_uva_padova
baked_uva_padova(patient_params::NamedTuple = NamedTuple();
                  integrator::BakedIntegrator = RK4Integrator(10)) =
    BakedModel(uva_padova_f!, uva_padova_J!, uva_padova_Jp!, UVA_PADOVA_OBSERVED,
               copy(UVA_PADOVA_STATES), copy(UVA_PADOVA_PARAMS),
               copy(UVA_PADOVA_CONTROL_INPUTS), copy(UVA_PADOVA_DISTURBANCE_INPUTS),
               copy(UVA_PADOVA_STATE_SCALES), copy(UVA_PADOVA_NONNEGATIVE_STATES),
               UVA_PADOVA_SIMULATOR_CAPABLE, UVA_PADOVA_DESIGN_CAPABLE, UVA_PADOVA_GLUCOSE_UNITS,
        UVA_PADOVA_INSULIN_UNITS,
        UVA_PADOVA_MEAL_UNITS,
               patient_params, copy(UVA_PADOVA_DEFAULTS), integrator, UVA_PADOVA_SOURCE_HASH)
end

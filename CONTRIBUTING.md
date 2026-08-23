> **This repository is a published snapshot, not an active project.**
>
> It is an LLM-assisted pilot, superseded by a manual rewrite, and is posted
> only so the two can be compared. **Contributions are not sought and pull
> requests will not be merged.** The guidance below is retained because it
> documents how the architecture expects to be extended — a description of
> the design, not an invitation.

# Contributing to InsulinGlucoseControl

Checklist for adding anything. Every seam has **enforcement** that fails if you stop halfway.

| Guard | File | What it refuses |
|---|---|---|
| API conformance | `test/test_api_conformance.jl` | Unregistered controller/estimator/stage-cost subtype |
| Option coverage | same | Registry option string `a \| b \| c` with uncovered option |
| Example coverage | `test/test_examples.jl` | Ratchet on exported callables with examples (may not increase) |
| Doc hooks | `test/test_doc_hooks.jl` | `TEX:` tag without partner anchor in `tex/main.tex` |
| Artifact staleness | `test/test_api_reference.jl` | Stale `docs/src/api_reference.md` |

Plus `Aqua.jl` and `JET.jl` (zero package-scoped reports). Run tests:

```bash
julia --project=. -e 'using Pkg; Pkg.test(julia_args=["--heap-size-hint=1500M"])'
```

## 1. Adding a model

**1.1 Write the symbolic system** in `src/models/`. Decide fidelity tier (`:faithful` vs `:approximate`) and record it; clamped variants are not `:faithful`.

**1.2 Register it** — add `ModelSpec` to `MODEL_REGISTRY`:

```julia
ModelSpec(name=:your_model, construct=ctor, default_params=(BW=70.0,), system=sys,
    control_inputs=[:U_i], disturbance_inputs=[:D_g],
    state_scales=Dict(:Q1=>100.0,…),  # required, not isotropic
    nonnegative_states=[:Q1], simulator_capable=true, design_capable=true,
    glucose_units=:mmoll, fidelity=:faithful, source_files=[...], bake=true)
```

`state_scales` must reflect magnitudes; `simulator_capable` vs `design_capable` are distinct.

**1.3 Add fasting state** to `FASTING_STATE_MMOL` in `src/simulation/scenarios.jl`. Missing states now throw.

**1.4 Bake:** `julia --project=. gen/regenerate.jl` — check emitted metadata, not just compilation.

**1.5 Tune:** add to `DESIGNS` in `scripts/tune_matrix.jl`. No cross-model gain substitution.

## 2. Adding a controller

```julia
struct YourController{M<:AbstractModel,S<:AbstractStageCost} <: AbstractController; model::M; end
struct YourControllerState; end
initial_state(c::YourController)=YourControllerState(...)
step_control(c::YourController, state, estimator, x, x̂, y, ctx) -> (u, new_state)
```

- Parametric composition (`M<:AbstractModel`), not abstract fields.
- Resolve per-model quantities from the model: `glucose_observable(model)`, `glucose_target_band(model)`, `tuned_or`, `scaled_covariance`. Never package-wide literals. Units convert at interfaces, not inside models.
- Consult `tuned_or`/`tuned_qr`; register in `src/api/registry.jl` and `build/igc.h`; add to `scripts/tune_matrix.jl` (warm-starts from encoded defaults; design-only via `DesignPlantBridge`).

## 3. Adding an estimator

Same shape: `<:AbstractEstimator`, `initial_state(e,x,P)`, `step_estimator`. Provide `belief_covariance` if applicable; two-arg `YourEstimator(model,sensor)` via `tuned_qr`; tune scales not matrices; state-error metrics undefined when design≠plant.

## 4. Adding an MPC / MHE subcomponent

Implement one type for `MPCController`/`HorizonEstimator`:

`AbstractPrediction`, `AbstractStageCost`, `AbstractTerminalCost`, `AbstractStateConstraint`, `AbstractPathCost`, `AbstractArrivalCost` (must underbound), `AbstractWindowPolicy`, `AbstractDisturbanceModel`, `AbstractAdaptationLaw`, `AbstractIOBModel`, `AbstractRunToRunLaw`

Needs struct, seam method, registry entry if user-selectable, `@ex` example, `FEATURES.md` line. Stage costs sweep as categorical outer loop.

## 5. Data ingestion

Everything via `LoggedDataset`:

```julia
logged_dataset(table, patient, profile)
logged_dataset(trace, patient, profile)
logged_dataset(record, initial_state)
```

Write converter to `LoggedDataset`; do not add parallel pipeline. Synthetic carries `plant`/`x` for validation. Patient data never enters repo.

## 6. Adding a plot

`src/visualization/plotting.jl` via `plottable`. Label axes via `axis_labels`; resolve band via `glucose_target_band`; style via `provenance_style`. Add `@ex` example.

## 7. Making it callable from APIs

1. Julia: export + classify in `src/api/audience.jl` (`:user`/`:extension`/`:internal`). 2. Registry: `src/api/registry.jl` (`ctx:<field>` for handles). 3. C/MATLAB: `src/api/c_abi.jl` + `build/igc.h`. Then `julia --project=. scripts/gen_api_reference.jl`.

## 8. Documenting it

Four places: comments (why, not what; docstring binds to next expression only), `FEATURES.md`, TeX hooks (`TEX:` ↔ `\codeanchor`), `docs/src/using_the_package.md` + `test/test_examples.jl` `@ex` block.

## 9. Provenance rules

- Gains carry objective; objective is placeholder (5:1 conventional).
- Validity tiers ordered `:paired_exact > :model_transfer > :twinned > :surrogate`; promotion only under stated conditions.
- Unconverged fits reported with warning.
- Use `StableRNGs` for cross-version reproducibility.

## 10. Reporting test counts

Report distinct properties, not raw assertions. Do not loop `@test` over samples to inflate counts.

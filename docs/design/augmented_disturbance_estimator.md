# Augmented `(x, d)` estimator — specification

**Status:** spec only. Decides whether `OffsetFreeController` can work.

## 1. Motivation

Hovorka BW 95 plant vs BW 70 design, 12 h, target 6.0 mmol/L:

| | value |
|---|---|
| uncorrected steady state | 11.74 mmol/L |
| with `OffsetFreeController` | 11.73 |
| `d̂` at 12 h | 0.065 |
| posterior residual | 0.03 |
| true offset | 5.6 |

Reproduce: `test/test_offset_free.jl` `@test_broken e_corr < 0.5*e_plain`.

Current `OffsetFreeController` is decoupled: estimator over `x` alone, `d̂` integrated from residual. Estimator nulls residual by moving `x̂` (10 states, 1 meas), leaving nothing for `d̂`. Fix is joint `(x,d)` estimation where gain `[Lx;Ld]` splits innovation; only steady state with zero innovation has `d̂` absorbing persistent component. Also: BW mismatch is gain error — needs `InputDisturbance` (`B_d=B`), not `OutputDisturbance` (`C_d`).

## 2. What to build

### Augmented model

```julia
struct AugmentedModel{M<:AbstractModel,D<:AbstractDisturbanceModel} <: AbstractModel
    base::M; disturbance::D; nd::Int
end
```

| method | does |
|---|---|
| `state_names` | `[base...; :d_1…]` (names, not indices) |
| `advance` | base advances; `d⁺=d` (integrator) |
| `observable_value` | `y=h_base(x)+C_d·d` (for `InputDisturbance`, `u+B_d·d` in `advance`) |
| `state_scales` | base + `d` in output units (not 1.0) |
| `nonnegative_states` | base only |
| `is_design_capable` | inherit |

### Estimators

No change — `EKFConfig`/`UKFConfig`/`HorizonEstimator` take a model and estimate `(x,d)` jointly. Check: `Q` needs `d` block (tuning knob), and augmented observability (separate from `disturbance_rank_ok`).

### Controller

`OffsetFreeController` drops its own `d̂` integration; reads `d̂=x̂_aug[nx+1:]` and retargets via existing `retarget_controller`.

## 3. Decision

Options: (1) build `AugmentedModel`, (2) do it during rewrite (recommended), (3) drop offset-free from scope.

## 4. Completion

Flip `@test_broken e_corr < 0.5*e_plain` to `@test` (with matching disturbance class — BW mismatch needs `InputDisturbance`).

## 5. Invariant

Zero offset requires no active constraint at steady state, stable loop, and output steady state.

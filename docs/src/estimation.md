# Estimation

## Interface

```@docs
AbstractEstimator
step_estimator
belief_mean
```

`Q`/`R` validated at construction against model capability.

```@docs
validate_qr_dims
assert_design_capable
```

## Filters

```@docs
EKFConfig
EKFState
UKFConfig
UKFState
ParticleFilterConfig
ParticleFilterState
FIEConfig
FIEState
MHEConfig
MHEState
```

!!! tip "ASCII aliases"
    `UKFConfig` accepts `alpha`/`beta`/`kappa` (`k`) for `α`/`β`/`κ`; all Unicode fields have ASCII aliases. Supplying both is an error.

    ```@docs
    ascii_field_aliases
    resolve_ascii_kwarg
    ```

## Helpers

```@docs
numerical_jacobian
measurement_map
sample_process_noise
gaussian_loglik
systematic_resample
```

## Notes

- EKF: finite-difference Jacobians; weakest on nonlinear structure.
- Particle filter: no Gaussian assumption, most expensive.
- MHE/FIE: single-shooting, deterministic, fixed arrival weight.

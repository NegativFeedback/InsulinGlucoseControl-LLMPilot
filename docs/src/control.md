# Control

## Interface

```@docs
AbstractController
step_control
```

## Shared MPC

Rollout + box-constrained solve shared; cost varies.

```@docs
rollout_states
solve_box_mpc
warm_start
tracking_stage_cost
```

## NMPC / Tube / Stochastic

```@docs
NMPCController
NMPCState
TubeMPCController
TubeMPCState
SMPCController
SMPCState
identity_scenario
```

Tube MPC is constraint tightening only. SMPC is scenario averaging (default = nominal).

## Adaptive PID

```@docs
APIDController
APIDState
```

## Dual control

Owns internal estimator and FIM tracker (not external pairing).

```@docs
DualController
```

## Heuristics

```@docs
risk_symmetrization
risk
low_risk
high_risk
lbgi
hbgi
risk_stage_cost
mmol_to_mgdl
mgdl_to_mmol
```

!!! warning "Verify coefficients before publishing"
    Constants (1.509, 1.084, 5.381) reproduce 112.5 mg/dL neutral point — verify against source.

## Gaps

- No full invariant tube + ancillary law.
- No estimator-free control (`simulate` requires paired estimator).

# Sensors & Actuators

## Sensors

Per-state sampling period, noise, error coupling; validated against `state_names`.

```@docs
StateSensorConfig
SensorModel
SensorState
sensed_names
AbstractNoiseModel
NoNoise
GaussianNoise
ColoredNoise
ColoredNoiseState
sample_noise
AbstractStateCoupling
Uncoupled
StateCorrelatedError
ExogenousCoupledError
apply_coupling
```

## Actuators

Commanded → actual → reported.

```@docs
ChannelActuatorConfig
ActuatorModel
ActuatorState
channel_names
IdentityDelivery
QuantizedDelivery
```

!!! note "Stateful delivery"
    Rate limiting / transport delay needs previous value via `ActuatorState.delivery_state`.

## Fault models

```@docs
AbstractFaultModel
NoFault
DropoutFault
DriftFault
DriftState
apply_fault
```

!!! warning "Not yet wired"
    `apply_fault` exists but `measure`/`report_actuation` don't call it yet.

## Gaps

- `ExogenousCoupledError` driver source unreachable.
- Fault wiring pending.

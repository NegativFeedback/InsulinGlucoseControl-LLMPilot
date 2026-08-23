# Models

```@docs
AbstractModel
state_names
observable_names
observable_value
control_input_names
disturbance_input_names
advance
is_simulator_capable
is_design_capable
HovorkaModel
build_patient_problem
ModelStateTrace
trace_states
var_symbol
assert_dimensionality
```

Gaps: `src/models/design_models/` and `disturbance_models/` empty (intended `DisturbanceChannel`s).

# Orientation for control engineers

MATLAB-to-Julia block diagram:

```
 disturbance d(t)                              ┌──────────────┐
 (meals) ────────────────────────────┐         │  metrics     │
                                     ▼         └──────▲───────┘
   ┌────────────┐  u_actual   ┌────────────┐          │ x(t)
   │ actuator   │────────────▶│   plant    │──────────┘
   └─────▲──────┘             └─────┬──────┘
         │ u_commanded              │ true state
   ┌─────┴──────┐             ┌─────▼──────┐   y(t)  ┌──────────┐
   │ controller │◀── x̂(t) ────│ estimator  │◀────────│  sensor  │
   └────────────┘             └────────────┘         └──────────┘
```

| block | dir | contains |
|---|---|---|
| plant | `src/models/` | Hovorka, Bergman, UVA/Padova |
| sensor/actuator | `src/sensors/`, `src/actuators/` | CGM, pump |
| estimator | `src/estimation/` | EKF/UKF/PF/MHE/FIE |
| controller | `src/control/` | NMPC/tube/sMPC/APID + dual |
| loop | `src/simulation/` | `simulate()` |

`u_commanded` ≠ `u_actual` ≠ `u_reported`.

## Six Julia facts

1. `:G_t` is a Symbol — address by name via `observable_value(model, :G_t, x)`, never index.
2. `!` suffix = mutating (`sort!`).
3. Multiple dispatch: `advance(model, x, u, d, t, dt)` selects by type.
4. `(BW=70.0,)` is a NamedTuple (struct equivalent).
5. `BakedModel{...}` braces are type parameter for speed.
6. `.` is elementwise; 1-based indexing.

## First run

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/capability_demo.jl
```

```julia
using InsulinGlucoseControl
model = baked_hovorka((BW=70.0,))
x0 = [Dict(:Q1=>100,:Q2=>100,:I_t=>5,:x1=>0,:x2=>0,:x3=>0,:s1=>0,:s2=>0,:G1=>0,:G2=>0)[s] for s in state_names(model)]
sensor = SensorModel(model, [StateSensorConfig(:G_t, 5.0; noise_model=GaussianNoise(0.1))])
actuator = ActuatorModel(model, [ChannelActuatorConfig(:U_i)])
trace = simulate(model, NMPCController(model,6,5.0,6.0), NMPCState(6), sensor, actuator,
                 UKFConfig(model,sensor,scaled_covariance(model,0.01),[0.01;;]),
                 UKFState(copy(x0),scaled_covariance(model,0.1)),
                 Patient(:demo,(BW=70.0,),x0,:synthetic), DisturbanceProfile([MealSignal(277,60)]), (0.0,1440.0),5.0)
metrics_report(trace; target=6.0)
```

Time in minutes; glucose mmol/L (Hovorka) vs mg/dL (others); insulin mU/min. Maths in `tex/main.tex` (`TEX:` tags).

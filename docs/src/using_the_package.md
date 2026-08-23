# Using the package

All examples are executed by `test/test_examples.jl`. Companion: `api_reference.md` (generated).

## 1. Core pattern

```
(output, new_state) = step(config, state, input, t)
```

`simulate` takes controller+state and estimator+state separately.

## 2. Minimal closed loop

```julia
using InsulinGlucoseControl, LinearAlgebra, Random
model = baked_hovorka((BW=70.0,))
names = state_names(model)
x0 = [Dict(:Q1=>100,:Q2=>100,:I_t=>5,:x1=>0,:x2=>0,:x3=>0,:s1=>0,:s2=>0,:G1=>0,:G2=>0)[s] for s in names]
sensor = SensorModel(model, [StateSensorConfig(:G_t, 5.0; noise_model=GaussianNoise(0.1))])
actuator = ActuatorModel(model, [ChannelActuatorConfig(:U_i)])
ctrl = NMPCController(model, 6, 5.0, 6.0)
est  = UKFConfig(model, sensor, scaled_covariance(model, 0.01), 0.01*Matrix(I,1,1))
trace = simulate(model, ctrl, NMPCState(6), sensor, actuator, est, UKFState(copy(x0), scaled_covariance(model,0.1)),
                 Patient(:demo,(BW=70.0,),x0,:synthetic), DisturbanceProfile([MealSignal(277,60)]), (0.0,480.0),5.0; rng=MersenneTwister(1))
metrics_report(trace; target=6.0)
```

Build state by name; use `scaled_covariance`; `Patient.model_params` doesn't reach plant — rebuild model per patient.

## 3. Audiences and defaults

`:user` (stable), `:extension` (implement), `:internal` (plumbing). See `src/api/audience.jl`.

```julia
APIDController(model, 6.0, 5.0)   # tuned defaults
NMPCController(model, 6, 5.0, 6.0)
UKFConfig(model, sensor)
```

## 4. Components

- **Models:** `baked_hovorka` (faithful, plant+design), `baked_bergman` (design only), `baked_uva_padova` (approximate).
- **Sensors:** `GaussianNoise`/`ColoredNoise`, `Uncoupled`/`StateCorrelatedError`; check `has_fresh`.
- **Actuators:** `IdentityDelivery`/`QuantizedDelivery` etc.; commanded ≠ delivered ≠ reported.
- **Controllers:** `APIDController`, `NMPCController`, `TubeMPCController`, `SMPCController`, `MPCController` (prediction×path×terminal), `DualController`.
- **Estimators:** `EKFConfig`, `UKFConfig`, `ParticleFilterConfig`, `HorizonEstimator` (with constraints), `KalmanConfig`.

Arrival prior must underbound — err small.

## 5. Results / Scenarios / OPE / SysID

```julia
metrics_report(trace); gri(trace); plot_glucose_trace(trace)
scenario_names(); resolve(scenario(:three_meals), model)
sample_params(HovorkaWilinskaCohort(), rng); parse_ohio_xml(path)
ds = LoggedDataset(trace); ope_report(ModelBasedCounterfactual(model, new_ctrl, est, sensor, actuator), ds)
identifiability(SysIDProblem(...)); sindy(X, Ẋ, PolynomialLibrary(2))
```

OPE tiers: `:paired_exact` > `:model_transfer` > `:surrogate`. All standard scenarios are `provenance=:invented`.

## 6. Offset-free, registry, interop

Offset-free implements algebra but doesn't remove offset — needs augmented `(x,d)` estimator.

Registry: `api_construct(:controller,"nmpc", Dict(...); ctx=(model=m,))`. 27 `@ccallable` entries, `build/igc.h`, examples in `examples/`.

Refusing stubs: `SmoothingArrival`, `InputDisturbance`, IS/DR, `BootstrapCohort`, sysID fitting, plus missing-model stubs (`RoyParkerExerciseModel` etc.).

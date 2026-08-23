# Feature Tracking

What exists, what does not, and what is deliberately withheld.

## Core pipeline — all implemented

- Hovorka `advance` (ODE + ZOH), `simulate` loop, sensor/actuator (sample-and-hold), UKF/NMPC (Optim.jl), `MealSignal`, `SimulationTrace`, metrics, plotting, OhioT1DM ingest, synthetic cohort (log-normal, `provenance=:approximate`).
- 4619 passing tests; 3 report Broken -- one `@test_broken` (the offset-free correction) and two `@test_skip`s in the Supposition stubs: smoke, generation, ordering, linearization, dual-control, tuning, extensions, uncertainty, patients, OPE, examples, doc hooks.

## Implemented subsystems

- **OPE:** direct method with tiers `:paired_exact` > `:model_transfer` > `:twinned` > `:surrogate` (`:twinned` = a converged, identifiable digital twin fitted to the subject's own record); IS/DR compute ESS then refuse.
- **Scenarios:** `:fasting` etc. via `resolve` (all `provenance=:invented`).
- **Linearization consumers:** `LinearMPCController`, `KalmanConfig` and `LQRController` all take a shared `LinearizedModel` and `GainSchedule`, so a controller and filter provably schedule on the same linearization. `glucose_operating_points` places points at named glucose levels by pinning the glucose state and solving the rest to equilibrium.
- **Composable MPC/MHE:** `MPCController` ≡ `NMPCController` etc.; `HorizonEstimator` with `NonnegativeStates`.
- **Registry API:** `src/api/registry.jl`; matrices via scale; `test_api_conformance.jl` guards.
- **DesignPlantBridge:** cross-model channel/units conversion.
- **Static analysis:** Aqua passes; JET via `IGC_JET=1`.
- **Tuned defaults:** `scripts/tune_matrix.jl` fills a (component × design-model) grid — every controller and estimator against Hovorka, Bergman and UVA/Padova — writing `src/simulation/tuned_values.jl`. Constructors read it via `tuned_or`/`tuned_qr`; an untuned pair returns `nothing` rather than another model's gains. Each entry carries the objective that produced it, and that objective is a placeholder (the 5:1 hypo-to-hyper weighting is conventional, not derived).
- **Units:** declared per model. `glucose_units` and `insulin_units` both travel in the baked artifact; `PmolPerKgPerMin` conversions refuse without a body weight. Conversion happens at interfaces (`DesignPlantBridge`), never inside a model.

## Interop — Julia, Python, C

Package compilation completed, ABI tested against C function calls.
`create_library` emits a shared library exporting 28 `igc_` symbols that
match `build/igc.h` exactly, built with the multiversioned cpu_target so
it is not pinned to the build host. A C caller reproduces the Julia
trajectory to the bit. Python needs no adapter (juliacall). MATLAB is
wired through the same header but has not been exercised.

## Deferred / gaps

Exercise channel, `patekSilico2009` protocol transcription, BO/differentiable tuning, GRI weights (`UNVERIFIED`).

## Nice-to-have (future, not yet implemented)

- **Benchmarking / cross-correlation scoring:** standardized benchmarking harness and cross-correlation scoring for comparing simulated traces against reference signals or ingested data; composable scoring functions (correlation, coherence, lag analysis) with user-selectable metrics.
- **Residuals calculation and analysis:** model residuals against ingested data (e.g., OhioT1DM) — residual time series, residual statistics, autocorrelation/Ljung-Box diagnostics, and residual-vs-prediction plots for model validation; intended as a future analysis layer, not yet implemented.

## Missing (named stubs that throw with citation)

Models: `RoyParkerExerciseModel`, `DeichmannExerciseModel`, `JacobsExerciseModel`, `VisentinCircadianModel`, `UVAPadovaFullModel`. Controllers: `RunToRunController`, `FuzzyLogicController`, etc. Stubs: `ScheduledPrediction`, `InputDisturbance`, `SmoothingArrival`, IS/DR, `BootstrapCohort`, sysID fitting.

## UVA/Padova insulin sensitivity — open question, not a units bug

At `basal_scale = 1.0` the weight-rule basal converts to 1.1458 pmol/kg/min
on the UVA/Padova approximation — a ratio of 2.6 against that model's own
`equilibrium_basal`, closely matching Hovorka's 2.17. **The unit conversion
is correct.** Yet that basal scores 58.11 where Hovorka at ratio 2.17 scores
7.44, and tuning drives UVA/Padova to `basal_scale = 0.0176` — about 20x
BELOW its own equilibrium basal — to reach 5.966.

A basal far below equilibrium should let glucose rise, so either the model
is far more insulin-sensitive than Hovorka, or `equilibrium_basal` is
solving something other than what the closed loop experiences on it. This
model is `:approximate` with round-number parameters, so heightened
sensitivity is the likelier explanation, but it is not established.

The bit-identical `0.017634288197150905` seen across three separate passes
is DETERMINISM, not evidence of a defect: same seed, same `[1,1,1]` start,
same bounds. Hovorka's `0.9504409265849878` reproduces identically too.

## No dimensional analysis — verified 2026-08-12

There is **no functional dimensional check**, for three independent
reasons:

1. Nothing in `src/`, `test/` or `gen/` calls `check_units` or `validate`.
2. `ModelingToolkit.check_units` is a NO-OP in 11.37.1 —
   `check_units(_...) = true` in ModelingToolkitBase's `unit_check.jl`,
   returning `true` for any argument including nonsense. The working
   implementation moved to `MTKDynamicQuantitiesExt`, loaded only when
   DynamicQuantities is imported. An API that always succeeds is worse
   than a removed one: calling it looks like a passing check.
3. Hovorka's 37 `[unit=...]` annotations are **Unitful**, and Unitful is
   no longer a ModelingToolkit dependency at all.

Unitful remains load-bearing for baking — `Unitful.ustrip` strips units off
parameter defaults in `gen/generate.jl` — but that is conversion, not
validation. The annotations are documentation: they record each quantity's
intended dimension, and a wrong equation would not be caught.

Getting a real check means adding DynamicQuantities and porting the
annotations. `test/test_units_bridge.jl` pins the current no-op behaviour
so an MTK upgrade that restores checking surfaces as a failure.

Distinct from the `UnitSystem` machinery (`src/units/unit_system.jl`),
which converts glucose and insulin at component interfaces at runtime and
IS tested. That is interface conversion, not dimensional analysis of the
model equations.

## Bergman has no meal submodel — measured 2026-08-15

`D(G) ~ ... + D_g_b/V_G` injects ingested glucose straight into the central
compartment. Hovorka has a two-compartment gut chain and UVA/Padova a
three-compartment one; the minimal model has none.

Measured open loop (`oneoff/t1_3_meal_commensurate.jl`): peak ~2x higher
than the other two, time-to-peak FIXED at 75 min regardless of dose while
theirs moves with dose, and the lowest incremental AUC despite the highest
peak — a tall narrow spike rather than a broad curve.

Structural and documented, not a defect. It means Bergman must not be used
for meal-response work, and meal rejection tuned against it will not
transfer to either other model. Separate from, and additional to, its
existing `design_capable`-only status.

## Open capability gaps

Time-varying `patient_params`, circadian variability, validation vs real trajectories. Refs to obtain: `oref0` test vectors. (Jacobs 2015 and MD-Logic have arrived as `jacobsIncorporating2015` and `atlasMDLogic2010`; what remains for those is transcription, not sourcing.)

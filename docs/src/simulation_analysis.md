# Simulation, Metrics & Visualization

```
(output, new_state) = step(config, state, input, t)
```

```@docs
Patient
TickContext
simulate
measure
deliver
report_actuation
advance
SimulationTrace
BatchRun
run_batch
successful_traces
failed_runs
aggregate_metrics
evaluate_config
initial_state
compare_controllers
ParallelismPolicy
SerialExecution
BatchParallel
InnerParallel
ensemble_algorithm
propagate_ensemble
TuningScenario
tuning_objective
tune
TuningResult
report_markdown
write_report
overshoot
time_above_range
time_below_range
time_in_range
rise_time
settling_time
TIR_LOWER
TIR_UPPER
TBR_LEVEL2
TAR_LEVEL2
time_below_range_level1
time_below_range_level2
time_above_range_level1
time_above_range_level2
mean_glucose
coefficient_of_variation
gmi
consensus_summary
AbstractObjectiveFunction
LinearWeightedObjective
AsymmetricPenaltyObjective
ProductObjective
ChebyshevObjective
FittedObjective
trace_metrics
plot_glucose_trace
plot_control_input
plot_estimate_vs_true
plot_comparison
plot_cvga
CVGA_MIN_BREAKS
CVGA_MAX_BREAKS
```

- `run_batch(; parallel=true)` is seed-safe. One parallelism level at a time.
- Per tick (UKF+NMPC h=6): ~21 sigma solves, ~3360 NMPC solves; no GPU path.

# src/api/audience.jl — audience classification (:user/:extension/:internal) [TEX:audience]
# Data table checked by test_audience.jl and rendered into api_reference.md.

"""    AUDIENCE — Dict mapping exported callables to :user/:extension/:internal. """
const AUDIENCE = Dict{Symbol,Symbol}()

# ── :extension — the generic functions the architecture dispatches through
for s in (
    # A model implements these.
    :state_names, :advance, :continuous_rhs, :observable_value,
    :observable_names, :control_input_names, :disturbance_input_names,
    :state_scales, :nonnegative_states, :glucose_units, :glucose_observable,
    :is_simulator_capable, :is_design_capable, :fidelity, :parameter_names,
    :parameter_jacobian, :param_vector, :var_symbol, :component_model,
    :source_model, :model_key, :registry_model, :registry_state_names,
    # Soft-dependency accessors. USER-callable: `symbolic_model` is how a
    # caller reaches the live-symbolic path now that it is an extension, and
    # `symbolic_available` is how they check before trying. The two registry
    # accessors are for anyone walking MODEL_REGISTRY (gen/ does).
    :symbolic_model, :symbolic_available, :registry_construct, :registry_system,
    :bakeable, :effective_patient_params,
    # The analysis primitives an extension overrides or builds on:
    # `scale_vector` reads `state_scales`, `numerical_rank` and
    # `lie_derivatives`/`lie_bracket` are the numerical kernels every
    # analysis in analysis/ funnels through.
    :scale_vector, :numerical_rank, :lie_derivatives, :lie_bracket,
    # A controller implements these.
    :step_control, :initial_state, :controller_observable,
    # An estimator implements these.
    :step_estimator, :belief_mean, :belief_covariance, :estimator_metrics_numeric,
    # A sensor / actuator / disturbance implements these.
    :measure, :deliver, :sensed_names, :channel_names, :step_disturbance,
    :signal_value, :initial_sensor_states, :initial_noise_state,
    :initial_fault_state, :initial_delivery_state,
    :sample_noise, :apply_fault, :apply_coupling, :apply_delivery,
    # Strategy families: MPC prediction / path cost / terminal cost,
    # MHE window / arrival / constraint, stage costs, adaptation laws.
    :predict_trajectories, :prepare_prediction!, :path_cost, :add_terminal,
    :trim_window!, :arrival_weight, :arrival_matrix, :propagate_arrival,
    :constraint_bounds, :retarget, :retarget_controller,
    :adapt_gains, :probe_reward, :information_reward,
    # Cohort generators, SINDy libraries and derivative estimators.
    :sample_params, :sample_parameter, :library_terms, :estimate_derivatives,
    :library_options, :iob_fraction, :update_settings, :log_likelihood,
    # Implemented or called when writing a new controller / estimator /
    # prediction strategy rather than when running a simulation.
    :rollout_states, :solve_box_mpc, :measurement_map, :fresh_indices,
    :exogenous_values, :warm_start, :input_vector,
)
    AUDIENCE[s] = :extension
end

# ── :user — the intended entry points
for s in (
    # Models
    :baked_hovorka, :baked_bergman, :baked_uva_padova, :baked_models_available,
    :linearize_model, :discrete_jacobian, :build_linearization,
    :default_operating_points, :glucose_operating_points, :equilibrium_basal,
    :nominal_state, :find_equilibrium,
    :glucose_state, :check_basal_scale, :insulin_units, :insulin_unit,
    :MealUnit, :MmolGlucose, :MgGlucose, :meal_unit, :meal_units, :meal_amount,
    # signal_design.jl — extension surface for input design
    :AbstractProbeSignal, :render, :probe_params, :with_params,
    :MultisineSignal, :schroeder_phases, :log_frequency_grid,
    :model_time_constants, :PRBSSignal, :ChirpSignal, :PulseTrainSignal,
    :SignalConstraints, :sample_signal, :state_transition_rollout,
    :state_information, :target_information, :e_optimality, :t_optimality,
    :unobservability_index, :ProbeDesign, :probe_objective, :design_probe,
    :information_report, :designed_waveform_library, :ProbeSpec,
    :default_probe_spec, :signal_library, :signal_libraries_available,
    :GLUCOSE_MOLAR_MASS,
    :PmolPerKgPerMin, :PMOL_PER_MILLIUNIT, :glucose_target, :glucose_target_band,
    :GLUCOSE_TARGET_MMOL, :GLUCOSE_TARGET_BAND_MMOL,
    :is_equilibrium, :equilibrium_report, :equilibrium_residual,
    :scheduled_dynamics, :scheduled_point, :select_point, :operating_points,
    :nearest_scaled_point, :schedule_indices, :blend_weights, :blended_affine,
    :discretize_affine,
    # Simulation
    :simulate, :run_batch, :evaluate_config, :propagate_ensemble,
    :ensemble_report, :ensemble_algorithm, :successful_traces, :failed_runs,
    :aggregate_metrics, :aggregate_error, :behavior_trace, :trace_states,
    # Metrics
    :metrics_report, :trace_metrics, :available_metrics, :numeric_metrics,
    :time_in_range, :time_above_range, :time_below_range,
    :time_above_range_level1, :time_above_range_level2,
    :time_below_range_level1, :time_below_range_level2,
    :mean_glucose, :glucose_sd, :coefficient_of_variation, :gmi, :j_index,
    :m_value, :mage, :conga, :lbgi, :hbgi, :risk, :risk_stage_cost,
    :risk_symmetrization, :low_risk, :high_risk, :gri, :gri_zones,
    :total_insulin, :auc_above, :auc_below, :overshoot, :rise_time,
    :settling_time, :convergence_time, :iae, :ise, :itae, :disturbance_rate,
    :meal_rate, :state_rmse, :state_bias, :state_errors, :observable_rmse,
    :weighted_state_rmse, :state_importance, :state_weights,
    :nees, :gaussian_loglik, :trace_glucose_units,
    :to_mmoll, :to_mgdl, :mgdl_to_mmol, :mmol_to_mgdl, :convert_glucose_units,
    # Reporting and plotting
    :report_markdown, :write_report, :report_actuation, :estimator_report,
    :consensus_summary, :cohort_summary, :probe_summary, :sindy_report,
    :compare_controllers, :axis_labels, :plottable, :provenance_style,
    :plot_records, :plot_estimator_states, :observed_states, :plot_glucose_trace, :plot_control_input,
    :plot_comparison, :plot_cvga, :plot_estimate_vs_true,
    # Scenarios, cohorts, real data
    :scenario, :scenario_names, :resolve, :scenario_provenance_warning,
    :identity_scenario, :generate_cohort, :default_hovorka_specs,
    :parse_ohio_xml, :parse_ohio_timestamp, :parse_attributes,
    :ohio_glucose_series, :ohio_insulin_series, :ohio_meals, :ohio_trace,
    :ohio_patient, :ohio_time_origin, :load_ohio_patient,
    :validate_ohio_record, :ascii_field_aliases,
    # Tuning
    :tune, :autotune, :tuning_objective, :tuning_scenarios, :tuned_defaults,
    :tuned_summary, :register_tuned!, :evaluate_library, :evaluate_policy,
    :calibrate_process_noise, :calibrate_initial_covariance, :consistency_report, :filter_nees,
    # Off-policy evaluation
    :logged_dataset, :ope_report, :ope_coverage, :ope_validity,
    :twin_and_replay, :synthetic_datasets, :tier_rank,
    :compare_policies,
    # System identification and dual control
    :identifiability, :identify, :sindy, :gelman_rubin,
    :effective_sample_size, :log_posterior, :log_likelihood, :log_prior, :sindy_equations, :ensemble_sindy,
    :stable_terms, :stlsq, :hankel_embedding, :build_patient_problem,
    :fisher_information, :sensitivity_rollout, :d_optimality, :a_optimality,
    :select_probe, :probe_amplitude, :passthrough_waveform,
    :random_waveform_library, :output_deviation_cost,
    # The API surface itself
    :api_kinds, :api_names, :api_entry, :api_params, :api_construct,
    :register_api!, :api_simulate, :api_trace_series, :api_trace_series_names,
    :api_trace_metric, :api_metric_names, :api_state_names,
    :api_observable_names, :api_observable, :api_advance, :api_linearize,
    :api_discrete_jacobian, :api_parameter_jacobian,
    # Covariance construction — the documented alternative to `I`
    :scaled_covariance,
    # The clinical baseline and its parts.
    :iob, :current_iob, :announced_carbs, :missing_model_error,
    :default_therapy, :tuned_or, :tuned_qr,
    :AugmentedEKFConfig, :AugmentedEKFState, :augmented_for_offset_free, :belief_disturbance,
    :LQRController, :LQRState, :ZoneMPCController, :ZoneMPCState,
    :prepare_from_scenario, :prepare_from_table, :prepare_from_states,
    :run_canonical, :simulate_evolution, :SimulationInputs,
    :unit_system, :glucose_unit, :unit_symbol, :unit_label, :convert_value,
    :same_units, :to_design, :to_plant, :bridge_reading, :bridge_command,
    :bridge_summary,
    :settings, :rebuild_inner,
    # Reading a SensorReading. The guide tells callers to check freshness
    # before treating a value as new, so these are recommended API and were
    # falling through to :internal — caught by cross-checking this table
    # against the guide rather than by reading either alone.
    :has_fresh, :has_dropout,
    # Diagnostics a user runs deliberately.
    :check_state_domain, :check_patient_params, :check_model_consistency,
    :disturbance_rank_ok, :tracking_stage_cost,
    # Parallelism policy, chosen per batch run.
    :SerialExecution, :BatchParallel, :InnerParallel,
    # Structural analysis (analysis/) — asked about a model, deliberately,
    # before a controller or estimator is designed against it. The three
    # top-level questions plus the report they all return.
    :reachability, :observability, :structural_identifiability,
    :accessibility, :lie_observability, :symbolic_lie_observability, :MAX_SYMBOLIC_EXPR_CHARS, :empirical_observability_gramian,
    :RankAnalysis, :spectral_gap, :analysis_reference, :ANALYSIS_REFERENCES,
    :identifiable_parameter_names, :measurement_jacobian, :input_jacobian,
    # The individual matrices and Gramians, for a user who wants the object
    # rather than the verdict.
    :controllability_matrix, :observability_matrix, :controllability_gramian,
    :observability_gramian, :finite_horizon_gramian, :staircase_subspace,
    :pbh_analysis, :is_hurwitz,
    # Declared-but-unimplemented analyses; callable so they refuse loudly.
    :analyze,
    # This table's own accessors.
    :audience, :audience_summary,
)
    AUDIENCE[s] = :user
end

"""    audience(name) -> :user/:extension/:internal (default :internal). """
audience(name::Symbol) = get(AUDIENCE, name, :internal)

"""    audience_summary() -> (user, extension, classified) counts. """
function audience_summary()
    u = count(==(:user), values(AUDIENCE))
    e = count(==(:extension), values(AUDIENCE))
    return (user = u, extension = e, classified = length(AUDIENCE))
end

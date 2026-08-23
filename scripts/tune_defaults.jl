# scripts/tune_defaults.jl — autotune controller gains (placeholder objective).
using InsulinGlucoseControl
using LinearAlgebra, Random, Printf

const MODEL = baked_hovorka((BW = 70.0,))
const NAMES = state_names(MODEL)
const X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                 :s1=>0.0,:s2=>0.0,:I_t=>5.0,:G1=>0.0,:G2=>0.0)[s] for s in NAMES]

sensor()   = SensorModel(MODEL, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
actuator() = ActuatorModel(MODEL, [ChannelActuatorConfig(:U_i)])
estimator() = UKFConfig(MODEL, sensor(), scaled_covariance(MODEL, 0.01), reshape([0.01], 1, 1))
patient()  = Patient(:tune, (BW = 70.0,), X0, :synthetic)
profile()  = DisturbanceProfile([MealSignal(277.0, 60.0), MealSignal(194.0, 60.0)])

# Placeholder weighting. Out-of-range dominates, hypoglycemia is penalised
# five times harder than time-above (the standard asymmetry), and IAE and
# insulin enter with small weights so they break ties without driving the
# solution. These numbers are a starting point, NOT a clinical judgement.
const WEIGHTS = Dict(:out_of_range => 10.0, :time_below => 50.0,
                     :iae => 1e-4, :total_insulin => 1e-5)

const N_RUNS    = 10
const TSPAN     = (0.0, 360.0)   # 6 h — two meals resolve; keeps the sweep affordable
const ITERS     = 15   # enough to confirm the tuner moves; not a converged optimum

"""Each entry: label, parameter names, starting point, bounds, and a builder."""
function controller_specs()
    est = estimator()
    return [
        (label = "NMPC", pnames = ["Q_cost","R_cost"], x0 = [1.0, 0.01],
         lo = [1e-3, 1e-6], hi = [1e3, 1.0],
         build = p -> (NMPCController(MODEL, 6, 5.0, 6.0;
                                       Q_cost = abs(p[1]), R_cost = abs(p[2])), est)),
        (label = "LinearMPC", pnames = ["Q_cost","R_cost"], x0 = [1.0, 0.01],
         lo = [1e-3, 1e-6], hi = [1e3, 1.0],
         build = p -> (LinearMPCController(
                          build_linearization(MODEL; points = [OperatingPoint(:mid, X0)], dt = 5.0),
                          6, 5.0, 6.0; Q_cost = abs(p[1]), R_cost = abs(p[2])), est)),
        (label = "APID", pnames = ["Kp","Ki","Kd"], x0 = [0.05, 1e-4, 0.5],
         lo = [1e-4, 0.0, 0.0], hi = [10.0, 1e-1, 50.0],
         build = p -> (APIDController(MODEL, abs(p[1]), abs(p[2]), abs(p[3]), 6.0, 5.0;
                                       u_max = 100.0), est)),
        (label = "TubeMPC", pnames = ["Q_cost","R_cost"], x0 = [1.0, 0.01],
         lo = [1e-3, 1e-6], hi = [1e3, 1.0],
         build = p -> (TubeMPCController(MODEL, 6, 5.0, 6.0;
                                          Q_cost = abs(p[1]), R_cost = abs(p[2])), est)),
        (label = "SMPC", pnames = ["Q_cost","R_cost"], x0 = [1.0, 0.01],
         lo = [1e-3, 1e-6], hi = [1e3, 1.0],
         build = p -> (SMPCController(MODEL, 6, 5.0, 6.0;
                                       Q_cost = abs(p[1]), R_cost = abs(p[2]),
                                       n_scenarios = 3), est)),
    ]
end

"""One run at a given parameter vector, reporting control AND estimator metrics."""
function evaluate(build, params)
    ctrl, est = build(params)
    tr = simulate(MODEL, ctrl, initial_state(ctrl), sensor(), actuator(),
                  est, initial_state(est, copy(X0), scaled_covariance(MODEL, 0.1)),
                  patient(), profile(), TSPAN, 5.0;
                  rng = MersenneTwister(4242), label = "eval")
    return metrics_report(tr; target = 6.0), estimator_report(tr)
end

function main()
    @printf("%-11s %-22s %10s %10s %8s %8s %9s %9s\n",
            "controller", "params", "score0", "score*", "mean g", "insulin",
            "est RMSE", "conv (min)")
    println("-"^96)
    flush(stdout)

    for spec in controller_specs()
        t0 = time()
        res = autotune(model = MODEL, sensor = sensor(), actuator = actuator(),
                        patient = patient(), profile = profile(),
                        build = spec.build, x0 = copy(spec.x0), weights = WEIGHTS,
                        n_runs = N_RUNS, method = :nelder_mead, tspan = TSPAN, dt = 5.0,
                        lower = spec.lo, upper = spec.hi, iterations = ITERS,
                        target = 6.0)

        c0, e0 = evaluate(spec.build, spec.x0)
        c1, e1 = evaluate(spec.build, res.params)
        score0 = sum(w * get(trace_metrics_of(spec.build, spec.x0), k, 0.0)
                     for (k, w) in WEIGHTS)

        @printf("%-11s %-22s %10.4g %10.4g %8.2f %8.1f %9.4f %9s   (%.0fs)\n",
                spec.label,
                join(["$(n)=$(round(v, sigdigits=3))" for (n,v) in zip(spec.pnames, res.params)], " "),
                score0, res.score, c1[:mean_glucose], c1[:total_insulin],
                e1[:mean_aggregate_error],
                isfinite(e1[:convergence_time]) ? string(round(e1[:convergence_time])) : "never",
                time() - t0)
        @printf("%-11s %-22s %10s %10s %8.2f %8.1f %9.4f\n",
                "", "  (starting point)", "", "",
                c0[:mean_glucose], c0[:total_insulin], e0[:mean_aggregate_error])
        flush(stdout)
    end
end

"""Score at a given parameter vector, for the before/after comparison."""
function trace_metrics_of(build, params)
    ctrl, est = build(params)
    tr = simulate(MODEL, ctrl, initial_state(ctrl), sensor(), actuator(),
                  est, initial_state(est, copy(X0), scaled_covariance(MODEL, 0.1)),
                  patient(), profile(), TSPAN, 5.0;
                  rng = MersenneTwister(4242), label = "eval")
    return trace_metrics(tr; target = 6.0)
end

main()

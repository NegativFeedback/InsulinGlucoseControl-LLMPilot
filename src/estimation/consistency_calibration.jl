# src/estimation/consistency_calibration.jl
#
# Finding the process-noise scale that makes a filter CONSISTENT.
#
# ═════════════════════════════════════════════════════════════════════════
# Derivation, the Q sweep and the corrected diagnosis:
#   tex/main.tex [TEX:nees-calibration]
#
# THE MEASUREMENT THAT MOTIVATED THIS (2026-08-08)
#
# A stock UKF run reported NEES/n = 7.76 — the covariance roughly eight
# times too small for the errors actually being made — and that was
# recorded as a filter defect, with a normalized or square-root UKF
# implied as the remedy.
#
# THAT DIAGNOSIS WAS WRONG, and sweeping the process-noise scale on the
# `:three_meals` scenario shows why:
#
#     Q scale   NEES/n
#     0.001      7.195
#     0.01       1.383
#     0.1        0.131
#     1.0        0.092
#     10.0       0.089
#
# NEES is dominated by Q and saturates for large Q. Varying R across two
# decades moves it from 2.12 to 1.35 — a fraction of the same effect.
#
# So the filter was not losing covariance to rounding; it was being TOLD
# its model was more trustworthy than it is. A square-root formulation
# guarantees positive-definiteness and improves conditioning — both real
# benefits — and would have changed this number by nothing, because
# nothing here was numerically ill-conditioned. Reaching for it would have
# been treating a symptom in the wrong organ.
#
# NEES IS ALSO SCENARIO-DEPENDENT. The 7.76 and the 1.383 above are
# different experiments, not a before/after. A consistency number without
# the scenario that produced it is not interpretable, which is one of the
# concrete reasons `simulation/scenarios.jl` exists.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THIS IS A CALIBRATION AND NOT A FIX
#
# Q is a MODELLING statement: "this is how much my model is wrong per unit
# time." Choosing it to make NEES come out at 1 is choosing it to match
# observed error, which is legitimate and standard, but it is fitting a
# noise parameter to a scenario — the calibrated value is only valid for
# the scenario, plant and horizon it was calibrated on. Reporting one
# without those is the same error as reporting a NEES without them.
#
# `autotune` does not tune Q or R at all; it tunes controller gains. That
# is the actual gap this exposes, and it is the estimator half of the
# tuning literature recorded in `simulation/tuning.jl`
# (`yanSelftuning2024`, `wangDifferentiable2022`,
# `nejatbakhshesfahaniMultiObjective`).

"""
    ConsistencyResult

    q_scale   :: Float64   — the calibrated process-noise scale
    nees      :: Float64   — NEES/n achieved at that scale
    bracket   :: Tuple{Float64,Float64}  — the bracket searched
    converged :: Bool
    evaluations :: Int
    scenario  :: Symbol
    trace     :: Union{SimulationTrace,Nothing}

`nees` is the RATIO NEES/n, so 1.0 is a consistent filter, above 1 is
overconfident and below 1 is conservative.
"""
struct ConsistencyResult
    q_scale::Float64
    nees::Float64
    bracket::Tuple{Float64,Float64}
    converged::Bool
    evaluations::Int
    scenario::Symbol
    trace::Union{SimulationTrace,Nothing}
end

"""
    filter_nees(build_estimator, model, scen; q_scale, plant, controller, kwargs...)
        -> (nees_ratio, trace)

Run one standard scenario and report NEES/n.

`build_estimator(model, sensor, Q, R)` constructs the filter, so this works
for any estimator carrying a covariance — UKF, EKF, KF. MHE and FIE carry
none and `estimator_report` returns `nothing` for them, which surfaces here
as `NaN` rather than a fabricated number.
"""
function filter_nees(build_estimator, model::AbstractModel,
                      scen::StandardScenario;
                      q_scale::Real = 0.01, r_variance::Real = 0.01,
                      # P0 IS A KNOB BECAUSE IT IS THE DOMINANT TERM.
                      # Measured 2026-08-15: NEES saturates at 0.38 as
                      # q_scale -> 0, so no Q makes this filter consistent.
                      # The initial covariance is what the estimate is drawn
                      # from AND what the filter claims, so it sets the
                      # scale the whole run inherits.
                      p0_scale::Real = 0.1,
                      plant::AbstractModel = model,
                      build_controller = (m, s) -> NMPCController(m, 6, s.dt,
                          resolve(s, m).target),
                      build_controller_state = c -> NMPCState(c.horizon),
                      noise = GaussianNoise(0.1))
    r = resolve(scen, plant)
    sensor = SensorModel(plant, [StateSensorConfig(glucose_observable(plant), 5.0;
                                  noise_model = noise)])
    Q = scaled_covariance(model, Float64(q_scale))
    R = Matrix(Float64(r_variance) * LinearAlgebra.I,
                length(sensed_names(sensor)), length(sensed_names(sensor)))
    est = build_estimator(model, sensor, Q, R)
    ctrl = build_controller(model, scen)
    tr = simulate(plant, ctrl, build_controller_state(ctrl), sensor,
                   ActuatorModel(plant, [ChannelActuatorConfig(
                       first(control_input_names(plant)))]),
                   # THE ESTIMATE STARTS CONSISTENT WITH P0, NOT AT THE TRUTH.
                   #
                   # This was `copy(r.x0)` — the filter initialised at the
                   # exact true state while being told it was 10% uncertain.
                   # That is not a consistency test: NEES measures error
                   # against claimed covariance, and starting with zero error
                   # makes the initial NEES zero by construction.
                   #
                   # It went unnoticed while `FASTING_STATE_MMOL` was not an
                   # equilibrium: the plant immediately moved away from the
                   # initial state and manufactured the error the calibration
                   # was implicitly relying on. Deriving the fasting states
                   # from each model's own equilibrium (2026-08-15) removed
                   # that transient and NEES collapsed to 0.297, unreachable
                   # by bisecting Q over (0,1) because the dominant term is
                   # P0 rather than Q.
                   #
                   # Drawing x̂0 ~ N(x0, P0) is what P0 ASSERTS, and it is
                   # also the realistic case: a deployed filter never knows
                   # the patient's state.
                   est, initial_state(est,
                        r.x0 .+ sqrt.(LinearAlgebra.diag(scaled_covariance(model, p0_scale))) .*
                                randn(MersenneTwister(scen.seed + 1), length(r.x0)),
                        scaled_covariance(model, p0_scale)),
                   r.patient, r.profile, scen.tspan, scen.dt;
                   rng = MersenneTwister(scen.seed), label = "nees")
    rep = estimator_report(tr)
    return (get(rep, :nees_ratio, NaN), tr)
end

"""
    calibrate_process_noise(build_estimator, model, scenario_name; ...)
        -> ConsistencyResult

Find the process-noise scale at which NEES/n ≈ 1 on a named standard
scenario, by bisection on `log10(q_scale)`.

## Why bisection on a log scale, and why that is safe here

NEES/n is monotonically DECREASING in the process-noise scale — more
assumed model error means a larger covariance means smaller normalised
errors. That monotonicity is what makes bisection valid, and it was
verified by sweep before this was written rather than assumed: 7.195,
1.383, 0.131, 0.092, 0.089 across four decades.

The search is on `log10` because the useful range spans decades and a
linear bisection would spend every iteration in the flat saturated
region above the answer.

SATURATION IS REAL and is why the bracket is checked. Beyond a certain Q
the filter simply follows the measurement and NEES stops responding
(0.092 -> 0.089 for a tenfold increase). If the target is not bracketed,
this reports `converged = false` with the bracket it searched instead of
returning the endpoint as though it were a solution.
"""
function calibrate_process_noise(build_estimator, model::AbstractModel,
                                  scenario_name::Symbol;
                                  target::Real = 1.0,
                                  bracket::Tuple{<:Real,<:Real} = (1e-4, 1e1),
                                  rtol::Real = 0.05, max_evals::Int = 20,
                                  kwargs...)
    scen = scenario(scenario_name)
    lo, hi = Float64(bracket[1]), Float64(bracket[2])
    0 < lo < hi || throw(ArgumentError("bracket must satisfy 0 < lo < hi, got $bracket"))
    evals = 0
    f(q) = (evals += 1; first(filter_nees(build_estimator, model, scen;
                                           q_scale = q, kwargs...)))

    n_lo, n_hi = f(lo), f(hi)
    isnan(n_lo) && throw(ArgumentError(
        "estimator reports no NEES — it carries no covariance (MHE and FIE " *
        "do not). Consistency calibration needs one."))
    # Monotone decreasing, so the target must sit between the endpoints.
    if !(n_hi <= target <= n_lo)
        return ConsistencyResult(n_lo <= target ? lo : hi,
                                  n_lo <= target ? n_lo : n_hi,
                                  (lo, hi), false, evals, scenario_name, nothing)
    end

    a, b = log10(lo), log10(hi)
    q, nq = lo, n_lo
    while evals < max_evals
        mid = (a + b) / 2
        q = 10.0^mid
        nq = f(q)
        abs(nq - target) <= rtol * target && break
        nq > target ? (a = mid) : (b = mid)   # too confident -> raise Q
    end
    _, tr = filter_nees(build_estimator, model, scen; q_scale = q, kwargs...)
    return ConsistencyResult(q, nq, (lo, hi), abs(nq - target) <= rtol * target,
                              evals, scenario_name, tr)
end

"""
    consistency_report(r::ConsistencyResult; io = stdout)

Print a calibration with the caveat attached to the number.
"""
function consistency_report(r::ConsistencyResult; io::IO = stdout)
    println(io, "Filter consistency calibration — scenario :", r.scenario)
    println(io, "  q_scale     ", r.q_scale, r.converged ? "" : "  (NOT CONVERGED)")
    println(io, "  NEES/n      ", round(r.nees; digits = 4),
            r.nees > 1.2 ? "   overconfident" :
            r.nees < 0.8 ? "   conservative" : "   consistent")
    println(io, "  bracket     ", r.bracket, "   evaluations ", r.evaluations)
    r.converged || println(io, "  ! target not bracketed — NEES saturates in Q, so a ",
                            "target below the\n    large-Q asymptote is unreachable.")
    println(io, "  NOTE: valid for THIS scenario, plant and horizon only. Q is a ",
            "modelling\n  statement; calibrating it to observed error fits it to the ",
            "experiment.")
    return nothing
end

"""
    calibrate_initial_covariance(build_estimator, model, scenario_name;
                                 bracket = (1e-4, 1e-1), target = 1.0, ...)
        -> ConsistencyResult

Find the INITIAL-covariance scale at which NEES/n ≈ 1, by bisection on
`log10(p0_scale)`.

# WHY THIS EXISTS ALONGSIDE `calibrate_process_noise`

Because Q is not the binding parameter for this filter and model, and
calibrating it cannot reach consistency at all. Measured 2026-08-15 on
Hovorka + UKF + `:three_meals`:

    q_scale   1e-10  1e-8   1e-6   1e-4   1e-2   1.0
    NEES/n    0.382  0.382  0.334  0.229  0.140  0.095

NEES SATURATES at 0.38 as q -> 0. There is no process-noise scale that
makes this filter consistent, so `calibrate_process_noise` correctly
reports `converged = false` and the failure is in the question, not the
search.

P0 does cross the target:

    p0_scale  1e-3   1e-2   3e-2   1e-1
    NEES/n    1.157  0.863  0.434  0.140

That is the expected structure once the initial estimate is drawn from P0
rather than started at the truth: P0 sets the scale of the error the filter
must then shrink, and it appears in both the draw and the claim, so it
dominates a run that starts at a genuine equilibrium. The Q sweep recorded
in `calibrate_process_noise`'s docstring (7.195 down to 0.089, crossing 1)
predates the equilibrium fasting states — the plant then diverged
immediately and manufactured error the calibration was implicitly using.

# THE BRACKET IS NARROWER THAN Q'S, DELIBERATELY

NEES is monotone in p0 over (1e-4, 1e-1) but turns at the top: 0.097 at
0.3 and 0.111 at 1.0. Bisection needs monotonicity, so the upper end stops
below the turn rather than spanning a range where the premise fails.
"""
function calibrate_initial_covariance(build_estimator, model::AbstractModel,
                                       scenario_name::Symbol;
                                       bracket::Tuple{<:Real,<:Real} = (1e-4, 1e-1),
                                       target::Real = 1.0, rtol::Real = 0.1,
                                       max_evals::Int = 20, kwargs...)
    scen = scenario(scenario_name)
    lo, hi = Float64(bracket[1]), Float64(bracket[2])
    0 < lo < hi || throw(ArgumentError("bracket must satisfy 0 < lo < hi, got $bracket"))
    evals = 0
    f(p) = (evals += 1; first(filter_nees(build_estimator, model, scen;
                                          p0_scale = p, kwargs...)))
    n_lo, n_hi = f(lo), f(hi)
    isnan(n_lo) && throw(ArgumentError(
        "estimator reports no NEES — it carries no covariance (MHE and FIE " *
        "do not). Consistency calibration needs one."))
    # Monotone DECREASING in p0, as in Q: a larger claimed initial
    # covariance means smaller normalised errors.
    if !(n_hi <= target <= n_lo)
        return ConsistencyResult(n_lo <= target ? lo : hi,
                                  n_lo <= target ? n_lo : n_hi,
                                  (lo, hi), false, evals, scenario_name, nothing)
    end
    a, b = log10(lo), log10(hi)
    p, np = lo, n_lo
    while evals < max_evals
        mid = (a + b) / 2
        p = 10.0^mid
        np = f(p)
        abs(np - target) <= rtol * target && break
        np > target ? (a = mid) : (b = mid)   # too confident -> raise P0
    end
    _, tr = filter_nees(build_estimator, model, scen; p0_scale = p, kwargs...)
    return ConsistencyResult(p, np, (lo, hi), abs(np - target) <= rtol * target,
                              evals, scenario_name, tr)
end

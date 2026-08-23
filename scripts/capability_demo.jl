# scripts/capability_demo.jl — end-to-end demo (report + plots).
using InsulinGlucoseControl
using LinearAlgebra, Random, Printf, Plots
gr()

const OUT = joinpath(@__DIR__, "demo_out")
mkpath(OUT)

const HOV = baked_hovorka((BW = 70.0,))
const NM  = state_names(HOV)
const X0  = [Dict(:Q1=>100.0,:Q2=>100.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                  :s1=>0.0,:s2=>0.0,:I_t=>5.0,:G1=>0.0,:G2=>0.0)[s] for s in NM]

sensor(n = GaussianNoise(0.1)) = SensorModel(HOV, [StateSensorConfig(:G_t, 5.0; noise_model = n)])
actuator(d = IdentityDelivery()) = ActuatorModel(HOV, [ChannelActuatorConfig(:U_i; delivery_fn = d)])
patient() = Patient(:demo, (BW = 70.0,), X0, :synthetic)
# BUG FIXED 2026-08-04. All three meals carried start_time = 60.0, so the
# "24 h, 3 meals" scenario was really ONE 803 mmol bolus at t = 60 followed
# by 23 hours of nothing. MealSignal's 2-arg form is (carb_mass, start_time)
# — the same slot confusion that hit `ohio_meals`. Now breakfast / lunch /
# dinner at 1 h, 7 h and 17 h.
meals()   = DisturbanceProfile([MealSignal(277.0,   60.0),    # breakfast
                                MealSignal(194.0,  420.0),    # lunch
                                MealSignal(332.0, 1020.0)])   # dinner
const TSPAN = (0.0, 1440.0)   # 24 h

ukf(design = HOV, sn = sensor()) =
    (UKFConfig(design, sn, scaled_covariance(design, 0.01), reshape([0.01],1,1)),
     UKFState(copy(X0), scaled_covariance(design, 0.1)))

function run_case(label, ctrl, cstate; design = HOV, sn = sensor(), act = actuator())
    est, est0 = ukf(design, sn)
    return simulate(HOV, ctrl, cstate, sn, act, est, est0, patient(), meals(),
                    TSPAN, 5.0; rng = MersenneTwister(20260803), label = label)
end

section(t) = (println("\n", "="^70); println(t); println("="^70); flush(stdout))

# ── 1. controllers x estimators ──────────────────────────────────────
section("1. CONTROLLER / ESTIMATOR MATRIX  (24 h, 3 meals, Hovorka plant)")
lin3 = build_linearization(HOV;
        points = [OperatingPoint(:low,  [s === :Q1 ?  60.0 : X0[i] for (i,s) in pairs(NM)]),
                  OperatingPoint(:mid,  X0),
                  OperatingPoint(:high, [s === :Q1 ? 300.0 : X0[i] for (i,s) in pairs(NM)])],
        dt = 5.0)
sched_step  = GainSchedule([:Q1], 25.0)
sched_blend = GainSchedule([:Q1], 25.0; mode = :linear_blend)

traces = SimulationTrace[]
cases = [
  ("NMPC",          () -> (NMPCController(HOV, 6, 5.0, 6.0), NMPCState(6))),
  ("NMPC/fminbox",  () -> (NMPCController(HOV, 6, 5.0, 6.0; solver = :fminbox), NMPCState(6))),
  ("LinMPC step",   () -> (LinearMPCController(lin3, 6, 5.0, 6.0; schedule = sched_step),
                           LinearMPCState(6))),
  ("LinMPC blend",  () -> (LinearMPCController(lin3, 6, 5.0, 6.0; schedule = sched_blend),
                           LinearMPCState(6))),
  ("APID",          () -> (APIDController(HOV, 0.05, 1e-4, 0.5, 6.0, 5.0), APIDState())),
  ("APID adaptive", () -> (APIDController(HOV, 0.05, 1e-4, 0.5, 6.0, 5.0;
                            adapt_rate = 1e-5,
                            law = MITRuleAdaptation(; kp_bounds = (0.0, 0.5))), APIDState())),
]
@printf("%-15s %7s %7s %8s %8s %9s %9s %8s\n",
        "config", "TIR", "TAR", "mean g", "final g", "IAE", "insulin", "estRMSE")
println("-"^78)
for (lbl, mk) in cases
    c, cs = mk()
    tr = run_case(lbl, c, cs); push!(traces, tr)
    m = metrics_report(tr; target = 6.0); e = estimator_report(tr)
    @printf("%-15s %7.3f %7.3f %8.2f %8.2f %9.3g %9.1f %8.4f\n",
            lbl, m[:TIR], m[:TAR], m[:mean_glucose], m[:final_glucose],
            m[:iae], m[:total_insulin], e[:mean_aggregate_error])
    flush(stdout)
end

# ── 2. estimator comparison, including NEES ──────────────────────────
section("2. ESTIMATORS vs GROUND TRUTH  (NMPC plant-side fixed)")
@printf("%-8s %10s %10s %12s %10s\n", "filter", "meanErr", "convMin", "worstState", "NEESratio")
println("-"^54)
est_traces = SimulationTrace[]
for (lbl, mk) in (("UKF", () -> ukf()),
                  ("EKF", () -> (EKFConfig(HOV, sensor(), scaled_covariance(HOV,0.01),
                                            reshape([0.01],1,1)),
                                 EKFState(copy(X0), scaled_covariance(HOV, 0.1)))),
                  ("KF",  () -> (KalmanConfig(lin3, sensor(), scaled_covariance(HOV,0.01),
                                               reshape([0.01],1,1); schedule = sched_step),
                                 KalmanState(copy(X0), scaled_covariance(HOV, 0.1)))))
    e, e0 = mk()
    tr = simulate(HOV, NMPCController(HOV, 6, 5.0, 6.0), NMPCState(6), sensor(), actuator(),
                  e, e0, patient(), meals(), TSPAN, 5.0;
                  rng = MersenneTwister(20260803), label = "est-$lbl")
    push!(est_traces, tr)
    r = estimator_report(tr)
    @printf("%-8s %10.4f %10s %12s %10s\n", lbl, r[:mean_aggregate_error],
            isfinite(r[:convergence_time]) ? string(round(Int, r[:convergence_time])) : "never",
            string(r[:worst_state]),
            r[:nees_available] ? string(round(r[:nees_ratio], sigdigits=3)) : "n/a")
    flush(stdout)
end

# ── 3. uncertainty axes ──────────────────────────────────────────────
section("3. UNCERTAINTY AXES")
@printf("%-28s %8s %9s %9s\n", "condition", "mean g", "IAE", "estRMSE")
println("-"^58)
unc = [("baseline (white 0.1)",      () -> run_case("base", NMPCController(HOV,6,5.0,6.0), NMPCState(6))),
       ("sensor: white sigma=1.0",   () -> run_case("wn", NMPCController(HOV,6,5.0,6.0), NMPCState(6);
                                                     sn = sensor(GaussianNoise(1.0)))),
       ("sensor: COLORED (0.5,30)",  () -> run_case("cn", NMPCController(HOV,6,5.0,6.0), NMPCState(6);
                                                     sn = sensor(ColoredNoise(0.5, 30.0)))),
       ("infusion: quantized 1.0",   () -> run_case("q1", NMPCController(HOV,6,5.0,6.0), NMPCState(6);
                                                     act = actuator(QuantizedDelivery(1.0)))),
       ("plant: design S_IT x2",     () -> run_case("m2", NMPCController(baked_hovorka((BW=70.0,S_IT=0.0102)),6,5.0,6.0),
                                                     NMPCState(6); design = baked_hovorka((BW=70.0,S_IT=0.0102)))),
       ("plant: design BW 85",       () -> run_case("m3", NMPCController(baked_hovorka((BW=85.0,)),6,5.0,6.0),
                                                     NMPCState(6); design = baked_hovorka((BW=85.0,))))]
for (lbl, mk) in unc
    tr = mk(); m = metrics_report(tr; target = 6.0); e = estimator_report(tr)
    @printf("%-28s %8.2f %9.3g %9.4f\n", lbl, m[:mean_glucose], m[:iae], e[:mean_aggregate_error])
    flush(stdout)
end

# ── 4. dual control: VoI vs FIM ──────────────────────────────────────
section("4. DUAL CONTROL — probe reward comparison")
lib = random_waveform_library(HOV; n_waveforms = 6, len = 4, rng = MersenneTwister(3),
                               scales = (1,2,4), base_amplitude = 2.0, informs_per_waveform = 2)
iv  = InformationValue(HOV, Dict(s => (s in (:Q1,:x1,:I_t) ? 1.0 : 0.1) for s in NM))
@printf("%-22s %8s %9s %9s %10s\n", "reward", "mean g", "insulin", "estRMSE", "excess")
println("-"^62)
for (lbl, rw) in (("none (NMPC only)", nothing),
                  ("VoI (age x value)", iv),
                  ("FIM (D-optimal)",   FisherInformationReward([:S_IT, :ka1])))
    if rw === nothing
        tr = run_case(lbl, NMPCController(HOV,6,5.0,6.0), NMPCState(6)); exc = 0.0
    else
        dc = DualController(NMPCController(HOV,6,5.0,6.0), HOV, lib, rw; lambda = 1.0)
        tr = run_case(lbl, dc, DualControlState(NMPCState(6), length(NM))); exc = NaN
    end
    m = metrics_report(tr; target = 6.0); e = estimator_report(tr)
    @printf("%-22s %8.2f %9.1f %9.4f %10s\n", lbl, m[:mean_glucose], m[:total_insulin],
            e[:mean_aggregate_error], isnan(exc) ? "<= 0 by construction" : "n/a")
    flush(stdout)
end

# ── 5. off-policy evaluation / control counterfactual ────────────────
section("5. OFF-POLICY EVALUATION  (counterfactual against a logged run)")

# The behavior policy: one full NMPC+UKF run, logged WITH its seed. The
# seed is what makes the comparison paired — without it the tier drops to
# :model_transfer and the metric delta mixes the policy change with a
# different draw of sensor noise.
behavior = run_case("NMPC+UKF (behavior)", NMPCController(HOV, 6, 5.0, 6.0), NMPCState(6))
ds = logged_dataset(behavior, patient(), meals(); seed = 20260803)
@printf("  logged %d samples, provenance=%s, units=%s, seed=%s\n",
        length(ds.t), ds.provenance, ds.glucose_units, ds.seed)

@printf("\n%-24s %-15s %9s %9s %9s %9s\n",
        "evaluation policy", "validity", "TIR", "mean g", "insulin", "coverage")
println("-"^80)
ope_results = Pair{String,Any}[]
for (lbl, ctrl, cst) in (
        ("NMPC (same policy)",  NMPCController(HOV, 6, 5.0, 6.0),          NMPCState(6)),
        ("NMPC h=12 (longer)",  NMPCController(HOV, 12, 5.0, 6.0),         NMPCState(12)),
        ("APID",                APIDController(HOV, 0.05, 1e-4, 0.5, 6.0, 5.0), APIDState()))
    sn = sensor(); est, est0 = ukf(HOV, sn)
    r = evaluate_policy(ds, ModelBasedCounterfactual(HOV), ctrl, sn, actuator();
                         controller_state = cst, estimator = est,
                         estimator_state = est0, label = lbl)
    push!(ope_results, lbl => r)
    @printf("%-24s %-15s %9.4f %9.2f %9.1f %8.1f%%\n", lbl, r.validity,
            r.eval_metrics[:TIR], r.eval_metrics[:mean_glucose],
            r.eval_metrics[:total_insulin], r.coverage.overall * 100)
    flush(stdout)
end

# The round-trip property: re-running the BEHAVIOR policy against its own
# log must reproduce it exactly. If this is not ~0 every delta above is
# contaminated by unmeasured noise.
selfdelta = maximum(abs, values(ope_results[1].second.delta))
@printf("\n  round-trip check (same policy vs its own log): max |delta| = %.3e\n", selfdelta)
println("  ", selfdelta < 1e-8 ? "PASS — differences below are attributable to the policy" :
                                  "FAIL — comparison is contaminated")

println("\n  full report for the APID counterfactual:")
ope_report(ope_results[3].second;
           metrics = [:TIR, :out_of_range, :mean_glucose, :iae, :total_insulin, :hbgi])

# ── 6. report + plots ────────────────────────────────────────────────
section("6. REPORT GENERATION AND PLOTS")
rep = joinpath(OUT, "capability_report.md")
write_report(rep, traces; title = "InsulinGlucoseControl — capability demonstration")
println("  wrote ", rep, " (", filesize(rep), " bytes)")

for (nm_, f) in (("glucose_all",     () -> plot_glucose_trace(traces)),
                 ("control_input",   () -> plot_control_input(traces[1])),
                 ("estimate_vs_true",() -> plot_estimate_vs_true(traces[1]; states = [:Q1,:I_t,:x1])),
                 ("comparison",      () -> plot_comparison(traces)),
                 ("cvga",            () -> plot_cvga(traces)),
                 ("ope_counterfactual",
                  () -> plot_glucose_trace([behavior_trace(ds);
                                            [r.second.eval_trace for r in ope_results]])))
    p = joinpath(OUT, nm_ * ".png")
    savefig(f(), p)
    @printf("  %-18s %7d bytes\n", nm_ * ".png", filesize(p))
end
println("\nDone. Artifacts in ", OUT)
flush(stdout)

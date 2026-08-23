# scripts/mvp_example.jl — minimal end-to-end run (Hovorka+UKF+NMPC).
using InsulinGlucoseControl
using Plots
using LinearAlgebra  # for I (UniformScaling) below — not re-exported by InsulinGlucoseControl
using Random         # for MersenneTwister — the run is seeded, see `rng` below

# ── Patient ─────────────────────────────────────────────────────────────
# Only overriding BW; every other Hovorka parameter falls back to
# HOVORKA_PARAM_DEFAULTS (see models/hovorka.jl) via _hovorka_param_map's
# merge logic.
patient_params = (BW = 70.0,)
# THE BAKED PATH IS THE MAIN ROUTE. `HovorkaModel` (live ModelingToolkit) is
# for symbolic work and for regenerating artifacts, not for running
# simulations: its `advance` goes through `remake`/`solve` on a
# RuntimeGeneratedFunction, which Julia cannot free, so a run leaks ~0.0555 MB
# per call and takes 4.2 ms per call. This 48-tick demo made ~44,000 such
# calls, climbing to 3.4 GB RSS. The baked path is 0.0015 ms/call with zero
# growth, and its fixed-step RK4 also gives the MPC a gradient that is not
# dominated by adaptive-solver noise.
model = baked_hovorka(patient_params)

# Initial state built by NAME via state_names(model), not a hardcoded
# positional vector — state_names(model)'s actual order (post
# structural_simplify) isn't something I could confirm without running
# Julia, so looking values up by symbol sidesteps that risk entirely.
# Values are rough physiological ballpark guesses, not fitted to
# anything — Q1/Q2 in mmol, x1-x3 dimensionless/rate insulin-action
# states starting at 0 (no prior insulin action), s1/s2 (subcutaneous
# insulin depots) at 0, I_t a small positive plasma insulin concentration,
# G1/G2 (gut compartments) at 0 (no meal in progress at t=0).
default_state_values = Dict(
    :Q1 => 100.0, :Q2 => 100.0,
    :x1 => 0.0, :x2 => 0.0, :x3 => 0.0,
    :s1 => 0.0, :s2 => 0.0,
    :I_t => 5.0,
    :G1 => 0.0, :G2 => 0.0,
)
initial_state = [default_state_values[s] for s in state_names(model)]
patient = Patient(:demo_patient, patient_params, initial_state, :synthetic)

# ── Sensor: one CGM channel, Gaussian noise, sampled every 5 min ───────
# sample_period matches the outer simulate() tick (dt, below) exactly —
# deliberately, so every tick gets a fresh sample for this first test
# rather than exercising sample-and-hold's staleness path. Try a longer
# sample_period (e.g. 15.0) later to actually exercise that logic.
sensor = SensorModel(model, [
    StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1)),
])

# ── Actuator: one insulin channel, identity delivery + exact reporting ─
actuator = ActuatorModel(model, [
    ChannelActuatorConfig(:U_i),  # :U_i — Hovorka's one control_input_names(model) entry
])

# ── UKF ──────────────────────────────────────────────────────────────
n = length(state_names(model))
# Q AND P0 ARE SCALED PER STATE, NOT ISOTROPIC. These were
# `Matrix(0.01*I, n, n)` and `Matrix(1.0*I, n, n)`, which makes the UKF die
# with PosDefException: the states span five orders of magnitude (Q1 ~ 1e2
# mmol vs x1 ~ 1e-3 min⁻¹), so an isotropic P0 probes x1 at ±3.16 — about
# 3000x physiological and negative, which flips the sign of glucose removal
# in D(Q1) and blows one sigma point up to Q1 ≈ 4e8 in a single tick. See the
# long comment in test/test_smoke.jl testset 8, and HOVORKA_STATE_SCALES.
#
# 10% initial belief uncertainty, 1% process noise. Chosen, not tuned.
Q = scaled_covariance(model, 0.01)
R = reshape([0.01], 1, 1)             # measurement noise on :G_t alone — arbitrary, not tuned
estimator = UKFConfig(model, sensor, Q, R)
# Belief starts at the SAME initial_state (i.e. "the estimator happens to
# start with the right guess") — an optimistic initialization, not a
# realistic one.
estimator_state = UKFState(copy(initial_state), scaled_covariance(model, 0.1))

# ── NMPC ─────────────────────────────────────────────────────────────
# target_glucose = 6.0 mmol/L (~108 mg/dL) is a common closed-loop target
# in the AID literature, not derived from anything patient-specific here.
# horizon=6 steps * dt=5min = 30 min lookahead — short, deliberately, since
# every Optim iteration re-solves `horizon` ODE integrations (see nmpc.jl's
# "VERIFY LOCALLY" note on solve speed) — raise this once a first run
# completes successfully and speed allows.
controller = NMPCController(model, 6, 5.0, 6.0)
controller_state = NMPCState(controller.horizon)

# ── Disturbance: one meal ───────────────────────────────────────────
# carb_mass is in mmol (resolved — see MealSignal's docstring). 277.0 mmol
# ≈ 50 g of carbohydrate (50 g * 1000 / 180.156 g/mol ≈ 277 mmol), i.e. a
# normal-sized meal. The earlier version of this script passed 50.0
# intending grams, which under the mmol convention is ~10x too small.
# Delivered as a rate pulse over the default 15 min duration.
disturbance_profile = DisturbanceProfile([MealSignal(277.0, 60.0)])

# ── Run ──────────────────────────────────────────────────────────────
tspan = (0.0, 240.0)  # 4 hours
dt = 5.0              # minutes — matches sensor sample_period and NMPC's dt

# Seeded so repeat runs are byte-identical: the RNG is threaded through
# every TickContext into all sensor/actuator noise draws. Drop the `rng`
# kwarg to use the global default RNG instead.
rng = MersenneTwister(20260730)

trace = simulate(
    model, controller, controller_state,
    sensor, actuator,
    estimator, estimator_state,
    patient, disturbance_profile,
    tspan, dt;
    rng = rng,
    label = "NMPC+UKF demo",
)

# ── Metrics ──────────────────────────────────────────────────────────
println("Time in range (3.9-10.0 mmol/L): ", time_in_range(trace, 3.9, 10.0))
println("Overshoot above target (6.0):    ", overshoot(trace, 6.0))
println("Time above range (>10.0):        ", time_above_range(trace, 10.0))
println("Time below range (<3.9):         ", time_below_range(trace, 3.9))

# ── Plot ─────────────────────────────────────────────────────────────
p = plot_glucose_trace(trace)
savefig(p, joinpath(@__DIR__, "mvp_example_glucose.png"))
println("Saved plot to scripts/mvp_example_glucose.png")

# ─────────────────────────────────────────────────────────────────────
# CONSOLIDATED "VERIFY LOCALLY" LIST — remaining real risks, after the
# review-pass fixes. Several earlier entries are now resolved and removed
# (state-name extraction, UKF alpha, disturbance lag, RNG seeding,
# measurement ordering, carb units).
#
#   1. models/hovorka.jl: the `G_t ~ Q1/VG` equation was ADDED (not in the
#      original reference file) because the system was underdetermined
#      without it — G_t appears in the D(Q1) conditionals but had no
#      defining equation. Taken from your own inline comment. This is the
#      one physics change in this work; please confirm it.
#   2. models/hovorka.jl: MTK parameter namespacing — `_hovorka_param_map`
#      keys the pmap with the bare `@parameters` bindings, which were not
#      `@unpack`ed from the system the way the state variables were. At
#      top level (no subsystems) these should resolve identically, but
#      it's unverified and is the most likely next failure point.
#   3. RESOLVED. The `sol[end]` ordering assumption is now checked in
#      test/test_smoke.jl and pinned by test/test_ordering.jl against every
#      registered model, rather than assumed -- see hovorka.jl's `advance`.
#   4. RESOLVED. The `(inputs=[U_i, D_g])` call was NOT left as-is; it is
#      now `mtkcompile(Hovorka_et_al; inputs = [U_i, D_g])`, which takes the
#      keyword properly. See hovorka.jl for the note on what it replaced.
#   5. estimation/ukf.jl: 2n+1 = 21 ODE solves per tick for sigma-point
#      propagation — untested for speed.
#   6. control/nmpc.jl: `Fminbox(LBFGS())` call signature recalled from
#      training, not verified against the installed Optim.jl version.
#   7. control/nmpc.jl: finite-difference gradients, not
#      `autodiff=:forward` — deliberately conservative; a speed-up to try
#      once this runs.
#   8. Project.toml: Optim/ForwardDiff/OrdinaryDiffEq/Random UUIDs recalled
#      from training, not registry-verified — if `Pkg.instantiate()` fails,
#      `] add Optim ForwardDiff OrdinaryDiffEq` instead. `[compat]` bounds
#      are loose guesses and should be tightened after a successful resolve.
#
# None of these are "this definitely doesn't work" — they're "this is
# where I'd look first if it doesn't."

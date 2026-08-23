# scripts/diagnose_memory.jl — diagnose OOM vs leak vs peak.
using InsulinGlucoseControl
using LinearAlgebra
using Random
using Printf

const PP = (BW = 70.0,)

live_mb() = (GC.gc(true); Base.gc_live_bytes() / 2^20)

function report(label, i, t0, m0)
    @printf("  %-10s %4d   %7.2f s   %8.1f MB live   (%+.1f MB)\n",
            label, i, time() - t0, live_mb(), live_mb() - m0)
end

# ── phase 1: does `advance` alone leak? ─────────────────────────────
# No optimizer, no estimator — just the model call the MPC makes
# thousands of times. If this grows, nothing above it can be fixed by
# tuning the solver.
function phase1(n = 300)
    println("\n=== PHASE 1: advance() x $n — is the model call itself leaking? ===")
    model = HovorkaModel(PP)
    names = state_names(model)
    x = [s === :Q1 ? 100.0 : s === :I_t ? 5.0 : 0.0 for s in names]

    advance(model, x, 0.02, 0.0, 0.0, 5.0)      # warm up / compile
    base = live_mb()
    @printf("  baseline after warmup: %.1f MB\n", base)

    t0 = time()
    for i in 1:n
        x = advance(model, x, 0.02, 0.0, 5.0 * (i - 1), 5.0)
        if i % 50 == 0
            @printf("  advance    %4d   %7.2f s   %8.1f MB live   (%+.1f MB since warmup)\n",
                    i, time() - t0, live_mb(), live_mb() - base)
        end
    end
    growth = live_mb() - base
    @printf("\n  VERDICT: %+.1f MB over %d calls => %.4f MB/call\n", growth, n, growth / n)
    println(growth > 50 ?
        "  LEAKING. Solver tuning will not save this; see the note above." :
        "  Flat. advance() is fine; the problem is above it.")
    return growth
end

# ── phase 2: does memory grow per SIMULATION TICK? ──────────────────
# Same closed loop as the MVP but instrumented and short. Growth here
# with flat phase 1 points at the optimizer or the trace, not the model.
function phase2(; horizon = 6, ticks = 12, time_limit = 10.0)
    println("\n=== PHASE 2: closed loop, horizon=$horizon, $ticks ticks ===")
    model = HovorkaModel(PP)
    names = state_names(model)
    n = length(names)
    defaults = Dict(:Q1 => 100.0, :Q2 => 100.0, :x1 => 0.0, :x2 => 0.0, :x3 => 0.0,
                    :s1 => 0.0, :s2 => 0.0, :I_t => 5.0, :G1 => 0.0, :G2 => 0.0)
    x0 = [defaults[s] for s in names]

    patient  = Patient(:diag, PP, x0, :synthetic)
    sensor   = SensorModel(model, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    actuator = ActuatorModel(model, [ChannelActuatorConfig(:U_i)])
    est      = UKFConfig(model, sensor, Matrix(0.01 * I, n, n), reshape([0.01], 1, 1))
    profile  = DisturbanceProfile([MealSignal(277.0, 60.0)])

    base = live_mb()
    @printf("  baseline: %.1f MB\n", base)

    # Grow the horizon window one chunk at a time so per-tick cost is visible.
    for k in 1:4
        tf = 5.0 * ticks * k / 4
        t0 = time()
        trace = simulate(model,
                         NMPCController(model, horizon, 5.0, 6.0),
                         NMPCState(horizon),
                         sensor, actuator, est,
                         UKFState(copy(x0), Matrix(1.0 * I, n, n)),
                         patient, profile, (0.0, tf), 5.0;
                         rng = MersenneTwister(1), label = "diag")
        nt = length(trace.t)
        @printf("  %3d ticks   %7.2f s   %8.1f MB live   (%+.1f MB)   %.2f s/tick\n",
                nt, time() - t0, live_mb(), live_mb() - base, (time() - t0) / nt)
    end
    println("\n  Linear MB growth with tick count => leak. Flat => peak-bound.")
end

# ── phase 3: what does one MPC solve actually cost? ─────────────────
# If phase 2 is slow but flat, this says whether the solver is hitting
# time_limit (i.e. returning a NON-CONVERGED iterate every tick, which a
# smoke test cannot detect) or genuinely converging.
function phase3(; horizons = (2, 3, 4, 6))
    println("\n=== PHASE 3: cost of a single MPC solve vs horizon ===")
    model = HovorkaModel(PP)
    names = state_names(model)
    n = length(names)
    x0 = [s === :Q1 ? 100.0 : s === :I_t ? 5.0 : 0.0 for s in names]
    # step_control requires a real AbstractEstimator, so build one even
    # though NMPC does not consult it here.
    sensor = SensorModel(model, [StateSensorConfig(:G_t, 5.0; noise_model = GaussianNoise(0.1))])
    est = UKFConfig(model, sensor, Matrix(0.01 * I, n, n), reshape([0.01], 1, 1))
    reading = SensorReading(Dict(:G_t => 6.0), [:G_t])
    for H in horizons
        c = NMPCController(model, H, 5.0, 6.0)
        st = NMPCState(H)
        ctx = TickContext(0.0, 5.0, t -> [0.0]; rng = MersenneTwister(1))
        step_control(c, st, est, x0, x0, reading, ctx)   # warm up
        t0 = time()
        u, _ = step_control(c, st, est, x0, x0, reading, ctx)
        el = time() - t0
        @printf("  horizon %2d   %7.2f s   u1 = %.5f%s\n", H, el, u,
                el > 9.0 ? "   <-- HIT time_limit, result is NOT converged" : "")
    end
end

phase1()
phase2()
phase3()

println("""

INTERPRETING THIS
  phase 1 grows            -> MTK codegen leak. The baked model (gen/generate.jl)
                              is the fix, not solver tuning.
  phase 1 flat, 2 grows    -> something retained per tick in the loop or trace.
  both flat, 3 hits limit  -> pure throughput. Reduce horizon / time_limit to get
                              a first full run, then bake for real speed.
""")

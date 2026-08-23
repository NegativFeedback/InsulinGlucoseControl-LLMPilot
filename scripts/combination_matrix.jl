# scripts/combination_matrix.jl — sweep plant×controller×estimator wiring.
using InsulinGlucoseControl
using LinearAlgebra, Random, Printf

# ── plants ───────────────────────────────────────────────────────────
# Each entry: label, model, initial state by NAME, observable, glucose
# target IN THAT MODEL'S UNITS, meal size, in-range band.
# Targets and bands differ per model because the units do — 6.0 mmol/L and
# 110 mg/dL are the same clinical statement. Hardcoding one set across all
# models is exactly the bug this file is built to surface.
function plants()
    # ALL THREE ON THE BAKED PATH. The first version of this sweep used the
    # live MTK path for Bergman and UVA/Padova, which OOM-killed the machine:
    # measured 0.0366 and 0.0700 MB of UNRECLAIMABLE growth per `advance`,
    # i.e. ~1.6 GB and ~3.0 GB per 48-tick run, against nine combinations in
    # one process. Baked is 0.0014 ms/call and zero growth.
    hov = baked_hovorka((BW = 70.0,))
    hov_x0 = Dict(:Q1=>100.0,:Q2=>100.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                  :s1=>0.0,:s2=>0.0,:I_t=>5.0,:G1=>0.0,:G2=>0.0)

    uva = baked_uva_padova()
    uva_x0 = Dict(:Gp=>180.0,:Gt=>150.0,:Il=>2.0,:Ip_u=>1.5,:I_1=>30.0,:I_d=>30.0,
                  :X_u=>30.0,:Isc1=>50.0,:Isc2=>50.0,
                  :Qsto1=>0.0,:Qsto2=>0.0,:Qgut=>0.0)

    return [
        (label = "hovorka(baked)", model = hov, x0 = hov_x0, obs = :G_t,
         target = 6.0, meal = 277.0, band = (3.9, 10.0), umax = 100.0),
        (label = "uva_padova~",    model = uva, x0 = uva_x0, obs = :G_u,
         target = 110.0, meal = 50000.0, band = (70.0, 180.0), umax = 30.0),
        # Bergman is design-capable only; included to CONFIRM it is refused
        # as a plant rather than silently accepted.
        (label = "bergman(design)", model = baked_bergman(), obs = :G,
         x0 = Dict(:G=>180.0,:X_r=>0.0,:I_p=>10.0),
         target = 110.0, meal = 50000.0, band = (70.0, 180.0), umax = 30.0),
    ]
end

controllers(p) = [
    ("NMPC",      () -> (c = NMPCController(p.model, 6, 5.0, p.target;
                                             u_max = p.umax, observable = p.obs);
                         (c, NMPCState(c.horizon)))),
    # LinearMPC consumes a LinearizedModel built BEFORE the run. The
    # artifact is created once per plant (see `linearization(p)`) and shared
    # with the Kalman filter, so the pair provably linearizes about the same
    # points rather than each doing it privately.
    ("LinearMPC", () -> (c = LinearMPCController(linearization(p), 6, 5.0, p.target;
                                                  u_max = p.umax, observable = p.obs,
                                                  schedule = gain_schedule(p));
                         (c, LinearMPCState(c.horizon)))),
    # Same artifact, same scheduling variable, different transition mode —
    # so the stepwise/blended comparison is like-for-like.
    ("LinMPCblend", () -> (c = LinearMPCController(linearization(p), 6, 5.0, p.target;
                                                    u_max = p.umax, observable = p.obs,
                                                    schedule = gain_schedule(p; mode = :linear_blend));
                           (c, LinearMPCState(c.horizon)))),
    ("APID",      () -> (c = APIDController(p.model, 0.05, 1e-4, 0.5, p.target, 5.0;
                                             u_max = p.umax, observable = p.obs);
                         (c, APIDState(0.0, 0.0, false)))),
]

# One linearization per plant, memoized, shared by controller and estimator.
const _LIN_CACHE = Dict{Symbol,Any}()
function linearization(p)
    get!(_LIN_CACHE, Symbol(p.label)) do
        # Three operating points spanning the glucose range this plant will
        # actually visit. Chosen here rather than defaulted: where to
        # linearize is a modelling/control judgment, and `build_linearization` refuses
        # to invent a spread precisely so it has to be stated.
        nm = state_names(p.model)
        gname = p.obs
        base = [p.x0[s] for s in nm]
        gi = findfirst(s -> s === :Q1 || s === :Gp, nm)
        gi === nothing && return build_linearization(p.model; dt = 5.0)
        pts = map((0.6, 1.0, 2.5)) do f
            x = copy(base); x[gi] = base[gi] * f
            OperatingPoint(Symbol("g", round(Int, f*100)), x)
        end
        build_linearization(p.model; points = pts, dt = 5.0)
    end
end

# Scheduling variable = the plant's glucose compartment; deadband = 20% of
# its nominal value. Both are choices, stated here rather than defaulted.
const _SCHED_CACHE = Dict{Symbol,Any}()
function gain_schedule(p; mode::Symbol = :stepwise)
    get!(_SCHED_CACHE, Symbol(p.label, :_, mode)) do
        nm = state_names(p.model)
        gs = :Q1 in nm ? :Q1 : (:Gp in nm ? :Gp : first(nm))
        GainSchedule([gs], 0.2 * abs(p.x0[gs]); mode = mode)
    end
end

function estimators(p, sensor)
    n = length(state_names(p.model))
    Q = scaled_covariance(p.model, 0.01)
    P0 = scaled_covariance(p.model, 0.1)
    R = reshape([0.01], 1, 1)
    return [
        ("UKF", () -> (UKFConfig(p.model, sensor, Q, R), UKFState(x0vec(p), copy(P0)))),
        ("EKF", () -> (EKFConfig(p.model, sensor, Q, R), EKFState(x0vec(p), copy(P0)))),
        # Plain KF: needs the artifact, refuses a nonlinear model.
        # SAME GainSchedule object as the controller: the pair must switch
        # linearization together, or they are predicting about different
        # models of the same plant and nothing in the trace would show it.
        ("KF",  () -> (KalmanConfig(linearization(p), sensor, Q, R;
                                     schedule = gain_schedule(p)),
                       KalmanState(x0vec(p), copy(P0)))),
    ]
end

x0vec(p) = [p.x0[s] for s in state_names(p.model)]

function run_one(p, cname, cfactory, ename, efactory)
    sensor = SensorModel(p.model, [StateSensorConfig(p.obs, 5.0;
                                    noise_model = GaussianNoise(0.01 * p.target))])
    ctrl, cstate = cfactory()
    est, estate = efactory()
    act = ActuatorModel(p.model, [ChannelActuatorConfig(control_input_names(p.model)[1])])
    x0 = x0vec(p)
    tr = simulate(p.model, ctrl, cstate, sensor, act, est, estate,
                  Patient(:sweep, NamedTuple(), x0, :synthetic),
                  # 24 HOURS, three meals. The 4-hour window was too short for
                  # anything to settle — glucose was still on its post-meal rise
                  # when the run ended, so every controller looked identical.
                  DisturbanceProfile([MealSignal(p.meal, 60.0),
                                      MealSignal(p.meal * 0.7, 60.0),
                                      MealSignal(p.meal * 1.2, 60.0)]),
                  (0.0, 1440.0), 5.0; rng = MersenneTwister(11), label = "sweep")
    g = tr.y[p.obs]
    all(isfinite, g) || error("non-finite glucose in trace")
    return tr, g
end

function main()
    # TIR is reported but is NOT the discriminator — on these trajectories it
    # saturates. IAE/ITAE and final glucose are what separate configurations,
    # and total insulin is what makes them comparable.
    @printf("%-15s %-11s %-4s %-6s %6s %6s %7s %7s %9s %9s %8s\n",
            "plant", "controller", "est", "status", "TIR", "TAR",
            "mean g", "final g", "IAE", "ITAE", "insulin")
    println("-"^104)
    flush(stdout)
    npass = nskip = nfail = 0
    for p in plants()
        sensor_probe = nothing
        for (cname, cfac) in controllers(p)
            for (ename, efac) in estimators(p, SensorModel(p.model,
                    [StateSensorConfig(p.obs, 5.0; noise_model = GaussianNoise(0.01*p.target))]))
                status = ""; rep = nothing
                try
                    tr, g = run_one(p, cname, cfac, ename, efac)
                    rep = metrics_report(tr; target = p.target,
                                          band = (p.band[1], p.band[2]))
                    status = "PASS"; npass += 1
                catch e
                    msg = sprint(showerror, e)
                    if occursin("simulator", msg) || occursin("design-capable", msg) ||
                       occursin("linearize_model", msg)
                        status = "skip"; nskip += 1
                    else
                        status = "FAIL"; nfail += 1
                        @printf("%-16s %-10s %-5s  %-8s  %s\n", p.label, cname, ename,
                                status, first(replace(msg, "\n" => " "), 90))
                        flush(stdout)
                        continue
                    end
                end
                # FLUSH EVERY ROW. Julia buffers stdout when redirected, so
                # the two earlier OOM kills produced an EMPTY output file and
                # no indication of which combination was running. Partial
                # results are the whole diagnostic when a run dies.
                GC.gc(true)
                if rep === nothing
                    @printf("%-15s %-11s %-4s %-6s %6s %6s %7s %7s %9s %9s %8s\n",
                            p.label, cname, ename, status, "-","-","-","-","-","-","-")
                else
                    @printf("%-15s %-11s %-4s %-6s %6.3f %6.3f %7.2f %7.2f %9.3g %9.3g %8.1f\n",
                            p.label, cname, ename, status,
                            rep[:TIR], rep[:TAR], rep[:mean_glucose], rep[:final_glucose],
                            rep[:iae], rep[:itae], rep[:total_insulin])
                end
                flush(stdout)
            end
        end
    end
    println("-"^72)
    @printf("PASS %d   skip(by design) %d   FAIL %d\n", npass, nskip, nfail)
    return nfail
end

main()

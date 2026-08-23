# scripts/plumbing_tune.jl — plumbing harness (3 passes × all optimizers).
using InsulinGlucoseControl
using Random, Printf, Dates, Statistics

const DATE = string(Dates.today())
const PLUMB_TSPAN = (0.0, 360.0)  # 6h — cheap but meal hits at t=60
const PLUMB_DT = 5.0
const PLUMB_ITER = 6
const PLUMB_N_RUNS = 2

# ── plumbing helpers (mirror tune_matrix) ────────────────────────────────
function x0_for(m)
    nm = state_names(m)
    f = InsulinGlucoseControl.FASTING_STATE_MMOL
    missing = [s for s in nm if !haskey(f,s)]
    isempty(missing) || error("FASTING missing $missing on $(nameof(typeof(m)))")
    return [Float64(f[s]) for s in nm]
end
const REFERENCE_PLANT = baked_hovorka((BW=70.0,))
const DESIGNS = [(:hovorka, baked_hovorka((BW=70.0,))),
                 (:bergman, baked_bergman()),
                 (:uva_padova, baked_uva_padova())]
plant_for(d) = is_simulator_capable(d) ? (d, nothing) : (REFERENCE_PLANT, DesignPlantBridge(d, REFERENCE_PLANT))
bridged(c::AbstractController, b) = b === nothing ? c : BridgedController(b,c)
bridged(e::AbstractEstimator, b) = b === nothing ? e : BridgedEstimator(b,e)

target_for(m) = glucose_units(m) === :mmoll ? 6.0 : 110.0
sensor_for(m) = SensorModel(m, [StateSensorConfig(glucose_observable(m), 5.0; noise_model=GaussianNoise(glucose_units(m)===:mmoll ? 0.1 : 2.0))])
actuator_for(m) = ActuatorModel(m, [ChannelActuatorConfig(first(control_input_names(m)))])
profile_for(m) = DisturbanceProfile([MealSignal(glucose_units(m)===:mmoll ? 277.0 : 50.0, 60.0)])

# 3-point linear artifact cache
const _LIN_CACHE = Dict{Symbol,Any}()
op_levels(m) = glucose_units(m)===:mmoll ? [4.0,7.0,14.0] : [72.0,126.0,252.0]
function lin_for(design)
    k = model_key(design)
    get!(_LIN_CACHE, k) do
        pts = glucose_operating_points(design, op_levels(design))
        lin = build_linearization(design; points=pts, dt=PLUMB_DT)
        gs = glucose_state(design)
        gi = findfirst(==(gs), state_names(design))
        spacing = minimum(abs.(diff([p.x[gi] for p in pts])))
        (lin, GainSchedule([gs], 0.05*spacing))
    end
end
function warm_start(comp::Symbol, plant, pnames, literal::Vector{Float64})
    e = tuned_defaults(comp, plant)
    e === nothing && return copy(literal)
    return [haskey(e.params,k) ? Float64(getproperty(e.params,k)) : literal[i] for (i,k) in pairs(pnames)]
end

# ── objectives per pass ─────────────────────────────────────────────────
# controller objectives (glucose-centric)
function obj_controller(m, pass::Int)
    s = glucose_units(m)===:mmoll ? 1.0 : 1/18.0156
    if pass==1
        return LinearWeightedObjective(Dict(:out_of_range=>10.0, :time_below=>50.0, :iae=>1e-4*s, :total_insulin=>1e-5))
    elseif pass==2
        # Asymmetric: penalize time_below and out_of_range about target 0, heavier above/below asymmetry
        return AsymmetricPenaltyObjective(Dict(:out_of_range=>(0.0,10.0,30.0), :time_below=>(0.0,50.0,200.0), :iae=>(0.0, 1e-4*s, 5e-4*s)))
    else
        # Chebyshev max deviation from 0
        return ChebyshevObjective(Dict(:out_of_range=>10.0, :time_below=>50.0, :iae=>1e-4*s), Dict(:out_of_range=>0.0,:time_below=>0.0,:iae=>0.0))
    end
end
function obj_estimator(m, pass::Int)
    if pass==1
        return LinearWeightedObjective(Dict(:est_mean_aggregate_error=>1.0, :est_convergence_time=>1e-3, :out_of_range=>1.0))
    elseif pass==2
        return AsymmetricPenaltyObjective(Dict(:est_mean_aggregate_error=>(0.0,1.0,3.0), :out_of_range=>(0.0,1.0,5.0)))
    else
        return ChebyshevObjective(Dict(:est_mean_aggregate_error=>1.0, :out_of_range=>1.0), Dict(:est_mean_aggregate_error=>0.0, :out_of_range=>0.0))
    end
end

# ── controller factories ───────────────────────────────────────────────
function controller_entries(design, bridge, tgt_d, tgt, lin, sched, ukf_pair)
    # each entry: (name, literal_start, lower, upper, build::Vector->(controller,estimator), pnames)
    ukf_ctrl, ukf_state = ukf_pair
    entries = []
    # Use NMPC-style horizon=6, dt 5 for MPCs
    push!(entries, (:nmpc, [1.9,0.0024], [0.05,1e-5], [50.0,1.0],
        p->(bridged(NMPCController(design,6,PLUMB_DT,tgt_d; Q_cost=p[1],R_cost=p[2]), bridge), ukf_ctrl), (:Q_cost,:R_cost)))
    push!(entries, (:tube_mpc, [0.599,0.0968], [0.05,1e-5], [50.0,1.0],
        p->(bridged(TubeMPCController(design,6,PLUMB_DT,tgt_d; Q_cost=p[1],R_cost=p[2]), bridge), ukf_ctrl), (:Q_cost,:R_cost)))
    push!(entries, (:smpc, [1.9,0.0024], [0.05,1e-5], [50.0,1.0],
        p->(bridged(SMPCController(design,6,PLUMB_DT,tgt_d; Q_cost=p[1],R_cost=p[2]), bridge), ukf_ctrl), (:Q_cost,:R_cost)))
    push!(entries, (:apid, [0.05,1e-4,0.5], [1e-4,1e-7,1e-3], [5.0,1e-2,20.0],
        p->(bridged(APIDController(design,p[1],p[2],p[3],tgt_d,PLUMB_DT), bridge), ukf_ctrl), (:Kp,:Ki,:Kd)))
    push!(entries, (:linear_mpc, [1.79,0.00246], [0.05,1e-5], [50.0,1.0],
        p->(bridged(LinearMPCController(lin,6,PLUMB_DT,tgt_d; Q_cost=p[1],R_cost=p[2], schedule=sched), bridge), ukf_ctrl), (:Q_cost,:R_cost)))
    push!(entries, (:lqr, [1.0,0.01], [0.01,1e-5], [50.0,1.0],
        p->(bridged(LQRController(lin,PLUMB_DT,tgt_d; Q_cost=p[1],R_cost=p[2], schedule=sched), bridge), ukf_ctrl), (:Q_cost,:R_cost)))
    g_min,g_max = glucose_units(design)===:mmoll ? (3.9,10.0) : (70.0,180.0)
    push!(entries, (:zone_mpc, [1.79,0.00246], [0.05,1e-5], [50.0,1.0],
        p->(bridged(ZoneMPCController(lin,6,PLUMB_DT,g_min,g_max; Q_zone=p[1],R=p[2], schedule=sched), bridge), ukf_ctrl), (:Q_zone,:R)))
    # basal_bolus multipliers
    push!(entries, (:basal_bolus, [1.0,1.0,1.0], [0.3,0.3,0.3], [3.0,3.0,3.0],
        p->(bridged(BasalBolusController(design; basal_rate=default_therapy(design; apply_tuned=false).basal_rate*p[1], carb_ratio=default_therapy(design; apply_tuned=false).carb_ratio*p[2], correction_factor=default_therapy(design; apply_tuned=false).correction_factor*p[3], target_glucose=tgt_d), bridge), ukf_ctrl), (:basal_scale,:carb_scale,:correction_scale)))
    push!(entries, (:composable_mpc, [1.9,0.0024], [0.05,1e-5], [50.0,1.0],
        p->(bridged(MPCController(design,6,PLUMB_DT,tgt_d; stage_cost=QuadraticTracking(tgt_d,p[1],p[2])), bridge), ukf_ctrl), (:Q_cost,:R_cost)))
    return entries
end

function estimator_entries(design, bridge, lin, sched, ctrl)
    entries = []
    # sd estimator sensor in design space
    sd = sensor_for(design)
    push!(entries, (:ukf, [0.01,0.01], [1e-5,1e-5], [1.0,1.0],
        p->(ctrl, bridged(UKFConfig(design,sd, scaled_covariance(design,p[1]), reshape([p[2]],1,1)), bridge)), (:Q_scale,:R_scale)))
    push!(entries, (:ekf, [0.01,0.01], [1e-5,1e-5], [1.0,1.0],
        p->(ctrl, bridged(EKFConfig(design,sd, scaled_covariance(design,p[1]), reshape([p[2]],1,1)), bridge)), (:Q_scale,:R_scale)))
    push!(entries, (:mhe, [0.01,0.01], [1e-5,1e-5], [1.0,1.0],
        p->(ctrl, bridged(MHEConfig(design,sd, scaled_covariance(design,p[1]), reshape([p[2]],1,1), 6), bridge)), (:Q_scale,:R_scale)))
    push!(entries, (:particle_filter, [0.01,0.01], [1e-5,1e-5], [1.0,1.0],
        p->(ctrl, bridged(ParticleFilterConfig(design,sd, scaled_covariance(design,p[1]), reshape([p[2]],1,1), 50), bridge)), (:Q_scale,:R_scale)))
    push!(entries, (:fie, [0.01,0.01], [1e-5,1e-5], [1.0,1.0],
        p->(ctrl, bridged(FIEConfig(design,sd, scaled_covariance(design,p[1]), reshape([p[2]],1,1), 12), bridge)), (:Q_scale,:R_scale)))
    # kalman paired with linear_mpc
    tgt_d_lin = target_for(design)
    lin_ctrl = bridged(LinearMPCController(lin,6,PLUMB_DT,tgt_d_lin; schedule=sched), bridge)
    push!(entries, (:kalman, [0.01,0.01], [1e-5,1e-5], [1.0,1.0],
        p->(lin_ctrl, bridged(KalmanConfig(lin,sd, scaled_covariance(design,p[1]), reshape([p[2]],1,1); schedule=sched), bridge)), (:Q_scale,:R_scale)))
    return entries
end

# ── runner ─────────────────────────────────────────────────────────────
function run_pass(pass::Int)
    obj_name = pass==1 ? "LinearWeighted" : pass==2 ? "AsymmetricPenalty" : "Chebyshev"
    println("\n"*"="^80)
    println("PASS $pass — $obj_name  (PLUMB iter=$PLUMB_ITER n_runs=$PLUMB_N_RUNS tspan=$PLUMB_TSPAN)")
    println("="^80); flush(stdout)
    total=0; ok=0; failed=0
    promotions = []

    for method in TUNING_METHODS
        println("\n-- optimizer: $method --")
        for (mk, design) in DESIGNS
            plant, bridge = plant_for(design)
            x0 = x0_for(plant)
            lin, sched = lin_for(design)
            sn, ac = sensor_for(plant), actuator_for(plant)
            pat = Patient(:plumb, (BW=70.0,), x0, :synthetic)
            prof = profile_for(plant)
            tgt = target_for(plant)
            tgt_d = bridge===nothing ? tgt : to_design(bridge, tgt)
            # controller's paired estimator
            sd = sensor_for(design)
            xd = x0_for(design)
            # warm UKF for controllers
            ukf_c = bridged(UKFConfig(design, sd, scaled_covariance(design,0.01), reshape([0.01],1,1)), bridge)

            c_entries = controller_entries(design, bridge, tgt_d, tgt, lin, sched, (ukf_c, nothing))
            for (name, lit, lo, hi, build, pnames) in c_entries
                total+=1
                obj = obj_controller(plant, pass)
                # for pass1 we also want linear weights for promotion check; but plumbing uses pass-specific obj
                start = warm_start(name, design, pnames, lit)
                # Build cost via tuning_objective (which wraps simulate)
                cost = tuning_objective(p->build(p), plant, sn, ac,
                    tuning_scenarios(pat, PLUMB_N_RUNS; profile=prof, rng=MersenneTwister(1000+pass*100+hash(name)%100)),
                    PLUMB_TSPAN, PLUMB_DT, obj; failure_penalty=1e6, target=tgt)
                try
                    res = tune(cost, copy(start); method=method, lower=lo, upper=hi, iterations=PLUMB_ITER)
                    ok+=1
                    status = isfinite(res.score) ? @sprintf("%.4g",res.score) : "non-finite"
                    if pass==1 && res.score < res.baseline_score - 1e-9
                        push!(promotions, (mk,name,method,res.score,res.baseline_score,res.params))
                    end
                    println(@sprintf("  %-14s %-12s %-18s score=%s baseline=%.4g %s", name, mk, method, status, res.baseline_score, "OK"))
                catch err
                    failed+=1
                    msg = sprint(showerror, err)[1:min(end,120)]
                    println(@sprintf("  %-14s %-12s %-18s FAILED: %s", name, mk, method, msg))
                end
                flush(stdout)
            end

            # estimators
            # Need ctrl for estimator entries (NMPC bridged)
            ctrl = bridged(NMPCController(design,6,PLUMB_DT,tgt_d), bridge)
            # kalman entry already has its own ctrl; others use this one
            sd = sensor_for(design)
            e_entries = estimator_entries(design, bridge, lin, sched, ctrl)
            for (name, lit, lo, hi, build, pnames) in e_entries
                total+=1
                obj = obj_estimator(plant, pass)
                start = warm_start(name, design, pnames, lit)
                cost = tuning_objective(p->build(p), plant, sn, ac,
                    tuning_scenarios(pat, PLUMB_N_RUNS; profile=prof, rng=MersenneTwister(2000+pass*100+hash(name)%100)),
                    PLUMB_TSPAN, PLUMB_DT, obj; failure_penalty=1e6, target=tgt, include_estimator=true)
                try
                    res = tune(cost, copy(start); method=method, lower=lo, upper=hi, iterations=PLUMB_ITER)
                    ok+=1
                    status = isfinite(res.score) ? @sprintf("%.4g",res.score) : "non-finite"
                    println(@sprintf("  %-14s %-12s %-18s score=%s baseline=%.4g %s", name, mk, method, status, res.baseline_score, "OK"))
                catch err
                    failed+=1
                    msg = sprint(showerror, err)[1:min(end,120)]
                    println(@sprintf("  %-14s %-12s %-18s FAILED: %s", name, mk, method, msg))
                end
                flush(stdout)
            end
        end
    end
    println("\nPASS $pass summary: $ok/$total ok, $failed failed")
    if !isempty(promotions)
        println("  candidates beating plumbing baseline (not yet promoted): $(length(promotions))")
        for (mk, name, meth, sc, base, params) in promotions
            println(@sprintf("    %s/%s via %s: %.4g < %.4g params=%s", mk, name, meth, sc, base, params))
        end
    end
    return (ok, failed, total)
end

# Run 3 passes sequentially
results = []
for p in 1:3
    push!(results, run_pass(p))
end
println("\n"*"="^80)
println("ALL PASSES DONE")
for (i,(ok,failed,total)) in enumerate(results)
    println(" pass $i: $ok/$total ok, $failed failed")
end

# scripts/bayesian_estimator_full.jl — Bayesian estimator tuning (AsymmetricPenalty).
using InsulinGlucoseControl, Random, Printf, Dates, LinearAlgebra

const DATE = string(Dates.today())
const TSPAN = (0.0, 720.0)
const DT = 5.0
const N_RUNS = 4
const ITER = 20  # Bayesian sample-efficient; tune_matrix uses 10 for Nelder-Mead

# Objective choice: AsymmetricPenalty (hypo heavier) for estimators
# Need to pick metrics: for non-bridged, use estimator metrics; for bridged, fallback to closed-loop
function x0_for(m)
    nm=state_names(m); f=InsulinGlucoseControl.FASTING_STATE_MMOL
    return [Float64(f[s]) for s in nm]
end
const REFERENCE_PLANT=baked_hovorka((BW=70.0,))
const DESIGNS=[(:hovorka,baked_hovorka((BW=70.0,))),(:bergman,baked_bergman()),(:uva_padova,baked_uva_padova())]
plant_for(d)= is_simulator_capable(d) ? (d,nothing) : (REFERENCE_PLANT, DesignPlantBridge(d,REFERENCE_PLANT))
bridged(c::AbstractController,b)= b===nothing ? c : BridgedController(b,c)
bridged(e::AbstractEstimator,b)= b===nothing ? e : BridgedEstimator(b,e)
target_for(m)= glucose_units(m)===:mmoll ? 6.0 : 110.0
sensor_for(m)= SensorModel(m,[StateSensorConfig(glucose_observable(m),5.0; noise_model=GaussianNoise(glucose_units(m)===:mmoll ? 0.1 : 2.0))])
actuator_for(m)= ActuatorModel(m,[ChannelActuatorConfig(first(control_input_names(m)))])
profile_for(m)= DisturbanceProfile([MealSignal(glucose_units(m)===:mmoll ? 277.0 : 50.0,60.0), MealSignal(glucose_units(m)===:mmoll ? 194.0 : 35.0,420.0)])
const _LIN_CACHE=Dict{Symbol,Any}()
op_levels(m)= glucose_units(m)===:mmoll ? [4.0,7.0,14.0] : [72.0,126.0,252.0]
function lin_for(design)
    k=model_key(design); get!(_LIN_CACHE,k) do
        pts=glucose_operating_points(design,op_levels(design)); lin=build_linearization(design; points=pts, dt=DT)
        gs=glucose_state(design); gi=findfirst(==(gs),state_names(design)); spacing=minimum(abs.(diff([p.x[gi] for p in pts])))
        (lin,GainSchedule([gs],0.05*spacing))
    end
end
function warm_start(comp::Symbol,plant,pnames,literal::Vector{Float64})
    e=tuned_defaults(comp,plant); e===nothing && return copy(literal)
    return [haskey(e.params,k) ? Float64(getproperty(e.params,k)) : literal[i] for (i,k) in pairs(pnames)]
end

# AsymmetricPenalty chosen: hypo (negative) heavier than hyper
# For estimators, need est_mean_aggregate_error heavy on high error, and time_below/out_of_range similar
function obj_for(m, bridged::Bool)
    if bridged
        # closed-loop fallback when est metrics undefined
        return AsymmetricPenaltyObjective(Dict(:out_of_range=>(0.0,10.0,30.0), :time_below=>(0.0,50.0,200.0)))
    else
        return AsymmetricPenaltyObjective(Dict(:est_mean_aggregate_error=>(0.0, 1.0, 3.0), :out_of_range=>(0.0,1.0,5.0), :est_convergence_time=>(0.0, 0.001, 0.005)))
    end
end

# Also demonstrate ProductObjective alternative for comparison (not used for tuning, just scored)
function alt_obj_for(m, bridged::Bool)
    bridged && return ProductObjective(Dict(:out_of_range=>1.0, :time_below=>2.0))
    return ProductObjective(Dict(:est_mean_aggregate_error=>1.0, :out_of_range=>1.0))
end

section(t)= (println("\n","="^80); println(t); println("="^80); flush(stdout))
entries = TunedEntry[]
failures=String[]

section("BAYESIAN ESTIMATOR FULL PASS — AsymmetricPenalty (iter=$ITER, n_runs=$N_RUNS, tspan=$TSPAN)")

for (mk,design) in DESIGNS
    plant,bridge=plant_for(design)
    x0=x0_for(plant); xd=x0_for(design)
    lin,sched=lin_for(design)
    sn,ac=sensor_for(plant),actuator_for(plant)
    sd=sensor_for(design)
    tgt=target_for(plant); tgt_d= bridge===nothing ? tgt : to_design(bridge,tgt)
    pat=Patient(:bayes_est,(BW=70.0,),x0,:synthetic)
    prof=profile_for(plant)
    is_bridged = bridge !== nothing
    obj=obj_for(plant, is_bridged)
    # Controller for estimator evaluation: NMPC bridged
    ctrl=bridged(NMPCController(design,6,DT,tgt_d),bridge)
    lin_ctrl=bridged(LinearMPCController(lin,6,DT,tgt_d; schedule=sched),bridge)

    estimators = [
        (:ukf, [0.01,0.01], p->(ctrl, bridged(UKFConfig(design,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1)),bridge))),
        (:ekf, [0.01,0.01], p->(ctrl, bridged(EKFConfig(design,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1)),bridge))),
        (:mhe, [0.01,0.01], p->(ctrl, bridged(MHEConfig(design,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1),6),bridge))),
        (:particle_filter, [0.01,0.01], p->(ctrl, bridged(ParticleFilterConfig(design,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1),200),bridge))),
        (:fie, [0.01,0.01], p->(ctrl, bridged(FIEConfig(design,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1),12),bridge))),
        (:kalman, [0.01,0.01], p->(lin_ctrl, bridged(KalmanConfig(lin,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1); schedule=sched),bridge))),
    ]

    for (name, literal, build) in estimators
        try
            start=warm_start(name, design, (:Q_scale,:R_scale), literal)
            lo=[1e-5,1e-5]; hi=[1.0,1.0]
            # Use autotune path with bayesian, but bypass autotune's LinearWeighted wrapper
            # Build cost directly via tuning_objective + tune
            scens = tuning_scenarios(pat,N_RUNS; profile=prof, rng=MersenneTwister(20260804))
            cost = tuning_objective(p->build(p), plant,sn,ac,scens,TSPAN,DT,obj; target=tgt, include_estimator=!is_bridged, failure_penalty=1e6)
            res = tune(cost, copy(start); method=:bayesian, lower=lo, upper=hi, iterations=ITER)
            base=res.baseline_score
            # Re-score under same obj for reporting
            alt=alt_obj_for(plant,is_bridged)
            # Also compute alt score for curiosity (not used for selection)
            println(@sprintf("%-14s %-12s bayesian  score=%.4g baseline=%.4g improve=%6.1f%%  Q=%.4g R=%.4g",
                name, mk, res.score, base, 100*(1-res.score/base), res.params[1], res.params[2]))
            # Prepare TunedEntry but DO NOT auto-promote without full validation
            # Instead, record and promote only if beats stored tuned_defaults under same full conditions
            # For handoff, we will write to a separate file for review
            w_dict = is_bridged ? Dict(:out_of_range=>10.0) : Dict(:est_mean_aggregate_error=>1.0, :out_of_range=>1.0)
            e = TunedEntry((; Q_scale=res.params[1], R_scale=res.params[2]), mk, name, w_dict, res.score, base, :bayesian, N_RUNS, ITER, TSPAN, DATE, :bayesian_full)
            push!(entries, e)
            # Check vs existing tuned_defaults
            prev=tuned_defaults(name, design)
            if prev !== nothing
                # Re-evaluate prev under same bayesian objective for fair compare
                prev_params=[Float64(getproperty(prev.params,:Q_scale)), Float64(getproperty(prev.params,:R_scale))]
                cost_prev = tuning_objective(p->build(p), plant,sn,ac,scens,TSPAN,DT,obj; target=tgt, include_estimator=!is_bridged)
                score_prev = cost_prev(prev_params)
                if res.score < score_prev
                    println(@sprintf("  -> BEATS stored %s/%s (%.4g < %.4g) — candidate for promotion", mk, name, res.score, score_prev))
                else
                    println(@sprintf("  -> stored %s/%s still better (%.4g <= %.4g)", mk, name, score_prev, res.score))
                end
            end
            flush(stdout)
        catch err
            msg=sprint(showerror,err)[1:min(end,120)]
            push!(failures, "$name/$mk bayesian: $msg")
            println(@sprintf("%-14s %-12s bayesian  FAILED: %s", name, mk, msg))
            flush(stdout)
        end
    end
end

println("\n"*"="^80)
println("BAYESIAN ESTIMATOR FULL PASS DONE: $(length(entries)) entries, $(length(failures)) failures")
for f in failures; println("  FAIL: $f"); end
# Write entries to a review file (not yet to tuned_values.jl)
open(joinpath(@__DIR__,"..","src","simulation","bayesian_estimator_review.jl"),"w") do io
    println(io,"# Bayesian estimator full pass review — $DATE — AsymmetricPenalty, $ITER iter, $N_RUNS runs")
    println(io,"# $(length(entries)) entries, compare to tuned_values.jl before promoting")
    for e in entries
        println(io, "# $(e.component)/$(e.model_key): $(e.params) score=$(e.score) baseline=$(e.baseline) ")
    end
end
println("Review written to src/simulation/bayesian_estimator_review.jl")

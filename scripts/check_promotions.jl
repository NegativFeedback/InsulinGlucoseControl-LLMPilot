# scripts/check_promotions.jl — re-evaluate candidate promotions under full conditions.
using InsulinGlucoseControl, Random, Printf, Dates
# Re-evaluate pass1 promotions under full conditions (0,720) 4 runs vs stored tuned_defaults
# Only LinearWeighted is comparable to tuned_values.jl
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
profile_for(m,tspan)=(0.0,720.0)==tspan ? DisturbanceProfile([MealSignal(glucose_units(m)===:mmoll ? 277.0 : 50.0,60.0), MealSignal(glucose_units(m)===:mmoll ? 194.0 : 35.0,420.0)]) : DisturbanceProfile([MealSignal(glucose_units(m)===:mmoll ? 277.0 : 50.0,60.0)])
const _LIN_CACHE=Dict{Symbol,Any}()
op_levels(m)= glucose_units(m)===:mmoll ? [4.0,7.0,14.0] : [72.0,126.0,252.0]
function lin_for(design)
    k=model_key(design); get!(_LIN_CACHE,k) do
        pts=glucose_operating_points(design,op_levels(design)); lin=build_linearization(design; points=pts, dt=5.0)
        gs=glucose_state(design); gi=findfirst(==(gs),state_names(design)); spacing=minimum(abs.(diff([p.x[gi] for p in pts])))
        (lin,GainSchedule([gs],0.05*spacing))
    end
end

# Promotions from PASS1 log (36) — extract those with >1% improvement or large absolute
promotions = [
    (:hovorka,:apid, [1.2190282700743598, 0.0020791107197577676, 0.21362724859527793], (:Kp,:Ki,:Kd)),
    (:hovorka,:zone_mpc, [2.2643750000000002, 0.0016403125000000003], (:Q_zone,:R)),
    (:hovorka,:basal_bolus, [1.4164308120791365, 1.1058775715368538, 0.8901415127525181], (:basal_scale,:carb_scale,:correction_scale)),
    (:bergman,:zone_mpc, [2.25, 0.094265], (:Q_zone,:R)),
    (:bergman,:nmpc, [0.16837740307858362, 0.2126514940092236], (:Q_cost,:R_cost)),
    (:uva_padova,:basal_bolus, [0.34847608024691346, 1.460410236625514, 1.0434349279835384], (:basal_scale,:carb_scale,:correction_scale)),
    (:bergman,:lqr, [1.7753452492403206, 0.4967621364262891], (:Q_cost,:R_cost)),
    (:bergman,:zone_mpc, [3.992394449474526, 0.16984547516839868], (:Q_zone,:R)),
]

println("Re-evaluating $(length(promotions)) candidates under FULL conditions (0,720) 4 runs LinearWeighted")
for (mk, comp, params, pnames) in promotions
    design = Dict(DESIGNS)[mk]
    plant,bridge=plant_for(design); x0=x0_for(plant); lin,sched=lin_for(design)
    sn,ac=sensor_for(plant),actuator_for(plant); tgt=target_for(plant); tgt_d= bridge===nothing ? tgt : to_design(bridge,tgt)
    sd=sensor_for(design); ukf_c=bridged(UKFConfig(design,sd,scaled_covariance(design,0.01),reshape([0.01],1,1)),bridge)
    s= glucose_units(plant)===:mmoll ? 1.0 : 1/18.0156
    w= Dict(:out_of_range=>10.0,:time_below=>50.0,:iae=>1e-4*s,:total_insulin=>1e-5)
    obj=LinearWeightedObjective(w)
    # Build functions
    function build_cand(p)
        if comp==:apid
            return (bridged(APIDController(design,p[1],p[2],p[3],tgt_d,5.0),bridge), ukf_c)
        elseif comp==:zone_mpc
            g_min,g_max= glucose_units(design)===:mmoll ? (3.9,10.0) : (70.0,180.0)
            return (bridged(ZoneMPCController(lin,6,5.0,g_min,g_max; Q_zone=p[1],R=p[2],schedule=sched),bridge), ukf_c)
        elseif comp==:basal_bolus
            return (bridged(BasalBolusController(design; basal_rate=default_therapy(design; apply_tuned=false).basal_rate*p[1], carb_ratio=default_therapy(design; apply_tuned=false).carb_ratio*p[2], correction_factor=default_therapy(design; apply_tuned=false).correction_factor*p[3], target_glucose=tgt_d),bridge), ukf_c)
        elseif comp==:nmpc
            return (bridged(NMPCController(design,6,5.0,tgt_d; Q_cost=p[1],R_cost=p[2]),bridge), ukf_c)
        elseif comp==:lqr
            return (bridged(LQRController(lin,5.0,tgt_d; Q_cost=p[1],R_cost=p[2],schedule=sched),bridge), ukf_c)
        else
            error("unknown $comp")
        end
    end
    prev = tuned_defaults(comp, design)
    prev_params = prev===nothing ? nothing : [Float64(getproperty(prev.params,k)) for k in pnames]
    pat=Patient(:check,(BW=70.0,),x0,:synthetic)
    prof=DisturbanceProfile([MealSignal(glucose_units(plant)===:mmoll ? 277.0 : 50.0,60.0), MealSignal(glucose_units(plant)===:mmoll ? 194.0 : 35.0,420.0)])
    scens = tuning_scenarios(pat,4; profile=prof, rng=MersenneTwister(20260804))
    cost_cand = tuning_objective(p->build_cand(p), plant,sn,ac,scens,(0.0,720.0),5.0,obj; target=tgt)
    score_cand = cost_cand(params)
    if prev_params !== nothing
        cost_prev = tuning_objective(p->build_cand(p), plant,sn,ac,scens,(0.0,720.0),5.0,obj; target=tgt)
        score_prev = cost_prev(prev_params)
        println(@sprintf("%-12s %-14s cand=%.4g prev=%.4g %s params=%s", mk, comp, score_cand, score_prev, score_cand < score_prev ? "IMPROVES" : "no-improve", params))
        if score_cand < score_prev - 1e-6
            # would promote
            println("  -> would update tuned_values.jl for $mk/$comp")
        end
    else
        println(@sprintf("%-12s %-14s cand=%.4g (no prev) params=%s", mk, comp, score_cand, params))
    end
    flush(stdout)
end
println("Done")

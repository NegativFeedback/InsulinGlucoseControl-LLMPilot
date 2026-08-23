# scripts/plumbing_resume.jl — resume plumbing tune with timeout guard.
using InsulinGlucoseControl
using Random, Printf, Dates

const PLUMB_TSPAN = (0.0,360.0); const PLUMB_DT=5.0; const PLUMB_ITER=4; const PLUMB_N_RUNS=2
const DATE = string(Dates.today())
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
profile_for(m)= DisturbanceProfile([MealSignal(glucose_units(m)===:mmoll ? 277.0 : 50.0,60.0)])
const _LIN_CACHE=Dict{Symbol,Any}()
op_levels(m)= glucose_units(m)===:mmoll ? [4.0,7.0,14.0] : [72.0,126.0,252.0]
function lin_for(design)
    k=model_key(design)
    get!(_LIN_CACHE,k) do
        pts=glucose_operating_points(design,op_levels(design))
        lin=build_linearization(design; points=pts, dt=PLUMB_DT)
        gs=glucose_state(design); gi=findfirst(==(gs),state_names(design))
        spacing=minimum(abs.(diff([p.x[gi] for p in pts])))
        (lin,GainSchedule([gs],0.05*spacing))
    end
end
function warm_start(comp::Symbol,plant,pnames,literal::Vector{Float64})
    e=tuned_defaults(comp,plant); e===nothing && return copy(literal)
    return [haskey(e.params,k) ? Float64(getproperty(e.params,k)) : literal[i] for (i,k) in pairs(pnames)]
end
function obj_controller(m,pass::Int)
    s= glucose_units(m)===:mmoll ? 1.0 : 1/18.0156
    pass==1 && return LinearWeightedObjective(Dict(:out_of_range=>10.0,:time_below=>50.0,:iae=>1e-4*s,:total_insulin=>1e-5))
    pass==2 && return AsymmetricPenaltyObjective(Dict(:out_of_range=>(0.0,10.0,30.0),:time_below=>(0.0,50.0,200.0),:iae=>(0.0,1e-4*s,5e-4*s)))
    return ChebyshevObjective(Dict(:out_of_range=>10.0,:time_below=>50.0,:iae=>1e-4*s),Dict(:out_of_range=>0.0,:time_below=>0.0,:iae=>0.0))
end
function obj_estimator(m,pass::Int, bridged::Bool)
    # bridged design!=plant => est_* undefined; fall back to closed-loop objective
    if bridged
        s= glucose_units(m)===:mmoll ? 1.0 : 1/18.0156
        pass==1 && return LinearWeightedObjective(Dict(:out_of_range=>10.0,:time_below=>50.0,:iae=>1e-4*s))
        pass==2 && return AsymmetricPenaltyObjective(Dict(:out_of_range=>(0.0,10.0,30.0),:time_below=>(0.0,50.0,200.0)))
        return ChebyshevObjective(Dict(:out_of_range=>10.0,:time_below=>50.0),Dict(:out_of_range=>0.0,:time_below=>0.0))
    end
    pass==1 && return LinearWeightedObjective(Dict(:est_mean_aggregate_error=>1.0,:est_convergence_time=>1e-3,:out_of_range=>1.0))
    pass==2 && return AsymmetricPenaltyObjective(Dict(:est_mean_aggregate_error=>(0.0,1.0,3.0),:out_of_range=>(0.0,1.0,5.0)))
    return ChebyshevObjective(Dict(:est_mean_aggregate_error=>1.0,:out_of_range=>1.0),Dict(:est_mean_aggregate_error=>0.0,:out_of_range=>0.0))
end
function controller_entries(design,bridge,tgt_d,tgt,lin,sched,ukf_c)
    entries=[]
    push!(entries,(:nmpc,[1.9,0.0024],[0.05,1e-5],[50.0,1.0], p->(bridged(NMPCController(design,6,PLUMB_DT,tgt_d; Q_cost=p[1],R_cost=p[2]),bridge),ukf_c),(:Q_cost,:R_cost)))
    push!(entries,(:tube_mpc,[0.599,0.0968],[0.05,1e-5],[50.0,1.0], p->(bridged(TubeMPCController(design,6,PLUMB_DT,tgt_d; Q_cost=p[1],R_cost=p[2]),bridge),ukf_c),(:Q_cost,:R_cost)))
    push!(entries,(:smpc,[1.9,0.0024],[0.05,1e-5],[50.0,1.0], p->(bridged(SMPCController(design,6,PLUMB_DT,tgt_d; Q_cost=p[1],R_cost=p[2]),bridge),ukf_c),(:Q_cost,:R_cost)))
    push!(entries,(:apid,[0.05,1e-4,0.5],[1e-4,1e-7,1e-3],[5.0,1e-2,20.0], p->(bridged(APIDController(design,p[1],p[2],p[3],tgt_d,PLUMB_DT),bridge),ukf_c),(:Kp,:Ki,:Kd)))
    push!(entries,(:linear_mpc,[1.79,0.00246],[0.05,1e-5],[50.0,1.0], p->(bridged(LinearMPCController(lin,6,PLUMB_DT,tgt_d; Q_cost=p[1],R_cost=p[2],schedule=sched),bridge),ukf_c),(:Q_cost,:R_cost)))
    push!(entries,(:lqr,[1.0,0.01],[0.01,1e-5],[50.0,1.0], p->(bridged(LQRController(lin,PLUMB_DT,tgt_d; Q_cost=p[1],R_cost=p[2],schedule=sched),bridge),ukf_c),(:Q_cost,:R_cost)))
    g_min,g_max= glucose_units(design)===:mmoll ? (3.9,10.0) : (70.0,180.0)
    push!(entries,(:zone_mpc,[1.79,0.00246],[0.05,1e-5],[50.0,1.0], p->(bridged(ZoneMPCController(lin,6,PLUMB_DT,g_min,g_max; Q_zone=p[1],R=p[2],schedule=sched),bridge),ukf_c),(:Q_zone,:R)))
    push!(entries,(:basal_bolus,[1.0,1.0,1.0],[0.3,0.3,0.3],[3.0,3.0,3.0], p->(bridged(BasalBolusController(design; basal_rate=default_therapy(design; apply_tuned=false).basal_rate*p[1], carb_ratio=default_therapy(design; apply_tuned=false).carb_ratio*p[2], correction_factor=default_therapy(design; apply_tuned=false).correction_factor*p[3], target_glucose=tgt_d),bridge),ukf_c),(:basal_scale,:carb_scale,:correction_scale)))
    push!(entries,(:composable_mpc,[1.9,0.0024],[0.05,1e-5],[50.0,1.0], p->(bridged(MPCController(design,6,PLUMB_DT,tgt_d; stage_cost=QuadraticTracking(tgt_d,p[1],p[2])),bridge),ukf_c),(:Q_cost,:R_cost)))
    return entries
end
function estimator_entries(design,bridge,lin,sched,ctrl)
    entries=[]; sd=sensor_for(design)
    push!(entries,(:ukf,[0.01,0.01],[1e-5,1e-5],[1.0,1.0], p->(ctrl,bridged(UKFConfig(design,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1)),bridge)),(:Q_scale,:R_scale)))
    push!(entries,(:ekf,[0.01,0.01],[1e-5,1e-5],[1.0,1.0], p->(ctrl,bridged(EKFConfig(design,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1)),bridge)),(:Q_scale,:R_scale)))
    push!(entries,(:mhe,[0.01,0.01],[1e-5,1e-5],[1.0,1.0], p->(ctrl,bridged(MHEConfig(design,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1),6),bridge)),(:Q_scale,:R_scale)))
    push!(entries,(:particle_filter,[0.01,0.01],[1e-5,1e-5],[1.0,1.0], p->(ctrl,bridged(ParticleFilterConfig(design,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1),50),bridge)),(:Q_scale,:R_scale)))
    push!(entries,(:fie,[0.01,0.01],[1e-5,1e-5],[1.0,1.0], p->(ctrl,bridged(FIEConfig(design,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1),12),bridge)),(:Q_scale,:R_scale)))
    tgt_d_lin=target_for(design); lin_ctrl=bridged(LinearMPCController(lin,6,PLUMB_DT,tgt_d_lin; schedule=sched),bridge)
    push!(entries,(:kalman,[0.01,0.01],[1e-5,1e-5],[1.0,1.0], p->(lin_ctrl,bridged(KalmanConfig(lin,sd,scaled_covariance(design,p[1]),reshape([p[2]],1,1); schedule=sched),bridge)),(:Q_scale,:R_scale)))
    return entries
end

function timed_tune(cost,start,method,lo,hi)
    # per-tune wall-clock guard: 60s (SA on asymmetric was hanging)
    ch=Channel(1)
    @async try put!(ch, tune(cost,copy(start); method=method, lower=lo, upper=hi, iterations=PLUMB_ITER)) catch e put!(ch,e) end
    t0=time()
    while !isready(ch) && time()-t0 < 60
        sleep(0.05)
    end
    isready(ch) || error("tune timeout (>60s) for $method")
    r=take!(ch)
    r isa Exception && throw(r)
    return r
end

# Resume: Pass2 from simulated_annealing onward + Pass3 full
for pass in 2:3
    obj_name= pass==2 ? "AsymmetricPenalty" : "Chebyshev"
    println("\n"*"="^80); println("PASS $pass — $obj_name (RESUME)"); println("="^80); flush(stdout)
    # For pass2, skip already-done nelder_mead (already in log) — start at SA
    methods = pass==2 ? [:simulated_annealing, :particle_swarm, :bayesian] : collect(TUNING_METHODS)
    for method in methods
        println("\n-- optimizer: $method --")
        for (mk,design) in DESIGNS
            plant,bridge=plant_for(design); x0=x0_for(plant); lin,sched=lin_for(design)
            sn,ac=sensor_for(plant),actuator_for(plant); pat=Patient(:plumb,(BW=70.0,),x0,:synthetic); prof=profile_for(plant); tgt=target_for(plant); tgt_d= bridge===nothing ? tgt : to_design(bridge,tgt)
            sd=sensor_for(design); ukf_c=bridged(UKFConfig(design,sd,scaled_covariance(design,0.01),reshape([0.01],1,1)),bridge)
            c_entries=controller_entries(design,bridge,tgt_d,tgt,lin,sched,ukf_c)
            for (name,lit,lo,hi,build,pnames) in c_entries
                start=warm_start(name,design,pnames,lit)
                # Skip combos already logged in pass2 nelder_mead (already OK)
                if pass==2 && method==:simulated_annealing && mk==:hovorka && name in (:nmpc,:tube_mpc)
                    continue
                end
                obj=obj_controller(plant,pass)
                cost=tuning_objective(p->build(p),plant,sn,ac,tuning_scenarios(pat,PLUMB_N_RUNS; profile=prof, rng=MersenneTwister(1000+pass*100+hash(name)%100)), PLUMB_TSPAN, PLUMB_DT, obj; failure_penalty=1e6, target=tgt)
                try
                    res=timed_tune(cost,start,method,lo,hi)
                    println(@sprintf("  %-14s %-12s %-18s score=%.4g baseline=%.4g OK",name,mk,method,res.score,res.baseline_score))
                catch err
                    println(@sprintf("  %-14s %-12s %-18s FAILED: %s",name,mk,method,sprint(showerror,err)[1:min(end,100)]))
                end
                flush(stdout)
            end
            ctrl=bridged(NMPCController(design,6,PLUMB_DT,tgt_d),bridge)
            e_entries=estimator_entries(design,bridge,lin,sched,ctrl)
            for (name,lit,lo,hi,build,pnames) in e_entries
                start=warm_start(name,design,pnames,lit)
                is_bridged = bridge !== nothing
                obj=obj_estimator(plant,pass,is_bridged)
                cost=tuning_objective(p->build(p),plant,sn,ac,tuning_scenarios(pat,PLUMB_N_RUNS; profile=prof, rng=MersenneTwister(2000+pass*100+hash(name)%100)), PLUMB_TSPAN, PLUMB_DT, obj; failure_penalty=1e6, target=tgt, include_estimator=!is_bridged)
                try
                    res=timed_tune(cost,start,method,lo,hi)
                    println(@sprintf("  %-14s %-12s %-18s score=%.4g baseline=%.4g OK",name,mk,method,res.score,res.baseline_score))
                catch err
                    println(@sprintf("  %-14s %-12s %-18s FAILED: %s",name,mk,method,sprint(showerror,err)[1:min(end,100)]))
                end
                flush(stdout)
            end
        end
    end
end
println("\nRESUME DONE")

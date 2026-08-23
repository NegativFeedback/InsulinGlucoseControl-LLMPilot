# src/simulation/scenario_runner.jl — centralized scenario helpers.

""" SimulationInputs — bundle for simulate call. """
struct SimulationInputs{M,C,CS,S,A,E,ES,P}
    model::M
    controller::C
    controller_state::CS
    sensor::S
    actuator::A
    estimator::E
    estimator_state::ES
    patient::P
    profile::DisturbanceProfile
    tspan::Tuple{Float64,Float64}
    dt::Float64
    seed::UInt32
    target::Float64
    band::Tuple{Float64,Float64}
end

""" prepare_from_scenario(model, spec; hypo, seed) — resolve scenario per model. """
function prepare_from_scenario(model::AbstractModel, scenario_spec::Union{Symbol,StandardScenario};
                                hypo::Bool=false, seed::Union{Nothing,UInt32}=nothing)
    sc = scenario_spec isa Symbol ? scenario(scenario_spec) : scenario_spec
    r = resolve(sc, model; hypo=hypo)
    s = seed === nothing ? r.seed : seed
    return (x0=r.x0, patient=r.patient, profile=r.profile, tspan=r.tspan, dt=r.dt,
            target=r.target, band=r.band, seed=s)
end

""" prepare_from_table(table, model; ...) — tabular ingestion path. """
function prepare_from_table(table, model::AbstractModel;
                             time_col::Symbol=:time, glucose_col::Symbol=:glucose,
                             insulin_col::Symbol=:insulin, seed::UInt32=UInt32(1))
    # Validate table has required columns via duck-typing
    cols = propertynames(table)
    time_col in cols || throw(ArgumentError("table missing time column :$time_col; has $cols"))
    glucose_col in cols || throw(ArgumentError("table missing glucose column :$glucose_col; has $cols"))
    tcol = getproperty(table, time_col)
    gcol = getproperty(table, glucose_col)
    length(tcol) == length(gcol) || throw(DimensionMismatch("time and glucose columns differ in length"))
    tspan = (Float64(first(tcol)), Float64(last(tcol)))
    dt = length(tcol) > 1 ? Float64(tcol[2] - tcol[1]) : 5.0
    # Build a minimal patient with nominal state as placeholder — external
    # data has no true state, so we use the model's nominal and let the
    # estimator start from it.
    x0 = nominal_state(model)
    patient = Patient(:external, effective_patient_params(model), collect(Float64, x0), :external)
    # Disturbance profile from table: if insulin column present, use it as
    # a constant? For now empty — external data is observation, not simulation
    # disturbance. Caller can override profile if needed.
    profile = DisturbanceProfile(MealSignal[])
    return (x0=collect(Float64,x0), patient=patient, profile=profile, t=tcol, y=gcol,
            tspan=tspan, dt=dt, seed=seed)
end

""" prepare_from_states(model, x0; x̂0,tspan,dt,seed, ...) — direct state-vector path. """
function prepare_from_states(model::AbstractModel, x0::AbstractVector{<:Real};
                              x̂0::Union{Nothing,AbstractVector{<:Real}}=nothing,
                              tspan::Tuple{Real,Real}=(0.0,360.0), dt::Real=5.0,
                              seed::UInt32=UInt32(1),
                              profile::Union{Nothing,DisturbanceProfile}=nothing,
                              patient::Union{Nothing,Patient}=nothing)
    n = length(state_names(model))
    length(x0) == n || throw(DimensionMismatch("x0 length $(length(x0)) != n_states $n for $(typeof(model))"))
    x0v = collect(Float64, x0)
    x̂0v = x̂0 === nothing ? copy(x0v) : collect(Float64, x̂0)
    length(x̂0v) == n || throw(DimensionMismatch("x̂0 length $(length(x̂0v)) != n_states $n"))
    prof = profile === nothing ? DisturbanceProfile(MealSignal[]) : profile
    pat = patient === nothing ? Patient(:direct, effective_patient_params(model), x0v, :synthetic) : patient
    return (x0=x0v, x̂0=x̂0v, patient=pat, profile=prof,
            tspan=(Float64(tspan[1]), Float64(tspan[2])), dt=Float64(dt), seed=seed)
end

""" run_canonical(model, controller, sensor, actuator; scenario, estimator, ...) -> trace. """
function run_canonical(model::AbstractModel, controller::AbstractController,
                        sensor::SensorModel, actuator::ActuatorModel;
                        scenario::Union{Symbol,StandardScenario,AbstractVector{<:Real},Any}=:single_meal,
                        estimator::Union{Nothing,AbstractEstimator}=nothing,
                        estimator_state=nothing,
                        hypo::Bool=false, seed::Union{Nothing,UInt32}=nothing,
                        patient::Union{Nothing,Patient}=nothing,
                        tspan=nothing, dt=nothing, kwargs...)
    # Direct state vector mode
    if scenario isa AbstractVector{<:Real}
        prep = prepare_from_states(model, scenario; tspan=tspan===nothing ? (0.0,360.0) : tspan,
                                    dt=dt===nothing ? 5.0 : dt, seed=seed===nothing ? UInt32(1) : seed,
                                    patient=patient, kwargs...)
        tspan_use = prep.tspan; dt_use = prep.dt; prof = prep.profile
        pat = prep.patient; x0 = prep.x0; x̂0 = prep.x̂0
        # Need to build estimator_state if estimator given and not supplied
        es = estimator_state
        if estimator !== nothing && es === nothing
            es = initial_state(estimator, x̂0, scaled_covariance(model, 0.1))
        end
        cs = initial_state(controller)
        return simulate(model, controller, cs, sensor, actuator,
                         estimator === nothing ? nothing : estimator,
                         estimator === nothing ? nothing : es,
                         pat, prof, tspan_use, dt_use;
                         rng=MersenneTwister(prep.seed), label="canonical-direct")
    end

    # Table mode: duck-type Tables
    if !(scenario isa Symbol) && !(scenario isa StandardScenario) && !(scenario isa AbstractVector)
        # Check if it looks like a table (has propertynames with time/glucose)
        try
            cols = propertynames(scenario)
            if :time in cols || :glucose in cols
                prep = prepare_from_table(scenario, model; seed=seed===nothing ? UInt32(1) : seed)
                # For table, we simulate from nominal state, not from table's glucose
                pat = prep.patient; prof = prep.profile; tspan_use = prep.tspan; dt_use = prep.dt
                cs = initial_state(controller)
                es = estimator_state
                if estimator !== nothing && es === nothing
                    es = initial_state(estimator, prep.x0, scaled_covariance(model, 0.1))
                end
                return simulate(model, controller, cs, sensor, actuator,
                                 estimator === nothing ? nothing : estimator,
                                 estimator === nothing ? nothing : es,
                                 pat, prof, tspan_use, dt_use;
                                 rng=MersenneTwister(prep.seed), label="canonical-table")
            end
        catch
            # Not a table, fall through to scenario dispatch
        end
    end

    # Canonical scenario mode
    _scenario_val = scenario
    sc = _scenario_val isa Symbol ? InsulinGlucoseControl.scenario(_scenario_val) : _scenario_val::StandardScenario
    r = resolve(sc, model; hypo=hypo)
    tspan_use = tspan === nothing ? r.tspan : tspan
    dt_use = dt === nothing ? r.dt : dt
    seed_use = seed === nothing ? r.seed : seed
    pat = patient === nothing ? r.patient : patient
    prof = r.profile
    cs = initial_state(controller)
    # Build estimator state from r.x0 if needed
    es = estimator_state
    if estimator !== nothing && es === nothing
        es = initial_state(estimator, copy(r.x0), scaled_covariance(model, 0.1))
    end
    return simulate(model, controller, cs, sensor, actuator,
                     estimator === nothing ? nothing : estimator,
                     estimator === nothing ? nothing : es,
                     pat, prof, tspan_use, dt_use;
                     rng=MersenneTwister(seed_use), label="canonical-$(sc.name)")
end

""" simulate_evolution(model, x0; tspan,dt,controller, ...) -> trace or vector of states. """
function simulate_evolution(model::AbstractModel, x0::AbstractVector{<:Real};
                             tspan::Tuple{Real,Real}=(0.0,60.0), dt::Real=5.0,
                             profile::DisturbanceProfile=DisturbanceProfile(MealSignal[]),
                             controller=nothing, sensor=nothing, actuator=nothing,
                             estimator=nothing, estimator_state=nothing,
                             kwargs...)
    # Closed-loop delegation: if a controller/sensor/actuator triple is given,
    # run the loop via run_canonical's direct-state path rather than bare advance.
    if controller !== nothing
        sensor === nothing && throw(ArgumentError("simulate_evolution with controller requires sensor"))
        actuator === nothing && throw(ArgumentError("simulate_evolution with controller requires actuator"))
        return run_canonical(model, controller, sensor, actuator;
                              scenario=collect(Float64, x0),
                              estimator=estimator, estimator_state=estimator_state,
                              tspan=tspan, dt=Float64(dt), kwargs...)
    end
    n = length(state_names(model))
    length(x0) == n || throw(DimensionMismatch("x0 length $(length(x0)) != n_states $n"))
    t0,tf = Float64(tspan[1]), Float64(tspan[2])
    steps = Int(round((tf - t0)/dt))
    xs = Vector{Vector{Float64}}(undef, steps+1)
    xs[1] = collect(Float64, x0)
    x = copy(xs[1])
    for k in 1:steps
        t = t0 + (k-1)*dt
        d = [meal_rate(profile, t)]
        # Pad d to model's disturbance_inputs length if needed
        dn = length(disturbance_input_names(model))
        dvec = length(d) == dn ? d : [d[1] for _ in 1:dn]
        x = advance(model, x, zeros(length(control_input_names(model))), dvec, t, Float64(dt))
        xs[k+1] = copy(x)
    end
    return xs
end
# test/test_api_conformance.jl — registry completeness guard. Walks the module
# for controller/estimator/model types and option-valued families to ensure
# every capability is reachable through the API.

using Test
using InsulinGlucoseControl
const IGC = InsulinGlucoseControl

"""
Non-abstract subtypes of `T` defined in the package, by type NAME.

NOT `isconcretetype`. Most controllers and estimators are parametric —
`DualController{E}`, `NMPCController{M}` — so the module binding is a
`UnionAll`, for which `isconcretetype` is FALSE. An earlier version of this
walker filtered on it and therefore found almost nothing: every check below
passed vacuously, and the guard would not have caught an unregistered
parametric controller, which is nearly all of them. A conformance test that
passes because it examined nothing is worse than no conformance test.

Filtering on `!isabstracttype` keeps the `UnionAll`s, which is what the
registry stores anyway.
"""
function package_subtypes(T::Type)
    out = Symbol[]
    for nm in names(IGC; all = true)
        isdefined(IGC, nm) || continue
        v = getfield(IGC, nm)
        v isa Type || continue
        v === T && continue
        try
            (v <: T && !isabstracttype(v)) && push!(out, Base.typename(v).name)
        catch
        end
    end
    return unique(out)
end

const EXEMPT = Dict(
    :DualController      => "wraps a controller handle + waveform library; not scalar-constructible",
    :LinearMPCController => "needs a LinearizedModel, which has no scalar construction path yet",
    :SMPCController      => "needs a function-valued scenario sampler; covered by mpc/n_scenarios",
    :KalmanConfig        => "needs a LinearizedModel, as above",
    :FIEConfig           => "reachable as (estimator, horizon) with full_information = true",
    # WITHHELD, not missing. The constructor refuses (see
    # control/run_to_run.jl) because the component stayed flat under tuning
    # on all three design models after both of its scenario defects were
    # corrected. It is unregistered rather than registered-and-throwing,
    # because a registry entry that cannot construct is precisely what the
    # "every registered entry actually constructs" test exists to prevent:
    # it appears in introspection and fails only when a foreign caller
    # reaches it. Re-register when the refusal is lifted.
    :RunToRunController  => "constructor refuses for now; unregistered rather than registered-and-throwing",
)

# Abstract supertype -> the registry kind that must cover it. Adding a row
# here is how a new FAMILY of top-level types gets guarded; adding a type
# inside an existing family needs no test edit, which is the point.
const TOP_LEVEL_FAMILIES = (
    (AbstractController, :controller),
    (AbstractEstimator,  :estimator),
    (AbstractStageCost,  :stage_cost),
)

@testset "API conformance" begin

    @testset "every concrete top-level type is registered or exempt" begin
        for (super, kind) in TOP_LEVEL_FAMILIES
            @testset "$kind" begin
                regnames = Set(Base.typename(api_entry(kind, n).type).name
                               for n in api_names(kind))
                walked = package_subtypes(super)
                # Guard the guard: an empty walk is the vacuous-pass failure
                # mode that once hid every one of these checks.
                @test !isempty(walked)
                for base in walked
                    if base in regnames
                        @test true
                    else
                        # A named exemption passes; anything else FAILS with
                        # the type name, so the fix is obvious from the
                        # failure alone.
                        @test haskey(EXEMPT, base) ||
                              error("$kind $base is not registered in the API " *
                                    "and is not in EXEMPT. Add a " *
                                    "`register_api!(:$kind, ...)` in " *
                                    "src/api/registry.jl, or add a documented " *
                                    "exemption.")
                    end
                end
            end
        end
    end

    @testset "every exemption names a type that still exists" begin
        # A stale exemption silently re-opens the hole it was granted for.
        all_names = Set(Iterators.flatten(package_subtypes(s)
                                          for (s, _) in TOP_LEVEL_FAMILIES))
        for k in keys(EXEMPT)
            @test k in all_names
        end
    end

    @testset "every registered entry actually constructs" begin
        # A registration that does not build is worse than none: it appears
        # in introspection and fails only when a foreign caller tries it.
        m = api_construct(:model, "hovorka", Dict{Symbol,Any}(:BW => 70.0))
        @test m isa AbstractModel
        s = SensorModel(m, [StateSensorConfig(:G_t, 5.0;
                             noise_model = GaussianNoise(0.1))])
        # Every REQUIRED parameter of every registered controller must
        # appear here, or that controller cannot be built generically. The
        # per-entry filter below picks out only the ones each accepts.
        req = Dict{Symbol,Any}(:horizon => 4, :dt => 5.0, :target_glucose => 6.0,
                                :Kp => 0.05, :Ki => 1e-4, :Kd => 0.5,
                                :basal_rate => 10.0, :carb_ratio => 10.0,
                                :correction_factor => 2.0)
        for name in api_names(:controller)
            e = api_entry(:controller, name)
            p = Dict{Symbol,Any}(k => v for (k, v) in req
                                  if any(q -> q.name === k, e.params))
            # A COMPOSITE ENTRY NEEDS A COMPOSITE CONTEXT. `offset_free`
            # takes another controller; the ctx is built from the entry's
            # own `needs` rather than hardcoded, so a future entry needing
            # a different handle is covered without editing this loop.
            # `run_to_run` adjusts THERAPY SETTINGS, so its inner must be
            # the controller that has them. An NMPC has a horizon and a
            # stage cost instead, and the constructor refuses it by type.
            # `bridged` needs a design model, a PLANT, and an inner
            # component built on the design model — three handles, which is
            # what the ctx mechanism is for.
            if name == "bridged"
                dm = baked_bergman()
                obj = api_construct(:controller, name, Dict{Symbol,Any}();
                        ctx = (model = dm, plant = m,
                               inner = NMPCController(dm, 4, 5.0, 108.0)))
                @test obj isa AbstractController
                continue
            end
            inner = name == "run_to_run" ?
                BasalBolusController(m; basal_rate = 10.0, carb_ratio = 10.0,
                                      correction_factor = 2.0, target_glucose = 6.0) :
                NMPCController(m, 4, 5.0, 6.0)
            ctx = (model = m, sensor = s, inner = inner)
            ctx = NamedTuple{Tuple(e.needs)}(map(f -> getfield(ctx, f), Tuple(e.needs)))
            obj = api_construct(:controller, name, p; ctx = ctx)
            @test obj isa AbstractController
        end
        for name in api_names(:estimator)
            if name == "bridged"
                dm = baked_bergman()
                sd = SensorModel(dm, [StateSensorConfig(glucose_observable(dm), 5.0)])
                obj = api_construct(:estimator, name, Dict{Symbol,Any}();
                        ctx = (model = dm, plant = m, inner = UKFConfig(dm, sd)))
                @test obj isa AbstractEstimator
                continue
            end
            obj = api_construct(:estimator, name, Dict{Symbol,Any}();
                                 ctx = (model = m, sensor = s))
            @test obj isa AbstractEstimator
        end
        for name in api_names(:model)
            @test api_construct(:model, name) isa AbstractModel
        end
    end

    @testset "registry introspection is complete and self-describing" begin
        @test !isempty(api_kinds())
        for k in api_kinds(), n in api_names(k)
            e = api_entry(k, n)
            @test e.kind === k && e.name == n
            @test !isempty(e.doc)                    # every entry explains itself
            for p in e.params
                @test p.kind in IGC.API_PARAM_KINDS
                # A required parameter with a default is contradictory.
                @test !(p.required && p.default !== nothing)
            end
        end
    end

    @testset "unknown parameters are refused, never silently dropped" begin
        m = api_construct(:model, "hovorka")
        err = try
            api_construct(:controller, "nmpc",
                Dict{Symbol,Any}(:horizon => 4, :dt => 5.0, :target_glucose => 6.0,
                                  :typoed_param => 1.0); ctx = (model = m,))
            nothing
        catch e; e end
        @test err !== nothing
        @test occursin("has no parameter", sprint(showerror, err))
        # Missing required parameters are named, not defaulted.
        err2 = try
            api_construct(:controller, "nmpc", Dict{Symbol,Any}(); ctx = (model = m,))
            nothing
        catch e; e end
        @test err2 !== nothing
        @test occursin("requires parameter", sprint(showerror, err2))
        # Missing context is a named error, not an internal one.
        err3 = try
            api_construct(:estimator, "ukf", Dict{Symbol,Any}(); ctx = (model = m,))
            nothing
        catch e; e end
        @test err3 !== nothing
        @test occursin("sensor", sprint(showerror, err3))
        @test_throws Exception api_entry(:controller, "no_such_controller")
        @test_throws Exception api_construct(:model, "no_such_model")
    end

    @testset "a full loop built ENTIRELY through the API runs" begin
        # The end-to-end claim: a caller who can only reach the registry —
        # i.e. a C or MATLAB caller — can still assemble and run a closed
        # loop, not merely construct a plant.
        m = api_construct(:model, "hovorka", Dict{Symbol,Any}(:BW => 70.0))
        s = SensorModel(m, [StateSensorConfig(:G_t, 5.0;
                             noise_model = GaussianNoise(0.1))])
        ctrl = api_construct(:controller, "nmpc",
                Dict{Symbol,Any}(:horizon => 4, :dt => 5.0, :target_glucose => 6.0);
                ctx = (model = m,))
        est  = api_construct(:estimator, "ukf", Dict{Symbol,Any}(:q_scale => 0.01);
                ctx = (model = m, sensor = s))
        x0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                   :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[n] for n in state_names(m)]
        tr = simulate(m, ctrl, NMPCState(4), s,
                       ActuatorModel(m, [ChannelActuatorConfig(:U_i)]),
                       est, UKFState(copy(x0), scaled_covariance(m, 0.1)),
                       Patient(:api, (BW = 70.0,), x0, :synthetic),
                       scenario(:single_meal).profile,
                       (0.0, 120.0), 5.0)
        @test all(isfinite, tr.y[:G_t])
        @test isfinite(metrics_report(tr; target = 6.0)[:mean_glucose])
    end
end

"""
Legal values of an option-valued parameter, read from its own doc string.

The convention is that a `:symbol` parameter offering a fixed set of values
documents them as `"a | b | c"`, which is what `igc_param_info` hands a
foreign caller. Parsing it here is deliberate: it makes the documentation
the single source of truth AND machine-checked, instead of a second list
that drifts from the constructor.
"""
function doc_options(kind::Symbol, entry::AbstractString, param::Symbol)
    ps = filter(q -> q.name === param, api_params(kind, entry))
    length(ps) == 1 || error("$kind/$entry has no unique parameter $param")
    d = first(ps).doc
    occursin('|', d) || error("parameter $param of $kind/$entry is option-valued " *
                              "but its doc does not list the options as `a | b | c`; " *
                              "a C caller reading igc_param_info cannot discover them")
    return [Symbol(strip(s)) for s in split(d, '|')]
end

# Each family: where the option lives, how to build its parent, and how to
# dig the constructed object back out for identification.
const OPTION_FAMILIES = (
    (label  = "sensor noise model",
     kind   = :sensor, entry = "cgm", param = :noise,
     types  = () -> package_subtypes(AbstractNoiseModel),
     params = o -> Dict{Symbol, Any}(:noise => o, :sigma => 0.1,
                                      :correlation_time => 15.0),
     probe  = s -> Base.typename(typeof(s.configs[:G_t].noise_model)).name),

    (label  = "sensor fault model",
     kind   = :sensor, entry = "cgm", param = :fault,
     types  = () -> package_subtypes(AbstractFaultModel),
     params = o -> Dict{Symbol, Any}(:fault => o, :dropout_prob => 0.25,
                                      :drift_rate => 0.01),
     probe  = s -> Base.typename(typeof(s.configs[:G_t].fault_model)).name),

    (label  = "pump delivery model",
     kind   = :actuator, entry = "pump", param = :delivery,
     # Delivery models have NO abstract supertype — they are duck-typed on
     # `apply_delivery`, so there is nothing to call `subtypes` on. The
     # enumeration falls back to the `*Delivery` naming convention, and the
     # testset below verifies that convention actually holds rather than
     # assuming it. See the note at the end of this file.
     types  = () -> [n for n in delivery_type_names()],
     # `:ideal` must NOT carry a quantum: a non-zero quantum is honoured for
     # backward compatibility and would yield QuantizedDelivery, hiding
     # IdentityDelivery from the coverage set.
     params = o -> o === :quantized ?
                   Dict{Symbol, Any}(:delivery => o, :quantum => 0.05) :
                   Dict{Symbol, Any}(:delivery => o, :max_rate_change => 0.1,
                                      :delay_minutes => 10.0),
     probe  = a -> Base.typename(typeof(a.configs[:U_i].delivery_fn)).name),
)

"Package types whose name ends in `Delivery`; see the convention check below."
function delivery_type_names()
    out = Symbol[]
    for nm in names(IGC; all = true)
        isdefined(IGC, nm) || continue
        v = getfield(IGC, nm)
        v isa Type || continue
        # Unwrap rather than call `typename`: the module exports Union
        # aliases, and `typename` THROWS on a Union whose components have
        # different names. `unwrap_unionall` turns `Foo{T}` into `Foo` and
        # leaves a Union as a Union, which the `isa DataType` test then
        # drops — a Union is never a delivery model, only an alias over
        # them.
        base = Base.unwrap_unionall(v)
        base isa DataType || continue
        n = base.name.name
        endswith(String(n), "Delivery") && push!(out, n)
    end
    return unique(out)
end

@testset "option-valued types are reachable through their parent entry" begin
    m = api_construct(:model, "hovorka")
    for fam in OPTION_FAMILIES
        @testset "$(fam.label)" begin
            opts = doc_options(fam.kind, fam.entry, fam.param)
            @test !isempty(opts)
            produced = Set{Symbol}()
            for o in opts
                obj = api_construct(fam.kind, fam.entry, fam.params(o);
                                     ctx = (model = m,))
                push!(produced, fam.probe(obj))
            end
            declared = Set(fam.types())
            @test !isempty(declared)
            # THE COVERAGE CLAIM: every concrete type in the family is
            # produced by some documented option. A failure names exactly
            # the types a foreign caller cannot reach.
            missing_types = setdiff(declared, produced)
            @test isempty(missing_types) ||
                  error("$(fam.label): $(join(sort(collect(missing_types)), ", ")) " *
                        "cannot be constructed through the API. Extend the " *
                        "`$(fam.param)` parameter of $(fam.kind)/$(fam.entry) in " *
                        "src/api/registry.jl and list the new value in its doc.")
            # And the reverse: no documented option is a no-op that quietly
            # collapses onto another type.
            @test length(produced) == length(opts)
        end
    end

    # An undocumented value is refused rather than silently defaulted —
    # otherwise a typo in a MATLAB script yields a plausible-looking run.
    @test_throws Exception api_construct(:sensor, "cgm",
        Dict{Symbol, Any}(:fault => :not_a_fault); ctx = (model = m,))
    @test_throws Exception api_construct(:actuator, "pump",
        Dict{Symbol, Any}(:delivery => :not_a_delivery); ctx = (model = m,))
end

# Controllers that HONOUR a supplied stage cost. `apid` is a PID law — it
# has no objective to replace, so a stage cost handed to it is ignored. That
# is a real asymmetry in the API and this list records it rather than
# leaving a caller to discover it from a silently unchanged result.
# `linear_mpc`/`smpc` are in EXEMPT (need LinearizedModel / function-valued
# sampler) so they are not API-constructible and are excluded here;
# the remaining three are the only registered controllers with a stage_cost field.
const STAGE_COST_CONSUMERS = ("mpc", "nmpc", "tube_mpc")

@testset "every registered stage cost actually reaches a controller" begin
    # BEING CONSTRUCTIBLE IS NOT BEING USABLE. The `:stage_cost` kind was
    # registered first and wired second; in between, a caller could build
    # every cost in the registry and attach none of them, with the whole
    # conformance file green. Coverage of a kind therefore has to mean
    # "reaches the thing that consumes it", not "constructs".
    m = api_construct(:model, "hovorka")
    base = Dict{Symbol, Any}(:horizon => 4, :dt => 5.0, :target_glucose => 6.0,
                              :Kp => 0.05, :Ki => 1e-4, :Kd => 0.5,
                              :basal_rate => 10.0, :carb_ratio => 10.0,
                              :correction_factor => 2.0)
    params_for(cn) = Dict{Symbol, Any}(k => v for (k, v) in base
                                        if any(q -> q.name === k,
                                               api_params(:controller, cn)))
    @test !isempty(api_names(:stage_cost))
    for scname in api_names(:stage_cost)
        # Required params have no default by construction; 6.0 stands in
        # (every required stage-cost param is a glucose-scale float).
        sp = Dict{Symbol, Any}(q.name => 6.0
                               for q in api_params(:stage_cost, scname) if q.required)
        sc = api_construct(:stage_cost, scname, sp)
        for cname in STAGE_COST_CONSUMERS
            ctrl = api_construct(:controller, cname, params_for(cname);
                                  ctx = (model = m, stage_cost = sc))
            # IDENTITY, not just type: a controller that rebuilt its own
            # cost of the same type would pass a type check while ignoring
            # everything the caller configured.
            @test ctrl.stage_cost === sc
        end
    end

    # Omitting the cost must leave every controller exactly as before —
    # this wiring is additive or it is a silent behaviour change.
    for cname in STAGE_COST_CONSUMERS
        ctrl = api_construct(:controller, cname, params_for(cname); ctx = (model = m,))
        @test ctrl.stage_cost isa QuadraticTracking
    end

    # The consumer list is exhaustive: any controller with a `stage_cost`
    # field and no entry here is one the API cannot configure.
    for cname in api_names(:controller)
        e = api_entry(:controller, cname)
        cname == "bridged" && continue    # needs a plant handle; covered above
        inner = cname == "run_to_run" ?
            BasalBolusController(m; basal_rate = 10.0, carb_ratio = 10.0,
                                  correction_factor = 2.0, target_glucose = 6.0) :
            NMPCController(m, 4, 5.0, 6.0)
        full = (model = m, sensor = SensorModel(m, [StateSensorConfig(:G_t, 5.0)]),
                inner = inner)
        cx = NamedTuple{Tuple(e.needs)}(map(f -> getfield(full, f), Tuple(e.needs)))
        ctrl = api_construct(:controller, cname, params_for(cname); ctx = cx)
        @test (:stage_cost in fieldnames(typeof(ctrl))) == (cname in STAGE_COST_CONSUMERS)
    end
end

@testset "the shipped C header agrees with the live registry" begin
    # build/igc.h is hand-maintained and SHIPPED — it is what a MATLAB
    # `loadlibrary` call and every C caller compile against. Its kind list
    # had already drifted (no `stage_cost`) before this test existed, which
    # is the same forgetting the registry was built to eliminate, just
    # relocated into a file Julia never reads.
    hdr = joinpath(dirname(@__DIR__), "build", "igc.h")
    @test isfile(hdr)
    line = nothing
    for l in eachline(hdr)
        if occursin("IGC_KINDS:", l)
            line = l
            break
        end
    end
    @test line !== nothing
    listed = Set(Symbol.(split(strip(split(line, "IGC_KINDS:")[2]))))
    @test listed == Set(api_kinds())
end

@testset "the delivery naming convention the guard relies on holds" begin
    # `delivery_type_names` enumerates by NAME because delivery models have
    # no abstract supertype. That is only sound while every delivery model
    # is named `*Delivery`. Check it against the dispatch table: anything
    # with its own `apply_delivery` method must follow the convention, or
    # the coverage test above would silently stop seeing it.
    seen = 0
    for meth in methods(IGC.apply_delivery)
        T = meth.sig.parameters[2]
        T === Any && continue          # the generic stateless fallback
        seen += 1
        @test endswith(String(Base.typename(T).name), "Delivery")
    end
    @test seen > 0
end

@testset "registry drives sensors and actuators too" begin
    m = api_construct(:model, "hovorka")
    @test api_construct(:sensor, "cgm", Dict{Symbol,Any}(:sigma => 0.2);
                         ctx = (model = m,)) isa SensorModel
    @test api_construct(:sensor, "cgm", Dict{Symbol,Any}(:noise => :none);
                         ctx = (model = m,)) isa SensorModel
    @test api_construct(:sensor, "cgm",
            Dict{Symbol,Any}(:noise => :colored, :correlation_time => 20.0);
            ctx = (model = m,)) isa SensorModel
    # An unknown noise kind is refused rather than silently defaulted.
    @test_throws Exception api_construct(:sensor, "cgm",
        Dict{Symbol,Any}(:noise => :not_a_noise_model); ctx = (model = m,))
    @test api_construct(:actuator, "pump", Dict{Symbol,Any}(); ctx = (model = m,)) isa ActuatorModel
    @test api_construct(:actuator, "pump", Dict{Symbol,Any}(:quantum => 0.5);
                         ctx = (model = m,)) isa ActuatorModel
end

@testset "api_simulate and trace read-back" begin
    m = api_construct(:model, "hovorka")
    s = api_construct(:sensor, "cgm", Dict{Symbol,Any}(); ctx = (model = m,))
    a = api_construct(:actuator, "pump", Dict{Symbol,Any}(); ctx = (model = m,))
    c = api_construct(:controller, "nmpc",
          Dict{Symbol,Any}(:horizon => 4, :dt => 5.0, :target_glucose => 6.0);
          ctx = (model = m,))
    e = api_construct(:estimator, "ukf", Dict{Symbol,Any}(); ctx = (model = m, sensor = s))
    x0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
               :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[n] for n in state_names(m)]

    tr = api_simulate(m, c, e, s, a; x0 = x0, meal_carbs = [277.0],
                       meal_times = [60.0], tspan = (0.0, 240.0), dt = 5.0, seed = 7)
    @test tr isa SimulationTrace
    @test length(tr.t) == 49

    # DETERMINISTIC UNDER A SEED — otherwise nothing built on it is comparable.
    tr2 = api_simulate(m, c, e, s, a; x0 = x0, meal_carbs = [277.0],
                        meal_times = [60.0], tspan = (0.0, 240.0), dt = 5.0, seed = 7)
    @test api_trace_series(tr, "G_t") == api_trace_series(tr2, "G_t")

    names = api_trace_series_names(tr)
    @test "t" in names && "G_t" in names && "u:U_i" in names && "x:Q1" in names
    for n in names
        @test length(api_trace_series(tr, n)) == length(tr.t)
    end
    # Series are addressed by NAME; the state storage order is not the
    # published equation order, so an index-based API would be a trap.
    @test api_trace_series(tr, "x:Q1") == tr.x[findfirst(==(:Q1), state_names(m)), :]
    @test_throws Exception api_trace_series(tr, "no_such_series")
    @test_throws Exception api_trace_series(tr, "x:not_a_state")

    @test !isempty(api_metric_names(tr))
    @test api_trace_metric(tr, "mean_glucose"; target = 6.0) ≈
          metrics_report(tr; target = 6.0)[:mean_glucose]
    @test_throws Exception api_trace_metric(tr, "not_a_metric")
    # `units` is context, not a number — asking for it as a metric is refused.
    @test_throws Exception api_trace_metric(tr, "units")

    # Validation
    @test_throws Exception api_simulate(m, c, e, s, a; x0 = [1.0, 2.0])
    @test_throws Exception api_simulate(m, c, e, s, a; x0 = x0,
        meal_carbs = [1.0, 2.0], meal_times = [1.0])
    @test_throws Exception api_simulate(m, c, e, s, a; x0 = x0, tspan = (100.0, 0.0))
    @test_throws Exception api_simulate(m, c, e, s, a; x0 = x0, dt = 0.0)
end

@testset "C: the whole rig, discovered and driven with no prior knowledge" begin
    cs(x) = Vector{UInt8}(x * "\0")
    function rdstr(f, args...; n = 512)
        b = zeros(UInt8, n)
        r = GC.@preserve b f(args..., Ptr{Cchar}(pointer(b)), Cint(n))
        return r < 0 ? "" : first(String(copy(b)), r)
    end
    # Enumerate rather than assume.
    kc = Ref{Cint}(0)
    @test IGC.igc_kind_count(Base.unsafe_convert(Ptr{Cint}, kc)) == IGC.IGC_OK
    @test kc[] == length(api_kinds())
    kinds = [rdstr(IGC.igc_kind_name, Cint(i)) for i in 1:kc[]]
    @test Set(kinds) == Set(String.(api_kinds()))
    @test IGC.igc_kind_name(Cint(0), Ptr{Cchar}(C_NULL), Cint(8)) ==
          IGC.IGC_ERR_INVALID_ARGUMENT

    kb = cs("controller"); ec = Ref{Cint}(0)
    GC.@preserve kb ec IGC.igc_entry_count(Ptr{Cchar}(pointer(kb)),
                                            Base.unsafe_convert(Ptr{Cint}, ec))
    @test ec[] == length(api_names(:controller))
    nb = cs("nmpc"); pc = Ref{Cint}(0)
    GC.@preserve kb nb pc IGC.igc_param_count(Ptr{Cchar}(pointer(kb)),
        Ptr{Cchar}(pointer(nb)), Base.unsafe_convert(Ptr{Cint}, pc))
    @test pc[] == length(api_params(:controller, "nmpc"))
    rec = rdstr(IGC.igc_param_info, Ptr{Cchar}(pointer(kb)), Ptr{Cchar}(pointer(nb)), Cint(1))
    @test count(==('|'), rec) == 4          # name|kind|required|default|doc

    h = Ref{Cint}(0)
    function create(kind, name, pn, pv; mh = 0, sh = 0)
        kb2 = cs(kind); nb2 = cs(name); pnb = cs(pn)
        np = isempty(pn) ? 0 : length(split(pn, ","))
        rc = GC.@preserve kb2 nb2 pnb pv h IGC.igc_create(
            Ptr{Cchar}(pointer(kb2)), Ptr{Cchar}(pointer(nb2)), Ptr{Cchar}(pointer(pnb)),
            isempty(pv) ? Ptr{Cdouble}(C_NULL) : pointer(pv), Cint(np),
            Cint(mh), Cint(sh), Base.unsafe_convert(Ptr{Cint}, h))
        @test rc == IGC.IGC_OK
        return h[]
    end
    mh = create("model", "hovorka", "BW", [70.0])
    sh = create("sensor", "cgm", "sigma", [0.1]; mh = mh)
    ah = create("actuator", "pump", "", Float64[]; mh = mh)
    ch = create("controller", "nmpc", "horizon,dt,target_glucose", [4.0, 5.0, 6.0]; mh = mh)
    eh = create("estimator", "ukf", "q_scale", [0.01]; mh = mh, sh = sh)
    @test all(>(0), (mh, sh, ah, ch, eh))

    nm = state_names(IGC._lookup(mh))
    d = Dict(:Q1 => 100.0, :Q2 => 100.0, :I_t => 5.0)
    xs = [get(d, s, 0.0) for s in nm]
    carbs = [277.0]; times = [60.0]; th = Ref{Cint}(0)
    rc = GC.@preserve xs carbs times th IGC.igc_simulate(
        Cint(mh), Cint(ch), Cint(eh), Cint(sh), Cint(ah),
        pointer(xs), Cint(length(xs)), pointer(carbs), pointer(times), Cint(1),
        0.0, 240.0, 5.0, Cint(7), 0.1, Base.unsafe_convert(Ptr{Cint}, th))
    @test rc == IGC.IGC_OK

    tl = Ref{Cint}(0); IGC.igc_trace_length(th[], Base.unsafe_convert(Ptr{Cint}, tl))
    @test tl[] == 49
    sc = Ref{Cint}(0); IGC.igc_trace_series_count(th[], Base.unsafe_convert(Ptr{Cint}, sc))
    @test sc[] == length(api_trace_series_names(IGC._lookup(th[])))
    buf = zeros(Float64, tl[]); gb = cs("G_t")
    rc = GC.@preserve buf gb IGC.igc_trace_series(th[], Ptr{Cchar}(pointer(gb)),
                                                   pointer(buf), Cint(tl[]))
    @test rc == IGC.IGC_OK
    # THE END-TO-END EQUALITY: the C path and the Julia path agree exactly.
    @test buf == api_trace_series(IGC._lookup(th[]), "G_t")
    # A wrong buffer size is refused, not overrun.
    @test GC.@preserve buf gb IGC.igc_trace_series(th[], Ptr{Cchar}(pointer(gb)),
              pointer(buf), Cint(3)) == IGC.IGC_ERR_INVALID_ARGUMENT
    mo = Ref{Cdouble}(0.0); mb = cs("mean_glucose")
    GC.@preserve mb mo IGC.igc_trace_metric(th[], Ptr{Cchar}(pointer(mb)), 6.0,
                                             Base.unsafe_convert(Ptr{Cdouble}, mo))
    @test mo[] ≈ metrics_report(IGC._lookup(th[]); target = 6.0)[:mean_glucose]
    # Symbol parameters cross as `name=value` inside the name list.
    ch2 = create("controller", "nmpc", "horizon,dt,target_glucose,solver=fminbox",
                  [4.0, 5.0, 6.0, 0.0]; mh = mh)
    @test IGC._lookup(ch2).solver === :fminbox

    # CONTEXT HANDLES cross as `ctx:<field>` with the handle as the value.
    # This is the composite-construction path: a C caller builds an
    # objective and hands it to a controller, with no ABI slot for it.
    sch = create("stage_cost", "risk_space", "u_weight", [0.02])
    ch3 = create("controller", "nmpc",
                  "horizon,dt,target_glucose,ctx:stage_cost",
                  [4.0, 5.0, 6.0, Float64(sch)]; mh = mh)
    @test IGC._lookup(ch3).stage_cost === IGC._lookup(sch)
    # Same rig without it keeps the default — the path is additive.
    @test IGC._lookup(ch).stage_cost isa QuadraticTracking
    # A dangling context handle is a named error, not a silent default.
    bad = cs("controller"); bn = cs("nmpc")
    pn = cs("horizon,dt,target_glucose,ctx:stage_cost")
    pv = [4.0, 5.0, 6.0, 99999.0]; bh = Ref{Cint}(0)
    rc_bad = GC.@preserve bad bn pn pv bh IGC.igc_create(
        Ptr{Cchar}(pointer(bad)), Ptr{Cchar}(pointer(bn)), Ptr{Cchar}(pointer(pn)),
        pointer(pv), Cint(4), Cint(mh), Cint(0),
        Base.unsafe_convert(Ptr{Cint}, bh))
    @test rc_bad != IGC.IGC_OK

    for x in (mh, sh, ah, ch, eh, ch2, sch, ch3, th[]); IGC.igc_model_release(Cint(x)); end
end

# src/api/registry.jl
#
# A registry of everything constructible through the API, and one generic
# constructor driven by it.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY A REGISTRY AND NOT ONE ENTRY POINT PER CONSTRUCTOR
#
# There are 136 concrete structs in `src/` and 137 exported symbols.
# Writing an `igc_*` function per constructor is not a large job, it is an
# unbounded one: every new controller, estimator, stage cost, noise model
# or prediction strategy would need a matching C function, a matching
# header declaration, and a matching entry in the ccallable block — and the
# only thing keeping those three in sync would be someone remembering.
#
# The requirement is that the API keeps up with the code. "Remember to
# update the API" does not survive a year of edits; it is the same class of
# promise as "remember to update the export list", which this codebase has
# already broken (`estimator_model` was exported from one file and defined
# in another).
#
# So construction is DATA. Each type registers its name, its parameters and
# a constructor closure. The C layer gains ONE creation function and three
# introspection functions, and never changes again. Adding a controller is
# one `register_api!` call next to the controller, not a change to the ABI.
#
# ═════════════════════════════════════════════════════════════════════════
# WHAT MAKES THIS ENFORCEABLE
#
# A registry alone is still a promise — someone can add a controller and
# not register it. `test/test_api_conformance.jl` closes that: it walks the
# module for concrete subtypes of `AbstractController`, `AbstractEstimator`
# and the strategy supertypes, and FAILS if any is absent from the
# registry. Forgetting is then a red test rather than a silent capability
# gap discovered by a user in another language.
#
# ═════════════════════════════════════════════════════════════════════════
# SCALARS ONLY, DELIBERATELY
#
# A registered parameter is a `Float64`, an `Int`, a `Bool` or a `Symbol`,
# because those are what cross a C boundary without an allocation contract.
# Matrix-valued parameters (`Q`, `R`, arrival weights) are NOT registered:
# they are built from a model plus a scalar scale via the same
# `scaled_covariance` every Julia caller uses, which is exposed as its own
# entry point. Passing a raw matrix across the boundary would need a
# row/column-order convention, a lifetime convention, and a validation
# story, for a gain that `scaled_covariance` already provides.

"""
    APIParam

One registered constructor parameter.

    name     :: Symbol
    kind     :: Symbol    — :float | :int | :bool | :symbol
    required :: Bool
    default  :: Any       — used when the caller omits it
    doc      :: String
"""
struct APIParam
    name::Symbol
    kind::Symbol
    required::Bool
    default::Any
    doc::String
end
APIParam(name::Symbol, kind::Symbol; required::Bool = false, default = nothing,
          doc::AbstractString = "") =
    APIParam(name, kind, required, default, String(doc))

const API_PARAM_KINDS = (:float, :int, :bool, :symbol)

"""
    APIEntry

One constructible thing.

`construct` receives `(ctx::NamedTuple, params::Dict{Symbol,Any})` and
returns the object. `ctx` carries the non-scalar dependencies — `model`,
and `sensor` for estimators — because those are HANDLES at the C boundary,
not scalars, and cannot be registered parameters. `needs` lists which
context fields the entry requires, so a missing one is a named error
rather than an `UndefKeyError` from inside a closure.
"""
struct APIEntry
    kind::Symbol
    name::String
    type::Type
    params::Vector{APIParam}
    needs::Vector{Symbol}      # required ctx fields, e.g. [:model, :sensor]
    construct::Function
    doc::String
end

"""    API_REGISTRY

Every constructible type, keyed by `(kind, name)`. Populated by
`register_api!` at module load. The C layer reads this rather than a
hardcoded table, which is what lets a new controller be added without an
ABI change.
"""
const API_REGISTRY = Dict{Tuple{Symbol,String},APIEntry}()

"""
    register_api!(kind, name, type, params, construct; needs_model, doc)

Register a constructible type. Call this next to the type's definition, so
the registration is visible to anyone editing it.
"""
function register_api!(kind::Symbol, name::AbstractString, type::Type,
                        params::Vector{APIParam}, construct::Function;
                        needs::Vector{Symbol} = [:model], doc::AbstractString = "")
    for p in params
        p.kind in API_PARAM_KINDS || throw(ArgumentError(
            "parameter :$(p.name) has kind :$(p.kind); must be one of $API_PARAM_KINDS"))
    end
    key = (kind, String(name))
    haskey(API_REGISTRY, key) && throw(ArgumentError(
        "($kind, \"$name\") is already registered to $(API_REGISTRY[key].type)"))
    API_REGISTRY[key] = APIEntry(kind, String(name), type, params, needs,
                                  construct, String(doc))
    return nothing
end

"""    api_kinds() -> Vector{Symbol}"""
api_kinds() = sort!(unique!([k[1] for k in keys(API_REGISTRY)]))

"""    api_names(kind) -> Vector{String}"""
api_names(kind::Symbol) = sort!([k[2] for k in keys(API_REGISTRY) if k[1] === kind])

"""    api_entry(kind, name) -> APIEntry"""
function api_entry(kind::Symbol, name::AbstractString)
    key = (kind, String(name))
    haskey(API_REGISTRY, key) || throw(ValidationError(:name,
        "no $kind named \"$name\"; known: $(api_names(kind))"))
    return API_REGISTRY[key]
end

"""    api_params(kind, name) -> Vector{APIParam}"""
api_params(kind::Symbol, name::AbstractString) = api_entry(kind, name).params

"""
    api_construct(kind, name, params; model = nothing)

Build a registered object from scalar parameters.

Unknown parameter names are REFUSED rather than ignored. A silently
dropped parameter is the worst failure mode for a foreign caller: the
object is constructed, nothing errors, and it quietly has the default
value — which is exactly the bug class the `LinearWeightedObjective` typo
guard exists for on the Julia side.
"""
function api_construct(kind::Symbol, name::AbstractString,
                        params::Dict{Symbol,<:Any} = Dict{Symbol,Any}();
                        ctx::NamedTuple = NamedTuple())
    e = api_entry(kind, name)
    known = Set(p.name for p in e.params)
    for k in keys(params)
        k in known || throw(ValidationError(:parameter,
            "$kind \"$name\" has no parameter :$k; it accepts $(sort(collect(known)))"))
    end
    resolved = Dict{Symbol,Any}()
    for p in e.params
        if haskey(params, p.name)
            resolved[p.name] = _coerce_param(p, params[p.name])
        elseif p.required
            throw(ValidationError(:parameter,
                "$kind \"$name\" requires parameter :$(p.name) ($(p.doc))"))
        elseif p.default !== nothing
            resolved[p.name] = p.default
        end
    end
    for need in e.needs
        haskey(ctx, need) || throw(ValidationError(need,
            "$kind \"$name\" needs `$need` in its construction context " *
            "(a handle at the C boundary); ctx supplied: $(keys(ctx))"))
    end
    return e.construct(ctx, resolved)
end

function _coerce_param(p::APIParam, v)
    p.kind === :float  && return Float64(v)
    p.kind === :int    && return Int(round(Float64(v)))
    p.kind === :bool   && return Float64(v) != 0.0
    p.kind === :symbol && return v isa Symbol ? v : Symbol(v)
    throw(ValidationError(:parameter, "unhandled parameter kind :$(p.kind)"))
end

# ─────────────────────────────────────────────────────────────────────────
# Registrations
#
# Each block lives here rather than beside its type only because the types
# are defined across many files that are included BEFORE this one. The
# conformance test is what keeps this list complete; see the header.

const _HORIZON = APIParam(:horizon, :int; required = true, doc = "prediction steps")
const _DT      = APIParam(:dt, :float; required = true, doc = "control interval, minutes")
const _TARGET  = APIParam(:target_glucose, :float; required = true,
                           doc = "setpoint in the model's glucose units")
const _UMAX    = APIParam(:u_max, :float; default = 100.0, doc = "max insulin rate, mU/min")
const _ITERS   = APIParam(:max_iters, :int; default = 100, doc = "solver iteration bound")
const _SOLVER  = APIParam(:solver, :symbol; default = :lbfgsb, doc = "lbfgsb | fminbox")
const _OBS     = APIParam(:observable, :symbol; default = :G_t, doc = "tracked observable")

function _register_builtin_api!()
    empty!(API_REGISTRY)

    # ── models ──
    for (nm, ctor) in (("hovorka", baked_hovorka), ("bergman", baked_bergman),
                       ("uva_padova", baked_uva_padova))
        register_api!(:model, nm, BakedModel,
            [APIParam(:BW, :float; default = 70.0, doc = "body weight, kg")],
            (_, p) -> ctor(NamedTuple(p)); needs = Symbol[],
            doc = "baked $nm plant model")
    end

    # ── controllers ──
    register_api!(:controller, "nmpc", NMPCController,
        [_HORIZON, _DT, _TARGET, _UMAX, _ITERS, _SOLVER, _OBS],
        (c, p) -> NMPCController(c.model, p[:horizon], p[:dt], p[:target_glucose];
                                  stage_cost = _ctx_stage_cost(c),
                                  u_max = p[:u_max], max_iters = p[:max_iters],
                                  solver = p[:solver], observable = p[:observable]),
        doc = "nonlinear MPC, single shooting")

    register_api!(:controller, "lqr", LQRController,
        [APIParam(:q_cost, :float; default = 1.0, doc = "state weight Q_cost"),
         APIParam(:r_cost, :float; default = 0.01, doc = "input weight R_cost"),
         _DT, _TARGET, _UMAX, _OBS],
        (c, p) -> LQRController(c.model, p[:dt], p[:target_glucose];
                                Q_cost = p[:q_cost], R_cost = p[:r_cost],
                                u_max = p[:u_max], observable = p[:observable]),
        doc = "discrete LQR on linearized model")

    register_api!(:controller, "zone_mpc", ZoneMPCController,
        [_HORIZON, _DT, APIParam(:g_min, :float; default = 3.9, doc = "zone lower bound"),
         APIParam(:g_max, :float; default = 10.0, doc = "zone upper bound"),
         APIParam(:q_zone, :float; default = 1.79, doc = "zone penalty weight"),
         APIParam(:r_cost, :float; default = 0.00246), _UMAX, _ITERS, _SOLVER, _OBS],
        (c, p) -> ZoneMPCController(c.model, p[:horizon], p[:dt], p[:g_min], p[:g_max];
                                    Q_zone = p[:q_zone], R = p[:r_cost],
                                    u_max = p[:u_max], max_iters = p[:max_iters],
                                    solver = p[:solver], observable = p[:observable]),
        doc = "zone MPC — zero cost inside [g_min,g_max], quadratic outside")

    register_api!(:controller, "apid", APIDController,
        [APIParam(:Kp, :float; required = true), APIParam(:Ki, :float; required = true),
         APIParam(:Kd, :float; required = true), _TARGET, _DT,
         APIParam(:adapt_rate, :float; default = 0.0), _UMAX],
        (c, p) -> APIDController(c.model, p[:Kp], p[:Ki], p[:Kd], p[:target_glucose],
                                  p[:dt]; adapt_rate = p[:adapt_rate], u_max = p[:u_max]),
        doc = "adaptive PID")

    register_api!(:controller, "tube_mpc", TubeMPCController,
        [_HORIZON, _DT, _TARGET, _UMAX, _ITERS, _SOLVER, _OBS,
         APIParam(:g_min, :float; default = 3.9), APIParam(:g_max, :float; default = 10.0),
         APIParam(:margin, :float; default = 0.5),
         APIParam(:constraint_weight, :float; default = 100.0)],
        (c, p) -> TubeMPCController(c.model, p[:horizon], p[:dt], p[:target_glucose];
                                     stage_cost = _ctx_stage_cost(c),
                                     u_max = p[:u_max], max_iters = p[:max_iters],
                                     solver = p[:solver], observable = p[:observable],
                                     g_min = p[:g_min], g_max = p[:g_max],
                                     margin = p[:margin],
                                     constraint_weight = p[:constraint_weight]),
        doc = "tube MPC via constraint tightening")

    register_api!(:controller, "mpc", MPCController,
        [_HORIZON, _DT, _TARGET, _UMAX, _ITERS, _SOLVER, _OBS,
         APIParam(:n_scenarios, :int; default = 0,
                  doc = "0 = nominal prediction; >0 = scenario prediction"),
         APIParam(:band_min, :float; default = 0.0,
                  doc = "0 = no path cost; else tightened-band lower bound"),
         APIParam(:band_max, :float; default = 0.0, doc = "tightened-band upper bound"),
         APIParam(:band_margin, :float; default = 0.0),
         APIParam(:band_weight, :float; default = 100.0)],
        (c, p) -> MPCController(c.model, p[:horizon], p[:dt], p[:target_glucose];
            stage_cost = _ctx_stage_cost(c, p[:target_glucose]),
            terminal_cost = get(c, :terminal_cost, NoTerminal()),
            u_max = p[:u_max], max_iters = p[:max_iters], solver = p[:solver],
            observable = p[:observable],
            prediction = p[:n_scenarios] > 0 ?
                ScenarioPrediction(p[:n_scenarios],
                                    (rng, t, d) -> d .* (1 .+ 0.1 .* randn(rng, length(d)))) :
                NominalPrediction(),
            path_cost = p[:band_max] > p[:band_min] ?
                TightenedBand(p[:band_min], p[:band_max];
                               margin = p[:band_margin], weight = p[:band_weight]) :
                NoPathCost()),
        doc = "composable MPC: prediction x path cost")

    # ── the clinical baseline ──
    #
    # Registered because a baseline nobody can construct from MATLAB is not
    # a baseline. `announcements` is NOT a registered parameter: an
    # announcement schedule is a vector of (time, carbs) pairs, which is
    # not a scalar and would need the same array-marshalling contract that
    # Q and R deliberately avoid. A foreign caller gets the unannounced
    # case; the announced case is Julia-side until composite arrays cross.
    register_api!(:controller, "basal_bolus", BasalBolusController,
        [APIParam(:basal_rate, :float; required = true,
                  doc = "constant basal, in the model's insulin-channel units"),
         APIParam(:carb_ratio, :float; required = true,
                  doc = "grams of carbohydrate per INTERNATIONAL UNIT"),
         APIParam(:correction_factor, :float; required = true,
                  doc = "glucose drop per international unit, model's glucose units"),
         APIParam(:target_glucose, :float; required = true),
         APIParam(:units_per_U, :float; default = 1000.0,
                  doc = "channel units per international unit; 1000 for mU/min"),
         APIParam(:iob_model, :symbol; default = :linear,
                  doc = "linear | exponential | biexponential"),
         APIParam(:iob_duration, :float; default = 240.0,
                  doc = "minutes; DIA for linear, tau for exponential"),
         APIParam(:u_max, :float; default = 100.0,
                  doc = "pump maximum delivery RATE; note a bolus over one " *
                        "tick is a large rate and the default clips it")],
        (c, p) -> BasalBolusController(c.model;
            basal_rate = p[:basal_rate], carb_ratio = p[:carb_ratio],
            correction_factor = p[:correction_factor],
            target_glucose = p[:target_glucose],
            units_per_U = p[:units_per_U], u_max = p[:u_max],
            iob_model = p[:iob_model] === :linear ? LinearIOB(p[:iob_duration]) :
                        p[:iob_model] === :exponential ? ExponentialIOB(p[:iob_duration]) :
                        p[:iob_model] === :biexponential ? BiexponentialIOB() :
                        throw(ValidationError(:iob_model,
                            "iob_model must be :linear, :exponential or " *
                            ":biexponential, got :$(p[:iob_model])"))),
        doc = "standard-of-care basal + announced-meal bolus with IOB")

    # ── run-to-run, the outer loop over BasalBolusController ──
    #
    # `run_to_run` IS DELIBERATELY UNREGISTERED. `RunToRunController` refuses
    # construction for now (see control/run_to_run.jl): it stayed flat under
    # tuning on all three design models even after both of its scenario
    # defects were corrected, so a tuned gain from it is uninterpretable.
    #
    # UNREGISTERED RATHER THAN REGISTERED-AND-THROWING. An entry that cannot
    # construct is exactly what the conformance suite's "every registered
    # entry actually constructs" test exists to prevent — it appears in
    # introspection and fails only when a foreign caller reaches it. The
    # type is listed in that test's EXEMPT table with the same reason.
    # Restore this entry when the refusal is lifted; it took basal_gain,
    # ratio_gain, max_relative_change, period and postmeal_window, with the
    # inner controller as a `ctx:inner` handle.

    # ── design/plant bridging ──
    #
    # Both take the DESIGN model as `model` and the thing they wrap as
    # `inner`, plus the PLANT as its own handle. The bridge itself is
    # constructed here rather than registered separately: it carries no
    # scalar parameters of its own, only the two models, so a separate
    # entry would be a handle with nothing to configure.
    register_api!(:controller, "bridged", BridgedController,
        APIParam[],
        (c, _) -> BridgedController(DesignPlantBridge(c.model, c.plant), c.inner),
        needs = [:model, :plant, :inner],
        doc = "run a design-model controller against a different plant; " *
              "maps channels and CONVERTS UNITS on every crossing")

    register_api!(:estimator, "bridged", BridgedEstimator,
        APIParam[],
        (c, _) -> BridgedEstimator(DesignPlantBridge(c.model, c.plant), c.inner),
        needs = [:model, :plant, :inner],
        doc = "run a design-model estimator against a different plant")

    # ── offset-free wrapper ──
    #
    # REACHABLE ONLY BECAUSE `ctx:<field>` EXISTS. This controller takes
    # another CONTROLLER as an argument, which is exactly the composite
    # construction the registry could not express before context handles;
    # it is the first entry to use one for something other than a model or
    # a sensor. `DualController` is the remaining case and needs a waveform
    # library too, so it stays exempt for now.
    register_api!(:controller, "offset_free", OffsetFreeController,
        [APIParam(:Ld, :float; default = 0.2,
                  doc = "integrating-disturbance gain, one per sensed " *
                        "channel (nd = p, RMD Lemma 1.10); no defensible " *
                        "default — 0.2 is a starting point")],
        (c, p) -> OffsetFreeController(c.inner, c.model, c.sensor; Ld = p[:Ld]),
        needs = [:model, :sensor, :inner],
        doc = "integrating output disturbance for offset-free tracking; " *
              "see its docstring for the measured limitation")

    # ── stage costs ──
    #
    # HOW A STAGE COST REACHES A CONTROLLER. Registering the kind makes one
    # constructible; it does not make one USABLE, because the objective is a
    # constructor argument of the controller, not a parameter of it. So the
    # cost travels in the construction CONTEXT, alongside `model` — the same
    # channel `sensor` already uses for estimators.
    #
    # It is optional context, not a `needs` entry: `needs` is enforced as
    # required, and every controller must stay constructible without naming
    # an objective. Absent a supplied cost the controller keeps its own
    # default, so this is additive and no existing caller changes behaviour.
    #
    # `MPCController` takes `stage_cost::AbstractStageCost` (no `nothing`
    # branch) and so needs the default materialised here; the others accept
    # `nothing` and build their own, which is why the two-argument form
    # exists.
    #
    # A CONTROLLER'S OBJECTIVE was not reachable through the API at all:
    # every registered controller hardcoded `QuadraticTracking`, so a
    # foreign caller could tune horizons and bounds but not what the
    # controller was actually trying to achieve. Registered as its own kind
    # rather than as controller parameters because the three costs take
    # different parameters, and flattening them into one controller entry
    # would mean a parameter list where most entries are meaningless for
    # most choices.
    register_api!(:stage_cost, "quadratic", QuadraticTracking,
        [APIParam(:target, :float; required = true, doc = "setpoint, model's units"),
         APIParam(:Q_cost, :float; default = 1.0, doc = "tracking weight"),
         APIParam(:R_cost, :float; default = 0.01, doc = "input weight")],
        (_, p) -> QuadraticTracking(p[:target]; Q_cost = p[:Q_cost], R_cost = p[:R_cost]);
        needs = Symbol[], doc = "symmetric quadratic tracking cost")

    register_api!(:stage_cost, "asymmetric", AsymmetricQuadratic,
        [APIParam(:target, :float; required = true),
         APIParam(:Q_hypo, :float; default = 10.0,
                  doc = "weight BELOW target; higher than Q_hyper because " *
                        "hypoglycemia is the more dangerous excursion"),
         APIParam(:Q_hyper, :float; default = 1.0, doc = "weight above target"),
         APIParam(:R_cost, :float; default = 0.01)],
        (_, p) -> AsymmetricQuadratic(p[:target]; Q_hypo = p[:Q_hypo],
                                       Q_hyper = p[:Q_hyper], R_cost = p[:R_cost]);
        needs = Symbol[], doc = "asymmetric cost penalising hypo more than hyper")

    register_api!(:stage_cost, "zone", ZoneCost,
        [APIParam(:g_low, :float; default = 3.9, doc = "lower zone edge"),
         APIParam(:g_high, :float; default = 10.0, doc = "upper zone edge"),
         APIParam(:Q_below, :float; default = 10.0, doc = "weight below the zone"),
         APIParam(:Q_above, :float; default = 1.0, doc = "weight above the zone"),
         APIParam(:R_cost, :float; default = 0.01)],
        (_, p) -> ZoneCost(p[:g_low], p[:g_high]; Q_below = p[:Q_below],
                            Q_above = p[:Q_above], R_cost = p[:R_cost]);
        needs = Symbol[], doc = "zone cost: no penalty inside [g_low, g_high]")

    # Takes NO target: the risk transform's own neutral point plays that
    # role, which is why this entry's parameter list is one item long while
    # its siblings' are four. Left unregistered when the other three went in
    # — it lives in src/control_heuristics/ rather than src/objectives/, so
    # a by-directory sweep missed it. The conformance walker found it,
    # which is the case for walking the module instead of the file tree.
    register_api!(:stage_cost, "risk_space", RiskSpaceCost,
        [APIParam(:u_weight, :float; default = 0.01, doc = "input weight")],
        (_, p) -> RiskSpaceCost(; u_weight = p[:u_weight]);
        needs = Symbol[],
        doc = "Kovatchev risk-space cost; symmetric in RISK, not in glucose")

    # ── terminal costs ──
    #
    # Registered as its own kind for the same reason stage costs are: it is
    # an OBJECTIVE ingredient, not a scalar knob, and it reaches a
    # controller through the construction context rather than through a
    # parameter. See composable_mpc.jl for why the axis exists at all.
    register_api!(:terminal_cost, "none", NoTerminal,
        APIParam[], (_, _) -> NoTerminal();
        needs = Symbol[], doc = "no terminal cost (default)")

    register_api!(:terminal_cost, "quadratic", QuadraticTerminal,
        [APIParam(:target, :float; required = true,
                  doc = "terminal setpoint, model's glucose units"),
         APIParam(:weight, :float; default = 10.0,
                  doc = "terminal weight; RMD §2.6 drops the terminal " *
                        "CONSTRAINT when this is large enough, but " *
                        "'large enough' is not quantified for a nonlinear model")],
        (_, p) -> QuadraticTerminal(p[:target], p[:weight]);
        needs = Symbol[],
        doc = "quadratic terminal cost on the controller's observable")

    # ── estimators ──
    #
    # Q and R are NOT registered parameters. They are matrices, and a matrix
    # crossing a C boundary needs a row/column-order convention and a
    # lifetime convention for no benefit here: every Julia caller builds
    # them with `scaled_covariance(model, s)`, so the API registers the
    # SCALE and builds the matrix the same way. One number instead of n^2,
    # and no convention to get wrong.
    _Q = APIParam(:q_scale, :float; default = 0.01,
                   doc = "process-noise scale; Q = scaled_covariance(model, q_scale)")
    _R = APIParam(:r_scale, :float; default = 0.01,
                   doc = "measurement-noise variance per sensed channel")
    _qr = (c, p) -> (scaled_covariance(c.model, p[:q_scale]),
                     Matrix(p[:r_scale] * LinearAlgebra.I,
                            length(sensed_names(c.sensor)), length(sensed_names(c.sensor))))

    register_api!(:estimator, "ukf", UKFConfig, [_Q, _R,
        APIParam(:alpha, :float; default = 1e-3), APIParam(:beta, :float; default = 2.0),
        APIParam(:kappa, :float; default = 0.0)],
        (c, p) -> (QR = _qr(c, p); UKFConfig(c.model, c.sensor, QR[1], QR[2];
                    α = p[:alpha], β = p[:beta], κ = p[:kappa])),
        needs = [:model, :sensor], doc = "unscented Kalman filter")

    register_api!(:estimator, "augmented_ekf", AugmentedEKFConfig, [_Q, _R,
        APIParam(:qd_scale, :float; default = 0.01,
                 doc = "disturbance walk covariance scale; Qd = qd_scale * I")],
        (c, p) -> (QR = _qr(c, p);
                   AugmentedEKFConfig(c.model, c.sensor, QR[1], QR[2];
                                      Qd = p[:qd_scale] * Matrix{Float64}(LinearAlgebra.I,
                                                           length(sensed_names(c.sensor)),
                                                           length(sensed_names(c.sensor))))),
        needs = [:model, :sensor], doc = "augmented (x,d) EKF for offset-free tracking")

    register_api!(:estimator, "ekf", EKFConfig, [_Q, _R],
        (c, p) -> (QR = _qr(c, p); EKFConfig(c.model, c.sensor, QR[1], QR[2])),
        needs = [:model, :sensor], doc = "extended Kalman filter")

    register_api!(:estimator, "particle_filter", ParticleFilterConfig,
        [_Q, _R, APIParam(:n_particles, :int; default = 200),
         APIParam(:ess_fraction, :float; default = 0.5)],
        (c, p) -> (QR = _qr(c, p);
                   ParticleFilterConfig(c.model, c.sensor, QR[1], QR[2],
                                         p[:n_particles]; ess_fraction = p[:ess_fraction])),
        needs = [:model, :sensor], doc = "bootstrap particle filter")

    register_api!(:estimator, "mhe", MHEConfig,
        [_Q, _R, APIParam(:horizon, :int; default = 10),
         APIParam(:max_iters, :int; default = 100)],
        (c, p) -> (QR = _qr(c, p); MHEConfig(c.model, c.sensor, QR[1], QR[2],
                    p[:horizon]; max_iters = p[:max_iters])),
        needs = [:model, :sensor], doc = "moving-horizon estimation")

    register_api!(:estimator, "horizon", HorizonEstimator,
        [_Q, _R, APIParam(:horizon, :int; default = 10),
         APIParam(:max_iters, :int; default = 100),
         APIParam(:full_information, :bool; default = false,
                  doc = "true = FullInformation window instead of FixedHorizon"),
         APIParam(:nonnegative, :bool; default = false,
                  doc = "constrain model-declared non-negative states"),
         # The arrival cost was the one MHE axis with no API route, so a
         # foreign caller could choose the window and the constraints but
         # not the approximation that decides whether the estimator is
         # consistent at all (RMD Assumption 4.22).
         APIParam(:arrival, :symbol; default = :fixed,
                  doc = "fixed | filtering"),
         APIParam(:p0_scale, :float; default = 0.1,
                  doc = "arrival covariance as a fraction of state scale; " *
                        "used when arrival = filtering")],
        (c, p) -> (QR = _qr(c, p);
            HorizonEstimator(c.model, c.sensor, QR[1], QR[2];
                window = p[:full_information] ? FullInformation(p[:horizon]) :
                                                 FixedHorizon(p[:horizon]),
                arrival =
                    p[:arrival] === :fixed ?
                        FixedArrival(Matrix{Float64}(LinearAlgebra.I,
                            length(state_names(c.model)), length(state_names(c.model)))) :
                    p[:arrival] === :filtering ?
                        FilteringArrival(scaled_covariance(c.model, p[:p0_scale])) :
                    throw(ValidationError(:arrival,
                        "arrival must be :fixed or :filtering, got :$(p[:arrival]). " *
                        ":smoothing is a declared stub — see SmoothingArrival.")),
                constraint = p[:nonnegative] ? NonnegativeStates() : Unconstrained(),
                max_iters = p[:max_iters])),
        needs = [:model, :sensor], doc = "composable MHE: window x arrival x constraint")
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────
# Sensors and actuators
#
# SINGLE-CHANNEL ONLY through the registry. `SensorModel` and
# `ActuatorModel` both take a VECTOR of channel configs, and a vector of
# configs is not a scalar parameter. One channel covers every scenario this
# package currently simulates — one CGM, one insulin pump — and a
# multi-channel registry entry would need composite construction, which is
# the same gap that exempts `DualController`. Stated rather than hidden:
# a foreign caller cannot yet build a two-sensor rig.

"""
    _ctx_stage_cost(ctx)          -> AbstractStageCost | nothing
    _ctx_stage_cost(ctx, target)  -> AbstractStageCost

The objective supplied through the construction context, or the fallback.
See the note above the stage-cost registrations for why this is optional
context rather than a `needs` entry.
"""
_ctx_stage_cost(ctx) = get(ctx, :stage_cost, nothing)
_ctx_stage_cost(ctx, target) =
    get(ctx, :stage_cost, QuadraticTracking(Float64(target)))

function _register_io_api!()
    register_api!(:sensor, "cgm", SensorModel,
        [APIParam(:state, :symbol; default = :G_t, doc = "sensed observable"),
         APIParam(:sample_period, :float; default = 5.0, doc = "minutes"),
         APIParam(:noise, :symbol; default = :gaussian,
                  doc = "none | gaussian | colored"),
         APIParam(:sigma, :float; default = 0.1, doc = "noise standard deviation"),
         APIParam(:correlation_time, :float; default = 15.0,
                  doc = "minutes; used only when noise = colored"),
         APIParam(:fault, :symbol; default = :none,
                  doc = "none | dropout | drift | truncate | offset"),
         APIParam(:dropout_prob, :float; default = 0.0,
                  doc = "probability a sample is lost; used when fault = dropout"),
         APIParam(:drift_rate, :float; default = 0.0,
                  doc = "calibration bias accrued per minute; used when fault = drift"),
         APIParam(:truncate_prob, :float; default = 1.0,
                  doc = "per-tick chance of being forced to zero; used when fault = truncate"),
         APIParam(:fault_offset, :float; default = 0.0,
                  doc = "constant shift in the signal's units; used when fault = offset")],
        (c, p) -> SensorModel(c.model, [StateSensorConfig(p[:state], p[:sample_period];
                    noise_model = p[:noise] === :none      ? NoNoise() :
                                  p[:noise] === :gaussian  ? GaussianNoise(p[:sigma]) :
                                  p[:noise] === :colored   ? ColoredNoise(p[:sigma], p[:correlation_time]) :
                                  throw(ValidationError(:noise,
                                      "noise must be :none, :gaussian or :colored, got :$(p[:noise])")),
                    fault_model = p[:fault] === :none    ? NoFault() :
                                  p[:fault] === :dropout ? DropoutFault(p[:dropout_prob]) :
                                  p[:fault] === :drift   ? DriftFault(p[:drift_rate]) :
                                  p[:fault] === :truncate ? TruncateFault(p[:truncate_prob]) :
                                  p[:fault] === :offset  ? OffsetFault(p[:fault_offset]) :
                                  throw(ValidationError(:fault,
                                      "fault must be :none, :dropout, :drift, " *
                                      ":truncate or :offset, got :$(p[:fault])")))]),
        doc = "single-channel sensor (CGM) with optional noise and fault models")

    register_api!(:actuator, "pump", ActuatorModel,
        [APIParam(:channel, :symbol; default = :U_i, doc = "actuated control input"),
         APIParam(:quantum, :float; default = 0.0,
                  doc = "pump delivery quantum in mU/min; 0 = ideal continuous delivery"),
         APIParam(:delivery, :symbol; default = :ideal,
                  doc = "ideal | quantized | rate_limited | transport_delay"),
         APIParam(:max_rate_change, :float; default = 0.0,
                  doc = "mU/min per minute; used when delivery = rate_limited"),
         APIParam(:delay_minutes, :float; default = 0.0,
                  doc = "command-to-delivery lag; used when delivery = transport_delay"),
         # The PHYSICAL delivery fault, distinct from the delivery model:
         # an occlusion is not a rate limit. This slot existed on
         # ChannelActuatorConfig and was unreachable from the API until now.
         APIParam(:delivery_fault, :symbol; default = :none,
                  doc = "none | truncate | offset"),
         APIParam(:delivery_fault_offset, :float; default = 0.0,
                  doc = "constant delivery shift; used when delivery_fault = offset")],
        (c, p) -> ActuatorModel(c.model, [ChannelActuatorConfig(p[:channel];
                    delivery_fault =
                        p[:delivery_fault] === :none     ? NoFault() :
                        p[:delivery_fault] === :truncate ? TruncateFault() :
                        p[:delivery_fault] === :offset   ? OffsetFault(p[:delivery_fault_offset]) :
                        throw(ValidationError(:delivery_fault,
                            "delivery_fault must be :none, :truncate or " *
                            ":offset, got :$(p[:delivery_fault])")),
                    delivery_fn =
                        # `quantum > 0` is honoured for backward compatibility with
                        # callers written before `delivery` existed; an explicit
                        # `delivery` always wins.
                        p[:delivery] === :quantized      ? QuantizedDelivery(p[:quantum]) :
                        p[:delivery] === :rate_limited   ? RateLimitedDelivery(p[:max_rate_change]) :
                        p[:delivery] === :transport_delay ? TransportDelayDelivery(p[:delay_minutes]) :
                        p[:delivery] === :ideal          ? (p[:quantum] > 0 ?
                                                             QuantizedDelivery(p[:quantum]) :
                                                             IdentityDelivery()) :
                        throw(ValidationError(:delivery,
                            "delivery must be :ideal, :quantized, :rate_limited or " *
                            ":transport_delay, got :$(p[:delivery])")))]),
        doc = "single-channel insulin pump")
    return nothing
end

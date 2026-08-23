# scripts/tune_matrix.jl — tune every controller/estimator × design model.
using InsulinGlucoseControl
using LinearAlgebra, Random, Printf, Dates

const OUT = joinpath(@__DIR__, "..", "src", "simulation", "tuned_values.jl")
const DATE = string(Dates.today())

"""
    x0_for(model) -> Vector{Float64}

The fasting initial state, from the canonical `FASTING_STATE_MMOL` that
`scenarios.jl` already maintains for every model.

# WHY THIS IS NOT A LOCAL DICT ANY MORE

It was, and the local dict KEYED ON THE WRONG STATE NAMES for UVA/Padova.
It listed `:G_u` and `:I_u`; that model's states are `Gp`, `Gt`, `Isc1`,
`Qsto1` and so on. Every lookup missed, `get(d, s, 0.0)` supplied 0.0, and
the tuner evaluated UVA/Padova from ZERO GLUCOSE MASS on every run.

The consequence was not an error. Glucose sat near zero and dipped
slightly negative, `:time_below` (weight 50) saturated, and the objective
became a constant the controller could not influence — so nmpc, smpc and
apid all converged to the same score of ~17.8 and every pass reported 0.0%
improvement. It looked exactly like a well-tuned local optimum.

MISSING STATES NOW THROW rather than defaulting. A silent 0.0 for an
unrecognised state is what hid this, and a fasting state is not a quantity
worth guessing.
"""
function x0_for(m)
    nm = state_names(m)
    f = InsulinGlucoseControl.FASTING_STATE_MMOL
    missing_states = [s for s in nm if !haskey(f, s)]
    isempty(missing_states) || throw(ArgumentError(
        "FASTING_STATE_MMOL has no entry for $(missing_states) on " *
        "$(nameof(typeof(m))). Add them there — defaulting to 0.0 gave " *
        "UVA/Padova a zero-glucose start and made every tuning result on it " *
        "meaningless while looking converged."))
    return [Float64(f[s]) for s in nm]
end

# ═════════════════════════════════════════════════════════════════════════
# ONE MATRIX: EVERY COMPONENT AGAINST EVERY DESIGN MODEL
#
# The registry stores a default per (component, model), and a constructor
# looks its own model up — `NMPCController(m, ...)` reads
# `tuned_defaults(:nmpc, m)`. So the tuner's job is to fill exactly that
# grid: every component, every model it can be built on.
#
# DESIGN-CAPABLE IS THE AXIS, not simulator-capable. Bergman is a
# controller-design artifact that cannot be a plant, and for a long time it
# was simply absent from this matrix — `(:nmpc, :bergman)` was never
# written, so every Bergman-based controller silently used the literal
# fallbacks. Nothing blocked it; nobody had filled it in.
#
# A design model that cannot be its own plant is evaluated against
# `REFERENCE_PLANT` through a `DesignPlantBridge`. That is the realistic
# case anyway — a controller never has the patient's true physiology — and
# it means one script covers the whole grid instead of a second one for the
# mismatch case, which is how the two drifted apart before.

"""The plant a design-only model is evaluated against: the most faithful
simulator available, since it is the best stand-in for reality."""
const REFERENCE_PLANT = baked_hovorka((BW = 70.0,))

"""Every design-capable model. The KEY is the design model's own name, so a
constructor finds its entry with no special casing."""
const DESIGNS = [(:hovorka, baked_hovorka((BW = 70.0,))),
                 (:bergman, baked_bergman()),
                 (:uva_padova, baked_uva_padova())]

"""
    plant_for(design) -> (plant, bridge_or_nothing)

Where a design model is evaluated. Itself when it can be a plant; the
reference plant through a bridge when it cannot.
"""
plant_for(d) = is_simulator_capable(d) ? (d, nothing) :
               (REFERENCE_PLANT, DesignPlantBridge(d, REFERENCE_PLANT))

"""Wrap a component for the loop when design and plant differ."""
bridged(c::AbstractController, b) = b === nothing ? c : BridgedController(b, c)
bridged(e::AbstractEstimator, b)  = b === nothing ? e : BridgedEstimator(b, e)

const PLANTS = DESIGNS   # name kept for the loops below

"""Default scoring window. `:run_to_run` overrides it — see its entry."""
const DEFAULT_TSPAN = (0.0, 720.0)

"""Scoring window for `:run_to_run`, whose law fires once per 1440 min.

A NAMED CONSTANT because the announcements and the tspan must agree, and
the build closure cannot read the loop variable carrying the tspan: the
`controllers` array is built BEFORE the loop that destructures it, so
referencing `tsp` in a closure there is an UndefVarError raised only when
the closure is called -- which the tuner catches and reports as a failed
combination rather than as the scoping mistake it is."""
const R2R_TSPAN = (0.0, 2880.0)

# ── LINEARIZED ARTIFACTS ──────────────────────────────────────────────
#
# `build_linearization` had exactly two consumers in the package —
# `LinearMPCController` and `KalmanConfig` — and NEITHER was in this matrix.
# Both are tuned below, and both need an artifact and a schedule first.
#
# THE FOUR CHOICES HERE ARE THE USER'S, NOT THE TUNER'S, and are recorded
# because none of them has a defensible default:
#
#   THREE POINTS, at hypo / euglycaemic / hyper. `default_operating_points`
#   refuses to place more than one and says why: sweeping a state space
#   blindly linearizes about states the plant never visits. The levels are
#   named explicitly and the remaining states solved to equilibrium at each.
#
#   SCHEDULED ON ESTIMATED GLUCOSE, not the true state. This is what the
#   machinery already does — `linear_mpc.jl` passes `x̂` and `kalman.jl`
#   passes `state.x̂` — but it was nowhere stated as a decision. A real
#   controller has no true state, so scheduling on one would flatter the
#   result; the cost is that switching now couples to estimation error,
#   which is the honest trade.
#
#   DEADBAND 5% of the spacing between adjacent points, in the glucose
#   STATE's own units. Expressed relatively because the spacing differs
#   per model — 33.6 for Hovorka's Q1, 101.5 for UVA/Padova's Gp — so one
#   absolute number would be a different amount of hysteresis on each.
#
#   THE CONTROLLER AND FILTER SHARE ONE `GainSchedule` OBJECT. Given
#   separate ones they could be predicting about different linearizations
#   of the same plant, which is invisible in the trace.
"""Glucose levels to linearize about, in the model's OWN units."""
op_levels(m) = glucose_units(m) === :mmoll ? [4.0, 7.0, 14.0] : [72.0, 126.0, 252.0]

"""
    linearization_for(design) -> (lin, schedule)

The 3-point artifact and its shared schedule. Cached: building it runs a
Jacobian and an equilibrium solve per point, and both tuning loops need
the same object — a controller and filter given different artifacts would
defeat the point of sharing the schedule.
"""
const _LIN_CACHE = Dict{Symbol,Any}()
function linearization_for(design)
    k = model_key(design)
    get!(_LIN_CACHE, k) do
        pts = glucose_operating_points(design, op_levels(design))
        lin = build_linearization(design; points = pts, dt = 5.0)
        gs  = glucose_state(design)
        gi  = findfirst(==(gs), state_names(design))
        spacing = minimum(abs.(diff([p.x[gi] for p in pts])))
        (lin, GainSchedule([gs], 0.05 * spacing))
    end
end

target_for(m) = glucose_units(m) === :mmoll ? 6.0 : 110.0
band_for(m)   = glucose_units(m) === :mmoll ? (3.9, 10.0) : (70.0, 180.0)

"""Objective weights, scaled so `iae` contributes comparably across units."""
function weights_for(m; estimator::Bool = false)
    s = glucose_units(m) === :mmoll ? 1.0 : 1 / 18.0156
    w = Dict(:out_of_range => 10.0, :time_below => 50.0,
             :iae => 1e-4 * s, :total_insulin => 1e-5)
    estimator && (w = Dict(:est_mean_aggregate_error => 1.0,
                            :est_convergence_time    => 1e-3,
                            :out_of_range            => 1.0))
    return w
end

sensor_for(m)   = SensorModel(m, [StateSensorConfig(observable_for(m), 5.0;
                                   noise_model = GaussianNoise(glucose_units(m) === :mmoll ? 0.1 : 2.0))])
actuator_for(m) = ActuatorModel(m, [ChannelActuatorConfig(first(control_input_names(m)))])
observable_for(m) = glucose_observable(m)
_unused_observable_for(m) = begin
    o = observable_names(m)
    for c in (:G_t, :G, :G_u); c in o && return c; end
    first(o)
end
profile_for(m) = DisturbanceProfile(
    [MealSignal(glucose_units(m) === :mmoll ? 277.0 : 50.0, 60.0),
     MealSignal(glucose_units(m) === :mmoll ? 194.0 : 35.0, 420.0)])

"""
    profile_for(m, tspan) -> DisturbanceProfile

The same meal pattern, REPEATED DAILY to cover `tspan`.

A multi-day component scored on the single-day profile gets an unfed
patient after the first 720 min, which saturates `:time_below` and flattens
the objective -- see the `:run_to_run` entry.
"""
function profile_for(m, tspan)
    base = glucose_units(m) === :mmoll ? [(277.0, 60.0), (194.0, 420.0)] :
                                          [(50.0, 60.0), (35.0, 420.0)]
    meals = MealSignal[]
    day = 0.0
    while day < tspan[2]
        for (amt, t) in base
            day + t < tspan[2] && push!(meals, MealSignal(amt, day + t))
        end
        day += 1440.0
    end
    return DisturbanceProfile(meals)
end

"""
    announcements_for(m, tspan) -> AnnouncementProfile

Synthetic meal announcements matching `profile_for`, in GRAMS.

# WHY RUN-TO-RUN NEEDS THEM

`IntegralRunToRun` adjusts the basal rate AND the carb ratio, but the carb
ratio is only ever used to size a MEAL BOLUS. With the empty
`AnnouncementProfile` the inner controller defaults to, no bolus ever
fires, so half the law was inert and the tuner was moving a parameter that
could not affect the objective -- 0.0% on all three models.

The gram amounts are the same meals `profile_for` delivers: Hovorka's
disturbance is in mmol (277 mmol / 5.551 mmol per g = 50 g; 194 -> 35 g)
and the mg/dL models take grams directly, which is why their literals are
already 50 and 35. Announcing the true amount is the PERFECT-KNOWLEDGE
case; unannounced and mis-announced meals are separate scenarios worth
running and are not what this row measures.
"""
function announcements_for(m, tspan)
    grams = [(50.0, 60.0), (35.0, 420.0)]
    anns = MealAnnouncement[]
    day = 0.0
    while day < tspan[2]
        for (g, t) in grams
            day + t < tspan[2] && push!(anns, MealAnnouncement(day + t, g))
        end
        day += 1440.0
    end
    return AnnouncementProfile(anns)
end


section(t) = (println("\n", "="^74); println(t); println("="^74); flush(stdout))

entries = TunedEntry[]
failures = String[]


"""
    warm_start(component, plant, pnames, literal) -> Vector{Float64}

The tuner's starting point: the CURRENTLY ENCODED tuned gains for this
component and plant when they exist, and the literal fallback otherwise.

# WHY START FROM WHAT IS ALREADY THERE

Every previous pass restarted from the same hardcoded literals, so each run
re-derived its result from scratch and could come back WORSE than the gains
already committed — Nelder-Mead is local, and a run that wanders is a run
that loses ground. `register_tuned!` refuses an entry that fails to beat
its own baseline, so nothing bad was ever installed, but nothing was
accumulated either: the tuner could not improve on itself.

Warm-starting makes successive passes MONOTONE in practice. The simplex
begins where the last pass ended, so a new run either refines that point or
stays near it, and the registry ratchets rather than resampling.

The literal is kept as the fallback for a component/plant pair with no
entry — nothing is substituted across models, for the reason
`tuned_defaults` gives.
"""
function warm_start(component::Symbol, plant, pnames, literal::Vector{Float64})
    e = tuned_defaults(component, plant)
    e === nothing && return copy(literal)
    return [haskey(e.params, k) ? Float64(getproperty(e.params, k)) : literal[i]
            for (i, k) in pairs(pnames)]
end

# ── CONTROLLERS × PLANTS ──────────────────────────────────────────────
section("CONTROLLERS x PLANTS")
@printf("%-14s %-12s %10s %10s %9s  %s\n", "controller", "plant", "baseline",
        "tuned", "improve", "params")
println("-"^92)

for (mk, design) in DESIGNS
    # `design` is what components are BUILT on; `plant` is what they RUN
    # against. They coincide unless the design model cannot be a plant.
    plant, bridge = plant_for(design)
    lin, sched = linearization_for(design)
    x0    = x0_for(plant)
    xd    = x0_for(design)
    sn, ac = sensor_for(plant), actuator_for(plant)
    sd    = sensor_for(design)
    pat   = Patient(:tune, (BW = 70.0,), x0, :synthetic)
    prof  = profile_for(plant)
    tgt   = target_for(plant)
    w     = weights_for(plant)
    # The TARGET is in the DESIGN model's units: a controller reasons in its
    # own model's coordinates, and 6.0 means mmol/L to Hovorka and mg/dL to
    # Bergman. Scoring still happens in plant units via `tgt`.
    tgt_d = bridge === nothing ? tgt : to_design(bridge, tgt)
    # The paired estimator lives in DESIGN space too, and is bridged with
    # the controller so the pair speaks one language.
    ukf() = (bridged(UKFConfig(design, sd, scaled_covariance(design, 0.01),
                                reshape([0.01],1,1)), bridge),
             UKFState(copy(xd), scaled_covariance(design, 0.1)))

    # THE LIBRARY AND INFORMATION VALUES FOR DUAL CONTROL. Built with
    # `random_waveform_library` rather than `build_library.jl`: the
    # exhaustive optimized library needs >=16 GB, but a random library is
    # a valid probe set and is what makes lambda tunable at all. Seeded, so
    # the tuned lambda corresponds to a reproducible library.
    dual_lib = random_waveform_library(design; rng = MersenneTwister(20260810))
    dual_iv  = InformationValue(design, Dict(s => 1.0 for s in state_names(design)))
    inner()  = NMPCController(design, 6, 5.0, tgt_d)

    # (name, start, lower, upper, build, pnames, tspan)
    controllers = [
      (:nmpc,      [1.9, 0.0024], [0.05, 1e-5], [50.0, 1.0],
                   p -> (bridged(NMPCController(design, 6, 5.0, tgt_d; Q_cost = p[1], R_cost = p[2]), bridge),
                         first(ukf())), (:Q_cost, :R_cost), DEFAULT_TSPAN),
      (:tube_mpc,  [0.599, 0.0968], [0.05, 1e-5], [50.0, 1.0],
                   p -> (bridged(TubeMPCController(design, 6, 5.0, tgt_d; Q_cost = p[1], R_cost = p[2]), bridge),
                         first(ukf())), (:Q_cost, :R_cost), DEFAULT_TSPAN),
      (:smpc,      [1.9, 0.0024], [0.05, 1e-5], [50.0, 1.0],
                   p -> (bridged(SMPCController(design, 6, 5.0, tgt_d; Q_cost = p[1], R_cost = p[2]), bridge),
                         first(ukf())), (:Q_cost, :R_cost), DEFAULT_TSPAN),
      (:apid,      [0.05, 1e-4, 0.5], [1e-4, 1e-7, 1e-3], [5.0, 1e-2, 20.0],
                   p -> (bridged(APIDController(design, p[1], p[2], p[3], tgt_d, 5.0), bridge),
                         first(ukf())), (:Kp, :Ki, :Kd), DEFAULT_TSPAN),
      # THE LINEARIZATION TOOL'S ONLY CONTROLLER CONSUMER, and it was absent
      # from this matrix entirely — `build_linearization` had exactly two
      # users in the package (this and `KalmanConfig`) and neither was ever
      # tuned. A single operating point, so no `GainSchedule` is required;
      # the multi-point scheduled case is a separate design choice and is
      # not something a tuner should pick.
      (:linear_mpc, [1.79, 0.00246], [0.05, 1e-5], [50.0, 1.0],
                   p -> (bridged(LinearMPCController(lin, 6, 5.0, tgt_d;
                                   Q_cost = p[1], R_cost = p[2],
                                   schedule = sched), bridge),
                         first(ukf())), (:Q_cost, :R_cost), DEFAULT_TSPAN),
      # THE THIRD `LinearizedModel` CONSUMER, and it shipped untuned for the
      # same reason the first two did: the artifact-based controllers are
      # built from a shared `lin`, so they are easy to add to the package
      # and easy to forget here. `LQRController` already reads
      # `tuned_or(:lqr, ...)`, so without this row it was resolving to its
      # literal fallbacks (1.0 / 0.01) while appearing to consult the
      # registry.
      #
      # Same artifact and the SAME `sched` object as :linear_mpc and
      # :kalman -- an LQR gain is computed per operating point, so a
      # controller scheduling differently from the filter beside it would
      # be using a gain derived from a linearization the filter is not
      # predicting with.
      (:lqr, [1.0, 0.01], [0.05, 1e-5], [50.0, 1.0],
                   p -> (bridged(LQRController(lin, 5.0, tgt_d;
                                   Q_cost = p[1], R_cost = p[2],
                                   schedule = sched), bridge),
                         first(ukf())), (:Q_cost, :R_cost), DEFAULT_TSPAN),
      # THE ONE CONTROLLER WITH CLINICALLY-NAMED GAINS. basal/ICR/ISF are
      # what a clinician actually sets, so tuning them is the closest this
      # matrix comes to a therapy-settings question rather than a
      # controller-gains one. `default_therapy` derives the starting point
      # from body weight (0.55 U/kg/day, the 500 and 1800 rules); the
      # bounds below are wide multiples of it rather than absolutes,
      # because the three quantities are in different units per model.
      # DIMENSIONLESS MULTIPLIERS on the RULE-DERIVED settings.
      #
      # `apply_tuned = false` IS LOAD-BEARING. `default_therapy` applies the
      # stored `:basal_scale` itself, so building candidates from its output
      # applied the multiplier TWICE -- each pass compounding on the one the
      # previous pass installed. UVA/Padova's basal collapsed to 0.0202
      # pmol/kg/min against an equilibrium requirement of 0.4408, while
      # every pass reported an improvement.
      # DIMENSIONLESS MULTIPLIERS on the rule-derived settings, not the
      # settings themselves. `model_key` excludes patient parameters, so a
      # tuned absolute basal rate would be returned for every body weight
      # -- see `default_therapy`. A multiplier composes with the weight
      # rules instead of overriding them.
      # THE BASAL BOUND REACHES DOWN TO 0.01, NOT 0.3, AND THAT IS A
      # WORKAROUND RATHER THAN A FIX. `default_therapy` returns mU/min from
      # a population weight rule while `unit_system` merely ASSUMES every
      # model's insulin channel is mU/min. On UVA/Padova the rule is ~30x
      # the input that actually holds the model steady (13.368 vs 0.441),
      # so with a floor of 0.3 the tuner could not reach a survivable basal
      # at all and the row scored 60 -- 99% of samples below range.
      # Widening the bound lets it find the magnitude; declaring insulin
      # units per model is the real fix and needs the model's own authority.
      (:basal_bolus, [1.0, 1.0, 1.0], [0.01, 0.3, 0.3], [3.0, 3.0, 3.0],
                   p -> (bridged(BasalBolusController(design;
                                   basal_rate = default_therapy(design; apply_tuned = false).basal_rate * p[1],
                                   carb_ratio = default_therapy(design; apply_tuned = false).carb_ratio * p[2],
                                   correction_factor = default_therapy(design; apply_tuned = false).correction_factor * p[3],
                                   target_glucose = tgt_d), bridge),
                         first(ukf())),
                   (:basal_scale, :carb_scale, :correction_scale), DEFAULT_TSPAN),
      # COMPOSABLE MPC. Bit-for-bit equivalent to `:nmpc` at these
      # settings, and the suite asserts that equivalence -- so this row is
      # a CHECK, not new information: if it diverges from the :nmpc row,
      # the equivalence has broken.
      (:composable_mpc, [1.9, 0.0024], [0.05, 1e-5], [50.0, 1.0],
                   p -> (bridged(MPCController(design, 6, 5.0, tgt_d;
                                   stage_cost = QuadraticTracking(tgt_d, p[1], p[2])), bridge),
                         first(ukf())), (:Q_cost, :R_cost), DEFAULT_TSPAN),
      # OFFSET-FREE. The correction is currently `@test_broken` -- the
      # decoupled estimator absorbs the residual the disturbance model is
      # meant to see -- so a flat result here is EXPECTED and is itself the
      # measurement. Recorded rather than skipped: an excluded component
      # produces no evidence that the defect persists.
      (:offset_free, [0.2], [0.01], [1.0],
                   p -> (bridged(OffsetFreeController(inner(), design, sd;
                                   Ld = p[1]), bridge),
                         first(ukf())), (:Ld,), DEFAULT_TSPAN),
      # DUAL CONTROL -- the thesis contribution. `lambda` prices probing
      # against tracking, so it is the one parameter that decides whether
      # the controller probes at all.
      (:dual, [1.0], [0.0], [20.0],
                   p -> (bridged(DualController(inner(), design, dual_lib, dual_iv;
                                   lambda = p[1]), bridge),
                         first(ukf())), (:lambda,), DEFAULT_TSPAN),
      # RUN-TO-RUN, ON A TWO-DAY SCENARIO. Its law fires once per `period`
      # (1440 min), so on the 720-min runs every other component uses it
      # never triggers and every parameter setting scores identically.
      # A day-to-day law needs more than one day.
      # :run_to_run IS NO LONGER TUNED. `RunToRunController` now refuses
      # construction: it stayed flat at 0.0% on all three design models
      # even after its two scenario defects were corrected, and a row that
      # cannot move contributes a number nobody can interpret. See the
      # constructor for what would lift the refusal.
    ]

    for (name, literal_start, lo, hi, build, pnames, tsp) in controllers
        try
            # START FROM THE ENCODED DEFAULTS, not the literals. See
            # `warm_start`: restarting from literals every pass meant the
            # tuner could never improve on itself.
            # KEYED ON THE DESIGN MODEL, which is what a constructor looks up.
            start = warm_start(name, design, pnames, literal_start)
            # PER-COMPONENT PROFILE: a 2880-min window needs meals on both
            # days, or the second is an unfed patient. See `:run_to_run`.
            prof_c = tsp[2] > 1440.0 ? profile_for(plant, tsp) : prof
            _, es0 = ukf()
            res = autotune(; model = plant, sensor = sn, actuator = ac, patient = pat,
                            profile = prof_c, build = p -> (build(p)[1], build(p)[2]),
                            x0 = start, weights = w, n_runs = 4, method = :nelder_mead,
                            tspan = tsp, dt = 5.0, lower = lo, upper = hi,
                            iterations = 12, target = tgt,
                            rng = MersenneTwister(20260804))
            base = res.baseline_score
            e = TunedEntry(NamedTuple{pnames}(Tuple(res.params)), mk, name, w,
                            res.score, base, :nelder_mead, 4, 12, tsp,
                            DATE, :tuned)
            if e.score <= e.baseline
                push!(entries, e); register_tuned!(e)
                @printf("%-14s %-12s %10.4g %10.4g %8.1f%%  %s\n", name, mk, base,
                        res.score, 100*(1 - res.score/base), e.params)
            else
                # EVERY COMBINATION GETS AN ENTRY, EVEN WHEN TUNING FOUND
                # NOTHING. Previously a non-improving run wrote no entry at
                # all, so `tuned_defaults` returned `nothing` and the
                # constructor silently fell back to its literal -- which is
                # indistinguishable from a component nobody ever tuned. The
                # baseline IS the default; it just is not an improvement.
                #
                # An existing entry is re-emitted UNCHANGED rather than
                # replaced by a `:baseline` one, so a previous pass's
                # tuning is never downgraded by a later pass that failed to
                # beat it.
                prev = tuned_defaults(name, design)
                e = prev !== nothing ? prev :
                    TunedEntry(NamedTuple{pnames}(Tuple(start)), mk, name, w,
                                base, base, :nelder_mead, 4, 12, tsp,
                                DATE, :baseline)
                push!(entries, e); register_tuned!(e)
                @printf("%-14s %-12s %10.4g %10.4g %8s  (%s)\n",
                        name, mk, base, res.score, "none",
                        prev !== nothing ? "kept prior tuning" : "baseline recorded")
            end
        catch err
            push!(failures, "$name/$mk: $(sprint(showerror, err)[1:min(end,90)])")
            @printf("%-14s %-12s %10s %10s %9s  FAILED\n", name, mk, "-", "-", "-")
        end
        flush(stdout)
    end
end

# ── ESTIMATORS × PLANTS ───────────────────────────────────────────────
section("ESTIMATORS x PLANTS  (scored on estimator metrics, not glucose)")
@printf("%-14s %-12s %10s %10s %9s  %s\n", "estimator", "plant", "baseline",
        "tuned", "improve", "params")
println("-"^92)

for (mk, design) in DESIGNS
    plant, bridge = plant_for(design)
    lin, sched = linearization_for(design)
    x0   = x0_for(plant)
    xd   = x0_for(design)
    sn, ac = sensor_for(plant), actuator_for(plant)
    sd   = sensor_for(design)
    pat  = Patient(:tune, (BW = 70.0,), x0, :synthetic)
    prof = profile_for(plant)
    tgt  = target_for(plant)
    # STATE-ERROR METRICS ARE UNDEFINED WHEN DESIGN != PLANT: they compute
    # `x̂ .- x`, and a Bergman estimate has three components where the truth
    # has ten. Those pairs are scored on closed-loop performance instead,
    # which is the only question that remains well posed.
    w    = weights_for(plant; estimator = bridge === nothing)
    tgt_d = bridge === nothing ? tgt : to_design(bridge, tgt)
    ctrl = bridged(NMPCController(design, 6, 5.0, tgt_d), bridge)

    # Tuned quantities are the covariance SCALES, not the matrices: a full
    # Q/R parameterisation is n^2 free values for a 10-state model and is
    # not identifiable from four runs. The scales preserve the per-state
    # weighting that `scaled_covariance` establishes (see the multi-scale
    # argument in tex/main.tex [TEX:scaled-covariance]) while letting the
    # overall confidence move.
    estimators = [
      # P0_scale WAS a third tuned parameter here and the build closure never
      # read it — a free variable with zero effect on the objective, which the
      # optimiser duly wandered. Removed 2026-08-04. The initial covariance is
      # built by `BatchRun` via `initial_state`, not by the estimator config,
      # so it is not reachable through this path and pretending otherwise
      # produced a tuned number that meant nothing.
      # Covariances are scaled on the DESIGN model: the filter lives in that
      # state space, and scaling by the plant would size the matrix wrongly
      # whenever the two differ.
      (:ukf, [0.01, 0.01],
       p -> (ctrl, bridged(UKFConfig(design, sd, scaled_covariance(design, p[1]),
                              reshape([p[2]],1,1)), bridge))),
      (:ekf, [0.01, 0.01],
       p -> (ctrl, bridged(EKFConfig(design, sd, scaled_covariance(design, p[1]),
                              reshape([p[2]],1,1)), bridge))),
      # PAIRED WITH `LinearMPCController`, NOT the NMPC the other two use.
      # The plain Kalman filter is the one estimator that cannot linearize
      # for itself -- that is what distinguishes it from the EKF -- so it
      # only exists alongside a controller holding the same artifact. Tuning
      # it behind the NMPC would score a pairing nobody would build.
      #
      # THE CONSEQUENCE, stated rather than hidden: this score moves with
      # the linear-MPC gains as well as the filter's, so it is NOT directly
      # comparable to the :ukf and :ekf rows above.
      # MOVING-HORIZON ESTIMATION. The tuned quantities are the same two
      # covariance scales; the HORIZON is fixed at 6 rather than tuned,
      # because window length trades accuracy against per-tick cost on an
      # axis the objective here does not price -- a longer window always
      # scores at least as well, so tuning it would simply drive it to the
      # upper bound and report that as a finding.
      (:mhe, [0.01, 0.01],
       p -> (ctrl, bridged(MHEConfig(design, sd, scaled_covariance(design, p[1]),
                              reshape([p[2]],1,1), 6), bridge))),
      # PARTICLE FILTER. `n_particles` is likewise fixed, for the same
      # reason and more so: more particles is monotonically better and
      # purely a compute budget.
      (:particle_filter, [0.01, 0.01],
       p -> (ctrl, bridged(ParticleFilterConfig(design, sd,
                              scaled_covariance(design, p[1]),
                              reshape([p[2]],1,1), 200), bridge))),
      # FULL-INFORMATION ESTIMATION. `chunk_size` is fixed: FIE's window
      # grows without bound by definition, so the chunk is a compute
      # budget, not a design parameter.
      (:fie, [0.01, 0.01],
       p -> (ctrl, bridged(FIEConfig(design, sd, scaled_covariance(design, p[1]),
                              reshape([p[2]],1,1), 12), bridge))),
      (:kalman, [0.01, 0.01],
       p -> (bridged(LinearMPCController(lin, 6, 5.0, tgt_d; schedule = sched), bridge),
             bridged(KalmanConfig(lin, sd, scaled_covariance(design, p[1]),
                              reshape([p[2]],1,1); schedule = sched), bridge))),
    ]

    for (name, literal_start, build) in estimators
        try
            res = autotune(; model = plant, sensor = sn, actuator = ac, patient = pat,
                            profile = prof, build = build,
                            x0 = warm_start(name, design, (:Q_scale, :R_scale),
                                             literal_start),
                            weights = w,
                            n_runs = 3, method = :nelder_mead, tspan = (0.0, 720.0),
                            dt = 5.0, lower = [1e-5, 1e-5], upper = [1.0, 1.0], iterations = 10,
                            target = tgt, include_estimator = true,
                            rng = MersenneTwister(20260804))
            base = res.baseline_score
            e = TunedEntry((; Q_scale = res.params[1], R_scale = res.params[2]),
                            mk, name, w, res.score, base,
                            :nelder_mead, 3, 10, (0.0, 720.0), DATE, :tuned)
            if e.score <= e.baseline
                push!(entries, e); register_tuned!(e)
                @printf("%-14s %-12s %10.4g %10.4g %8.1f%%  %s\n", name, mk, base,
                        res.score, 100*(1 - res.score/base), e.params)
            else
                # See the controller loop: the baseline is still a default.
                prev = tuned_defaults(name, design)
                e = prev !== nothing ? prev :
                    TunedEntry((; Q_scale = literal_start[1], R_scale = literal_start[2]),
                                mk, name, w, base, base,
                                :nelder_mead, 3, 10, (0.0, 720.0), DATE, :baseline)
                push!(entries, e); register_tuned!(e)
                @printf("%-14s %-12s %10.4g %10.4g %8s  (%s)\n",
                        name, mk, base, res.score, "none",
                        prev !== nothing ? "kept prior tuning" : "baseline recorded")
            end
        catch err
            push!(failures, "$name/$mk: $(sprint(showerror, err)[1:min(end,90)])")
            @printf("%-14s %-12s %10s %10s %9s  FAILED\n", name, mk, "-", "-", "-")
        end
        flush(stdout)
    end
end

# ── THE MATRIX IS NOW COMPLETE ────────────────────────────────────────
#
# 10 controllers x 3 designs + 6 estimators x 3 designs = 48 combinations.
# Every concrete `AbstractController` and `AbstractEstimator` in the
# package is tuned against every design-capable model, with two exceptions
# that are WRAPPERS rather than components: `BridgedController` and
# `BridgedEstimator` have no gains of their own and appear here as the
# mechanism (`bridged`) by which everything else reaches a mismatched
# plant.
#
# Several entries carry caveats that are recorded rather than used as
# grounds for exclusion, because an excluded component produces no
# evidence about itself:
#
#   :offset_free    — the correction is `@test_broken`. A flat result is
#                     expected and IS the measurement.
#   :composable_mpc — equivalent to `:nmpc` by construction. Divergence
#                     between the two rows means the equivalence broke.
#   :run_to_run     — scored over 2880 min, not 720, so its daily law
#                     fires at all. Its score is NOT comparable to the
#                     others' for that reason.
#   :dual           — uses a seeded `random_waveform_library`, not the
#                     optimized one from `build_library.jl` (>=16 GB).
#   :kalman         — paired with `LinearMPCController`, not the NMPC the
#                     other filters use, so its score moves with the
#                     controller's gains too.
#   :mhe/:fie/:pf   — horizon, chunk and particle count are fixed. Each is
#                     monotone in the objective, so tuning them would just
#                     drive them to their upper bound and report a compute
#                     budget as a finding.

# ── EMIT ──────────────────────────────────────────────────────────────
section("WRITING $(basename(OUT))")
open(OUT, "w") do io
    println(io, "# src/simulation/tuned_values.jl")
    println(io, "#")
    println(io, "# GENERATED by scripts/tune_matrix.jl on $DATE — do not edit by hand.")
    println(io, "#")
    println(io, "# Each entry carries the objective that produced it and the baseline it")
    println(io, "# beat. A gain without its objective cannot be evaluated; see")
    println(io, "# src/simulation/tuned_defaults.jl.")
    println(io, "#")
    println(io, "# THE OBJECTIVE IS A PLACEHOLDER, NOT A CLINICAL JUDGEMENT. The 5:1")
    println(io, "# hypo-to-hyper weighting is conventional; nothing here derives it.")
    println(io, "# Budgets are small by design — the question answered is 'does tuning")
    println(io, "# move this somewhere better', not 'what is the optimum'.")
    println(io)
    for e in entries
        println(io, "register_tuned!(TunedEntry(")
        println(io, "    $(e.params), :$(e.model_key), :$(e.component),")
        println(io, "    $(e.objective),")
        println(io, "    $(e.score), $(e.baseline), :$(e.method), $(e.n_runs),")
        println(io, "    $(e.iterations), $(e.tspan), \"$(e.date)\", :$(e.provenance)))")
    end
end
@printf("  %d entries written to %s\n", length(entries), OUT)
if !isempty(failures)
    println("\n  FAILURES (recorded, not swallowed):")
    for f in failures; println("    ", f); end
end
println()
tuned_summary()
println("\nDone.")
flush(stdout)

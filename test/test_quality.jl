# test/test_quality.jl — static quality (Aqua.jl hygiene, JET.jl type checks).
# JET gated behind IGC_JET=1 -- see the gate at the JET testset below.
#
#     IGC_JET=1 julia --project=. -e 'using Pkg; Pkg.test(; julia_args = ["--heap-size-hint=1200M"])'
#
# Aqua is cheap and always runs.

using Test
using InsulinGlucoseControl
using Aqua

@testset "Aqua — package hygiene" begin

    @testset "no undefined exports" begin
        # THE ONE THAT MATTERS MOST HERE. A symbol in the export list with
        # no definition behind it loads silently and fails at the call site.
        Aqua.test_undefined_exports(InsulinGlucoseControl)
    end

    @testset "no method ambiguities within this package" begin
        # Scoped to this package. Unscoped, this reports ambiguities between
        # ModelingToolkit/Symbolics/SciMLBase that are not ours to fix and
        # would make the check permanently red and therefore ignored.
        Aqua.test_ambiguities(InsulinGlucoseControl)
    end

    @testset "no unbound type parameters" begin
        Aqua.test_unbound_args(InsulinGlucoseControl)
    end

    @testset "Project.toml is well-formed" begin
        Aqua.test_project_extras(InsulinGlucoseControl)   # [extras] matches [targets]
        Aqua.test_deps_compat(InsulinGlucoseControl)      # every dep has a [compat]
    end

    @testset "no type piracy" begin
        # Extending a foreign function on foreign types changes behavior for
        # unrelated code that merely loads this package. `component_model`
        # and `controller_observable` have `::Any`-ish fallbacks, which is
        # the pattern most likely to trip this.
        Aqua.test_piracies(InsulinGlucoseControl)
    end

    # Aqua.test_persistent_tasks absent: it OOM-killed the development machine.
    #
    # The check would pass trivially in any case: this package has NO
    # `__init__` and spawns nothing at load time. The registry is populated
    # at module scope precisely so that nothing runs on load. Re-enable it
    # on CI hardware, not here.

    @testset "exported names are documented" begin
        # WAS BROKEN 2026-08-07 (~39 undocumented exports). Fixed since:
        # 0 of 662 exported names lack a docstring as of 2026-08-23.
        Aqua.test_undocumented_names(InsulinGlucoseControl)
    end

    @testset "REGRESSION: ControlSystems is not a stale dependency" begin
        # FOUND BY AQUA, 2026-08-04. ControlSystems sat in [deps] while the
        # code deliberately refused to load it — `baked_model.jl` names
        # `linearize_model` specifically to dodge the collision with
        # `ControlSystems.linearize`, and `ohiot1dm_io.jl` cites "a package
        # that already declines `using ControlSystems` on namespace
        # grounds". It was never `using`-ed anywhere.
        #
        # Cost of leaving it: every installer resolved and precompiled a
        # large control-systems stack that no code path touches, on a
        # machine where memory is the binding constraint.
        #
        # This asserts the removal sticks. If ControlSystems is ever
        # genuinely wanted, add it back WITH a `using` — the point is that
        # declared and loaded must agree.
        Aqua.test_stale_deps(InsulinGlucoseControl)
    end
end

# ─────────────────────────────────────────────────────────────────────────

if get(ENV, "IGC_JET", "0") == "1"
    using JET
    @testset "JET — static error analysis" begin
        # ── WHY THIS TARGETS CALL PATHS AND NOT THE WHOLE PACKAGE ────────
        #
        # `JET.report_package(InsulinGlucoseControl)` DOES NOT WORK HERE, and
        # the reason is structural rather than fixable. `report_package`
        # re-analyzes the package's source, which re-expands its macros —
        # including the `u"mU"` literals throughout `models/hovorka.jl`.
        # `mU` is a CUSTOM unit: hovorka.jl declares `@dimension IU` and then
        # calls `Unitful.register(InsulinGlucoseControl)`, a RUNTIME side
        # effect that populates Unitful's lookup table. JET's analysis
        # context has not run that registration, so every `u"mU"` throws
        #     ArgumentError: Symbol mU could not be found in unit modules
        # before any analysis happens. Verified 2026-08-04.
        #
        # `report_call` analyzes ALREADY-COMPILED code from a concrete call
        # signature, so no macro is re-expanded and the custom units are a
        # non-issue. It is also the more useful question: a type error or a
        # dynamic dispatch matters where it runs thousands of times, not
        # uniformly across a package that is mostly one-shot construction.
        #
        # Targets are the innermost loop of a simulation, in order of how
        # often they execute per run.
        M  = baked_hovorka((BW = 70.0,))
        nm = state_names(M)
        x0 = [Dict(:Q1=>100.0,:Q2=>100.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                   :s1=>0.0,:s2=>0.0,:I_t=>5.0,:G1=>0.0,:G2=>0.0)[s] for s in nm]

        # ADVISORY. Counts are reported, not asserted. JET on code this
        # dependent on dynamic SciML machinery mixes real findings with
        # unavoidable noise, and a permanently-red test trains people to
        # ignore the suite. Tighten to `@test isempty(...)` per target once
        # a baseline has been triaged by hand.
        # SCOPED TO THIS PACKAGE. Unscoped, `report_call` walks into
        # LinearAlgebra and Optim and reports THEIR inference problems:
        # `QRPivoted`'s `getproperty` is a known stdlib wart reached through
        # matrix right-division (`P*H'/S`, in every filter here), and
        # `Optim.NelderMead()` builds a `Dict{Symbol,Union{}}`. Measured
        # 2026-08-09: 31 reports for composable MPC, 4 each for the two
        # estimators, ALL of them third-party. Counting those would make the
        # check permanently red and therefore ignored — the same argument
        # `test_ambiguities` is already scoped for.
        rc(f, types) = JET.report_call(f, types; target_modules = (InsulinGlucoseControl,))

        NM = state_names(M)
        X0 = [Dict(:Q1=>100.0,:Q2=>100.0,:I_t=>5.0,:x1=>0.0,:x2=>0.0,:x3=>0.0,
                   :s1=>0.0,:s2=>0.0,:G1=>0.0,:G2=>0.0)[q] for q in NM]
        S  = SensorModel(M, [StateSensorConfig(:G_t, 5.0;
                              noise_model = GaussianNoise(0.1))])
        A  = ActuatorModel(M, [ChannelActuatorConfig(:U_i)])
        QQ = scaled_covariance(M, 0.01); RR = 0.01 * Matrix(LinearAlgebra.I, 1, 1)
        CM = MPCController(M, 4, 5.0, 6.0)
        CN = NMPCController(M, 4, 5.0, 6.0)
        HE = HorizonEstimator(M, S, QQ, RR; arrival = FilteringArrival(scaled_covariance(M, 0.1)))
        OF = OffsetFreeController(CN, M, S; Ld = 0.2)
        EK = EKFConfig(M, S, QQ, RR)

        # Targets are the innermost loop of a simulation, in order of how
        # often they execute per run, followed by the per-tick entry points
        # of every component family. The first three were the whole list
        # until 2026-08-09; everything added since — composable MPC and MHE,
        # the arrival-cost recursion, sensor faults, stateful delivery, the
        # offset-free wrapper — ran per tick with NO static analysis at all.
        targets = [
            ("advance(model, x, u, d, t, dt)",
             () -> rc(advance,
                     (typeof(M), Vector{Float64}, Vector{Float64},
                      Vector{Float64}, Float64, Float64))),
            ("observable_value(model, sym, x)",
             () -> rc(observable_value,
                     (typeof(M), Symbol, Vector{Float64}))),
            ("time_in_range(trace, lo, hi)",
             () -> rc(time_in_range,
                     (SimulationTrace, Float64, Float64))),
            ("rollout_states(model, x, u, d, t, dt)",
             () -> rc(rollout_states,
                     (typeof(M), Vector{Float64}, Vector{Float64},
                      typeof(t -> [0.0]), Float64, Float64))),
            ("step_control(MPCController, ...)",
             () -> rc(step_control,
                     (typeof(CM), MPCState, typeof(EK), Vector{Float64},
                      Vector{Float64}, SensorReading, TickContext))),
            ("step_control(NMPCController, ...)",
             () -> rc(step_control,
                     (typeof(CN), NMPCState, typeof(EK), Vector{Float64},
                      Vector{Float64}, SensorReading, TickContext))),
            ("step_control(OffsetFreeController, ...)",
             () -> rc(step_control,
                     (typeof(OF), OffsetFreeState{NMPCState}, typeof(EK),
                      Vector{Float64}, Vector{Float64}, SensorReading, TickContext))),
            ("step_estimator(HorizonEstimator, ...)",
             () -> rc(step_estimator,
                     (typeof(HE), HorizonEstimatorState, Dict{Symbol,Float64},
                      SensorReading, TickContext))),
            ("step_estimator(EKFConfig, ...)",
             () -> rc(step_estimator,
                     (typeof(EK), EKFState, Dict{Symbol,Float64},
                      SensorReading, TickContext))),
            ("measure(sensor, state, model, x, ctx, exo)",
             () -> rc(measure,
                     (SensorModel, Dict{Symbol,SensorState}, typeof(M),
                      Vector{Float64}, TickContext, NamedTuple))),
        ]
        # THE ASSERTION IS NOW BINDING. It was `@test n isa Integer`, which
        # is true of every Int and therefore tested nothing: JET could have
        # reported a hundred errors and the suite would have stayed green.
        # The baseline is triaged and clean, so a regression is a red test.
        for (label, f) in targets
            rep = f()
            n = length(JET.get_reports(rep))
            @info "JET: $label -> $n possible error(s)"
            n == 0 || show(stdout, rep)
            @test n == 0
        end
    end
else
    @info "JET analysis skipped (memory). Enable with IGC_JET=1 — see test/test_quality.jl."
end

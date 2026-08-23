# test/test_comparison_figures.jl
#
# The controller/estimator comparison figures, generated as part of the
# suite so they cannot drift from the code that produces them.
#
# THREE FIGURES, NOT ONE STACKED PANEL. The models report in different
# units — mmol/L for Hovorka, mg/dL for Bergman and UVA/Padova — so a
# shared axis invites reading across scales that are not comparable.
#
# WHAT IS BEING COMPARED. Three controller/estimator pairings, each of
# which exercises a different half of the package:
#
#   3-pt linear MPC + Kalman  the LinearizedModel path. Both components
#                             take the SAME artifact and the SAME
#                             GainSchedule, so they provably schedule on
#                             one linearization.
#   NMPC + MHE                the nonlinear path with a horizon estimator.
#   zone MPC + UKF            the same NMPC machinery under a ZoneCost,
#                             isolating the effect of cost SHAPE.
#
# THE ZONE WEIGHTS ARE THE TUNED QUADRATIC ONES, deliberately. Given
# arbitrary weights the zone controller was handicapped roughly 3x on
# tracking and 4x on input penalty against a tuned NMPC, and the figure
# read as "zone MPC is worse" when it showed "these weights are worse".
# Sharing them makes the comparison about the cost's shape.

# HEADLESS GR, SET BEFORE Plots LOADS.
#
# Without this, GR opens its Qt display server (`gksqt`) on the first plot.
# In a background or CI context that process has no display to attach to
# and never exits: the suite then sits at 98% CPU with a stuck
# `sh -c ... gksqt` child, which looks like a slow test rather than a hang.
# Observed twice here, at 29 and 90 minutes, before the child was
# identified. `100` is GR's file-output-only workstation type, which is all
# a test calling `savefig` needs.
ENV["GKSwstype"] = "100"

using Test
using InsulinGlucoseControl
using LinearAlgebra, Random, Plots

const FIG_DIR = joinpath(@__DIR__, "..", "figures")

_x0(m) = (f = InsulinGlucoseControl.FASTING_STATE_MMOL;
          [Float64(f[s]) for s in state_names(m)])
_levels(m) = glucose_units(m) === :mmoll ? [4.0, 7.0, 14.0] : [72.0, 126.0, 252.0]

"""Run the three pairings on `design` and return a labelled glucose plot."""
function comparison_panel(mk::Symbol, design)
    ref = baked_hovorka((BW = 70.0,))
    plant, bridge = is_simulator_capable(design) ? (design, nothing) :
                    (ref, DesignPlantBridge(design, ref))
    br(c) = bridge === nothing ? c :
            (c isa AbstractController ? BridgedController(bridge, c) :
                                        BridgedEstimator(bridge, c))
    x0, xd = _x0(plant), _x0(design)
    gnoise(m) = GaussianNoise(glucose_units(m) === :mmoll ? 0.1 : 2.0)
    sn = SensorModel(plant,  [StateSensorConfig(glucose_observable(plant),  5.0; noise_model = gnoise(plant))])
    sd = SensorModel(design, [StateSensorConfig(glucose_observable(design), 5.0; noise_model = gnoise(design))])
    ac = ActuatorModel(plant, [ChannelActuatorConfig(first(control_input_names(plant)))])

    tgt   = glucose_units(plant) === :mmoll ? 6.0 : 110.0
    tgt_d = bridge === nothing ? tgt : to_design(bridge, tgt)
    lo, hi = glucose_target_band(design)
    prof = DisturbanceProfile([MealSignal(glucose_units(plant) === :mmoll ? 277.0 : 50.0, 60.0)])
    pat  = Patient(:cmp, (BW = 70.0,), x0, :synthetic)

    pts   = glucose_operating_points(design, _levels(design))
    lin   = build_linearization(design; points = pts, dt = 5.0)
    gs    = glucose_state(design)
    gi    = findfirst(==(gs), state_names(design))
    sched = GainSchedule([gs], 0.05 * minimum(abs.(diff([p.x[gi] for p in pts]))))

    Q  = scaled_covariance(design, 0.01); R = reshape([0.01], 1, 1)
    Qz = tuned_or(:nmpc, design, :Q_cost, 1.9)
    Rz = tuned_or(:nmpc, design, :R_cost, 0.0024)

    combos = [
      ("3-pt linear MPC + Kalman",
        br(LinearMPCController(lin, 6, 5.0, tgt_d; schedule = sched)),
        br(KalmanConfig(lin, sd, Q, R; schedule = sched))),
      ("NMPC + MHE",
        br(NMPCController(design, 6, 5.0, tgt_d)),
        br(MHEConfig(design, sd, Q, R, 6))),
      ("zone MPC + UKF",
        br(NMPCController(design, 6, 5.0, tgt_d; stage_cost = ZoneCost(lo, hi, Qz, Qz, Rz))),
        br(UKFConfig(design, sd, Q, R))),
    ]

    traces = SimulationTrace[]
    for (lbl, c, e) in combos
        tr = simulate(plant, c, initial_state(c), sn, ac, e,
                      initial_state(e, copy(xd), scaled_covariance(design, 0.1)),
                      pat, prof, (0.0, 720.0), 5.0;
                      rng = MersenneTwister(11), patient_params_policy = :off)
        # Relabel so the legend names the PAIRING, which is what varies.
        push!(traces, SimulationTrace(tr.t, tr.y, tr.x, tr.x̂, tr.u_commanded,
                                      tr.u_actual, tr.u_reported, lbl,
                                      tr.source, tr.model, tr.P))
    end

    # `reference` is the setpoint the two tracking controllers hold; the
    # zone controller has none, which the band already shows.
    p = plot_glucose_trace(traces; reference = tgt)
    Plots.title!(p, "$(mk) design → $(is_simulator_capable(design) ? mk : :hovorka) plant " *
                    "($(unit_label(unit_system(plant).glucose)))"; titlefontsize = 10)
    Plots.plot!(p; size = (950, 420), left_margin = 6Plots.mm, bottom_margin = 5Plots.mm)
    return p, traces
end

@testset "controller/estimator comparison figures" begin
    mkpath(FIG_DIR)
    for (mk, design) in ((:hovorka,    baked_hovorka((BW = 70.0,))),
                         (:bergman,    baked_bergman()),
                         (:uva_padova, baked_uva_padova()))
        p, traces = comparison_panel(mk, design)

        # Three pairings ran and each produced a distinct, labelled series.
        @test length(traces) == 3
        @test length(unique(t.label for t in traces)) == 3
        # Each carries glucose over the full window.
        for t in traces
            @test !isempty(t.t)
            @test haskey(t.y, glucose_observable(t.model))
        end
        # The three differ: identical curves would mean the pairing never
        # reached the loop, which a bridged construction can do silently.
        key = glucose_observable(traces[1].model)
        @test traces[1].y[key] != traces[2].y[key]
        @test traces[2].y[key] != traces[3].y[key]

        out = joinpath(FIG_DIR, "comparison_$(mk).png")
        Plots.savefig(p, out)
        @test isfile(out) && filesize(out) > 10_000
    end
end

# test/test_supposition.jl — property tests, STUBBED 2026-08-16.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THE PROPERTIES ARE OFF, AND WHAT REPLACED THEM
#
# These `@check` properties were the sole cause of a suite runtime that
# swung between 7m34s and >25m. Three separate explanations were proposed
# and each was WRONG — cumulative growth across files, concurrent load, and
# a time-budget guard added to `runtests.jl`. Recording that here because
# the misdiagnoses were expensive and the real cause is not guessable:
#
#   1. NaN FROM A BOUNDED GENERATOR. `Data.Floats{Float64}(; minimum=0.0,
#      maximum=10.0)` still emits NaN — bounds constrain magnitude, not
#      NaN-ness; suppressing it needs the separate `nans=false`. A NaN in
#      the time vector survives `sort` and `max(NaN, x)`, so the integral
#      goes NaN on BOTH sides of the comparison. `isapprox(NaN, NaN)` is
#      false, so the property reported failure where the two functions
#      actually agreed. Measured directly: 13 of 3000 draws, every one a
#      NaN artefact, zero genuine mismatches.
#
#   2. SHRINKING IS UNBOUNDED. On failure Supposition searches for a
#      minimal counterexample, and `max_examples` does NOT bound that
#      search — it caps generation only. So one NaN draw turned a
#      sub-second testset into a run past any timeout. A killed run
#      flushes no summary, so the whole 4567-test suite reported NOTHING:
#      EXIT=124 with zero "Test Failed" lines. A test that converts a
#      whole-suite verdict into silence is worse than no test.
#
#      This also explains O9's `patient_merge_det` hang at
#      `max_examples = 1`, which was filed as "neither shrinking nor
#      example count". `max_examples` bounds generation, not shrinking —
#      that observation pointed AT shrinking and was read backwards.
#
#   3. A MUTABLE, GITIGNORED EXAMPLE DB. `test/SuppositionDB` stores past
#      counterexamples and replays them, so consecutive runs of identical
#      code did different work while `git status` stayed clean. Not the
#      cause of the hang (it reproduces with `db=false`), but the reason
#      run-to-run comparisons were untrustworthy.
#
# WHAT WAS LOST BY STUBBING: less than it appears. `total_insulin` is a
# thin wrapper — `_trapz(trace.t, u)` with no scaling — so the property
# compared `_trapz` against itself. It never pinned either against a known
# value. The deterministic tests below DO, and therefore catch a class of
# regression the property could not.
#
# TO RESTORE: seed each check (`rng = Xoshiro(k)`), pass `nans = false` to
# every float generator, set `db = false`, and delete the assertion that
# trapezoidal integration must DIFFER from the uniform-dt shortcut — that
# is not a theorem, and a draw satisfying both was found (1 in 3000).

using Test
using InsulinGlucoseControl

# Minimal valid SimulationTrace for metric properties.
function _make_trace(t::Vector{Float64}, g::Vector{Float64}, u::Vector{Float64}, model)
    n = length(t)
    x = ones(length(state_names(model)), n)
    xh = ones(length(state_names(model)), n)
    y = Dict(:G_t => g)
    ua = Dict(:U_i => u)
    return SimulationTrace(t, y, x, xh, ua, ua, ua, "prop", :y, model, nothing)
end

@testset "metrics: _trapz on a non-uniform grid (hand-computed)" begin
    # The value is computed BY HAND, not from the implementation, so this
    # fails if `_trapz` regresses to sample-counting or to assuming dt is
    # constant. That is the real risk: `iae`, `ise`, `itae` and the
    # hypo/hyper AUC metrics all route through `_trapz`, and the solver
    # emits non-uniform `t` by default, so a uniform-grid assumption would
    # silently corrupt every one of them.
    t = [0.0, 1.0, 3.0, 6.0]
    y = [2.0, 4.0, 6.0, 8.0]
    #   0.5*(2+4)*1 = 3 ;  0.5*(4+6)*2 = 10 ;  0.5*(6+8)*3 = 21
    @test InsulinGlucoseControl._trapz(t, y) ≈ 34.0

    # The uniform-dt shortcut gives 20.0 here. Asserting the gap pins the
    # distinction that matters; asserting merely that they DIFFER would
    # not, because for some inputs they legitimately coincide.
    @test sum(y) * (t[2] - t[1]) ≈ 20.0

    # Uniform grid still integrates correctly.
    @test InsulinGlucoseControl._trapz([0.0, 1.0, 2.0, 3.0], ones(4)) ≈ 3.0

    # Degenerate and mismatched inputs.
    @test InsulinGlucoseControl._trapz([1.0], [5.0]) == 0.0
    @test InsulinGlucoseControl._trapz(Float64[], Float64[]) == 0.0
    @test_throws DimensionMismatch InsulinGlucoseControl._trapz([0.0, 1.0], [1.0])
end

@testset "metrics: total_insulin integrates the actuator channel" begin
    m = baked_hovorka()
    t = [0.0, 1.0, 3.0, 6.0]
    u = [2.0, 4.0, 6.0, 8.0]
    tr = _make_trace(t, fill(6.0, 4), u, m)
    @test total_insulin(tr) ≈ 34.0

    # Ambiguity is an error rather than a silent choice of channel.
    tr2 = SimulationTrace(t, Dict(:G_t => fill(6.0, 4)),
                          ones(length(state_names(m)), 4),
                          ones(length(state_names(m)), 4),
                          Dict(:U_i => u, :U_g => u),
                          Dict(:U_i => u, :U_g => u),
                          Dict(:U_i => u, :U_g => u),
                          "prop", :y, m, nothing)
    @test_throws ArgumentError total_insulin(tr2)
    @test total_insulin(tr2; channel = :U_i) ≈ 34.0
end

@testset "metrics: conga guards non-uniform grids" begin
    # conga is defined only on a uniform grid and returns NaN otherwise
    # (src/metrics/control_metrics.jl). Deterministic glucose values, so
    # this cannot vary run to run — the original used an unseeded `randn`.
    m  = baked_hovorka()
    dt = 5.0
    n  = 25                                  # 2 h at dt = 5 min
    t_uniform = collect(0.0:dt:(n - 1) * dt)
    g = 6.0 .+ 0.5 .* sin.(range(0, 2π; length = n))
    u = fill(1.0, n)

    @test isfinite(conga(_make_trace(t_uniform, g, u, m)))

    t_nonuniform = copy(t_uniform)
    t_nonuniform[3] += 0.7
    @test isnan(conga(_make_trace(t_nonuniform, g, u, m)))
end

@testset "supposition: TransportDelay ring vs reference" begin
    # STUBBED — redundant, and carried the same NaN trap as `trapz_property`
    # (`delay_min` came from a bounded float generator that emits NaN).
    # The invariant is asserted deterministically in test_delivery.jl:
    # "TransportDelayDelivery lags by whole ticks" covers the ring buffer
    # against a reference, and the dt=0 case covers the identity.
    @test_skip "delay_equiv stubbed — covered by test_delivery.jl"
end

@testset "supposition: Patient→BakedModel merge is deterministic" begin
    # DISABLED 2026-08-16 — hangs inside `@check`; recorded as O9.
    #
    # The original note concluded "neither shrinking nor example count",
    # because it still hung at `max_examples = 1`. That reasoning was
    # wrong: `max_examples` caps GENERATION, not the shrink search, so a
    # single failing attempt can shrink without bound. O9 should be
    # re-examined under that reading before any further work.
    #
    # Merge determinism is asserted meanwhile by the direct equivalent in
    # test_baked_equivalence.jl, which does not go through Supposition.
    @test_skip "patient_merge_det hangs inside @check — see O9"
end

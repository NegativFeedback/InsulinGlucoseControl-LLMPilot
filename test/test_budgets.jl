# test/test_budgets.jl — time budgets, so a slow test FAILS instead of hanging.
#
# ═════════════════════════════════════════════════════════════════════════
# WHY THIS EXISTS
#
# On 2026-08-16 one testset — `a non-converging filter` — took 25m58s of a
# 34m suite, 76% of the whole run, and nothing reported that. It looked
# like "the suite got slower". Finding it took reading per-testset timings
# out of the one run that had completed, because a killed run flushes no
# summary at all.
#
# A second file, `test_supposition.jl`, then exceeded 10 minutes on its
# own. Supposition SHRINKS on failure — it searches for a minimal
# counterexample — and one of its properties runs two full `simulate` calls
# per example. A property that passes costs 15 simulation pairs; the same
# property failing costs hundreds. So a regression there is a ~100x
# amplifier, and it presents as a hang rather than as a failure.
#
# ═════════════════════════════════════════════════════════════════════════
# TWO MECHANISMS, BECAUSE JULIA CANNOT INTERRUPT ARBITRARY CODE
#
# There is no reliable way to abort a running Julia computation from
# outside it: `InterruptException` via `Timer` does not land inside tight
# numeric loops, which is exactly where these tests spend their time. So:
#
#   `@budget`        measures AFTER the fact and FAILS the testset if it
#                    overran. It cannot stop the overrun, but it converts a
#                    silent slowdown into a red test naming the file and
#                    the budget. That is the difference between "the suite
#                    is slow" and "test_x exceeded 60s".
#
#   `deadline!` /    a COOPERATIVE deadline for code you control, checked
#   `check_deadline` at the top of a loop or property body. Once the
#                    deadline passes every subsequent call throws
#                    immediately, so a Supposition shrink storm terminates
#                    at the first post-deadline attempt instead of running
#                    hundreds of expensive cases.
#
# The cooperative one is what actually bounds the pathological case. The
# measuring one is what makes the ordinary case visible.

using Test

"""
    BUDGET_SCALE

Multiplier applied to every budget, from `IGC_BUDGET_SCALE`. Set it above 1
on a slower machine rather than editing individual budgets: the budgets
encode RELATIVE cost, and a machine-specific absolute is not a property of
the test.
"""
const BUDGET_SCALE = parse(Float64, get(ENV, "IGC_BUDGET_SCALE", "1.0"))

"""
    @budget seconds expr

Run `expr`, then FAIL if it took longer than `seconds * BUDGET_SCALE`.

Reports the overrun with the measured time, so a regression names itself
instead of being absorbed into the total. Does not abort the work — see the
file header for why that is not possible in general.
"""
macro budget(seconds, expr)
    quote
        local _lim = $(esc(seconds)) * BUDGET_SCALE
        local _t0 = time()
        local _val = $(esc(expr))
        local _el = time() - _t0
        if _el > _lim
            @error "TIME BUDGET EXCEEDED — this is a performance regression, \
                    not a flake. Profile before raising the budget." \
                    budget_s = _lim elapsed_s = round(_el; digits = 1)
        end
        @test _el <= _lim
        _val
    end
end

# ── Cooperative deadline ─────────────────────────────────────────────────

const _DEADLINE = Ref(Inf)

"""
    deadline!(seconds)

Arm a cooperative deadline `seconds` from now. `Inf` disarms it.
"""
deadline!(seconds::Real) = (_DEADLINE[] = isfinite(seconds) ? time() + seconds : Inf)

"""
    check_deadline(what = "operation")

Throw if the armed deadline has passed. Call at the TOP of a property body
or an expensive loop iteration.

# WHY THIS IS THE ONE THAT BOUNDS SHRINKING

Supposition's shrinking is unconditional — `run(ts)` calls `shrink!(ts)`
with no config check, and `CheckConfig` exposes no toggle, because minimal
counterexamples are the reason the dependency was chosen over PropCheck.
Shrinking cannot be turned off, so the property body must become cheap once
the budget is spent. After the deadline every attempt throws immediately,
the shrink search exhausts in milliseconds, and the run ends with a
FAILURE naming the property rather than with a stall.
"""
function check_deadline(what::AbstractString = "operation")
    if time() > _DEADLINE[]
        error("TIME BUDGET EXCEEDED during $what — deadline armed by " *
              "`deadline!` has passed. Every further attempt fails fast so " *
              "a shrink search cannot proliferate. Profile before raising.")
    end
    return nothing
end

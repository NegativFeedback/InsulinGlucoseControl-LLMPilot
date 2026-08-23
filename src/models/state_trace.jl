# src/models/state_trace.jl
# Why state ORDER is a published artifact:  tex/main.tex [TEX:state-trace]
# Traces state identity across ModelingToolkit's `structural_simplify`:

"""
    ModelStateTrace

    pre_simplify_states  :: Vector{Symbol} — every named unknown before structural_simplify
    post_simplify_states :: Vector{Symbol} — true ODE state vector after simplify, in solver order
    eliminated_states     :: Vector{Symbol} — pre \\ post: variables reduced to algebraic/observed
    eliminated_defs       :: Dict{Symbol,Equation} — defining equation for each eliminated state,
                                                       so it stays recoverable post-hoc (e.g. Hovorka's
                                                       U_g ~ G2/tmaxG) even though it's not integrated
    n_states              :: Int — length(post_simplify_states); the dimensionality every patient's
                                    initial_state/u0 is forced to match for this model
"""

# NOTE: the struct and assert_dimensionality moved to
# src/models/state_trace_type.jl, which the CORE includes. Only the
# MTK-dependent builders remain here.


"""
    var_symbol(v) -> Symbol

Extracts the bare name of a symbolic variable — `:Q1` for `Q1(t)`.

WHY THIS EXISTS (was a real bug): the obvious `Symbol(v)` does NOT do
this. Julia's fallback `Symbol(x)` stringifies its argument, so
`Symbol(Q1(t))` returns `Symbol("Q1(t)")` — a symbol whose name literally
includes the `(t)`. Every consumer in this package assumes bare `:Q1`
(`HOVORKA_STATE_SYMS`, `SensorModel`'s validation, `observable_value`,
`scripts/mvp_example.jl`'s state lookup), so the earlier `Symbol.(...)`
version produced `KeyError`/`ArgumentError` at essentially the first call
touching a state name.

`ModelingToolkit.getname` is the correct accessor. The `try`/fallback
below covers the case where a variable isn't a call-form term (no `(t)`
dependence) and `getname` isn't applicable — falling back to
`Symbol(string(...))` there is safe because such a variable's string
form has no `(t)` to strip.
"""
function var_symbol(v)
    try
        return ModelingToolkit.getname(v)
    catch
        return Symbol(string(v))
    end
end

"""
    trace_states(sys_before::System, sys_after::System) -> ModelStateTrace

Builds the trace from the un-simplified system (as originally `@named`d)
and its `mtkcompile`d counterpart. Called once at model-definition
time — see models/hovorka.jl for the concrete usage — never per patient.
"""
function trace_states(sys_before::System, sys_after::System)
    pre = var_symbol.(ModelingToolkit.unknowns(sys_before))
    post = var_symbol.(ModelingToolkit.unknowns(sys_after))
    eliminated = setdiff(pre, post)

    obs_map = Dict{Symbol,Equation}()
    for eq in ModelingToolkit.observed(sys_after)
        lhs_sym = var_symbol(eq.lhs)
        if lhs_sym in eliminated
            obs_map[lhs_sym] = eq
        end
    end

    ModelStateTrace(pre, post, eliminated, obs_map, length(post))
end

"""
    assert_dimensionality(trace::ModelStateTrace, initial_state::AbstractVector, patient_id)

Hard check, not an assumption: every patient sharing a model must supply
an `initial_state` of exactly `trace.n_states` length. Call this at the
per-patient problem-construction boundary (see
`build_patient_problem` in models/hovorka.jl) rather than trusting
`remake` to catch a mismatch silently.
"""

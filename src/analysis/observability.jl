# src/analysis/observability.jl
#
# Can the output see the state.
#
# ── WHY THIS IS THE THESIS QUESTION ──────────────────────────────────
#
# The dual-control argument is that probing buys better STATE ESTIMATION.
# That argument presupposes an answer
# to "which states are visible from a CGM at all, and how visible" — and
# until this file the package estimated ten Hovorka states from one
# glucose measurement without anywhere asking whether they were observable.
# Every filter in `src/estimation/` will happily return a covariance for an
# unobservable direction; the covariance simply never shrinks, which looks
# like a tuning problem and is not one.
#
# ── LINEAR IS THE DUAL OF REACHABILITY, AND IS IMPLEMENTED AS SUCH ───
#
# `(A,C)` is observable iff `(A', C')` is controllable
# \cite{kalmanContributions1960}. The linear methods here therefore call
# straight into `reachability.jl` with the transposed pair rather than
# reimplementing the tests. If the duality is real — and it is — then two
# implementations could only ever disagree by drifting.
#
# ── NONLINEAR IS NOT THE DUAL OF ANYTHING ────────────────────────────
#
# There is no nonlinear duality: `accessibility` and the observability rank
# condition are different constructions. The ORC
# \cite{hermannKrenerNonlinear1977} asks whether the differentials of the
# repeated Lie derivatives `L_f^k h` span the state space, which certifies
# LOCAL WEAK observability — states near `x` are distinguishable from `x`,
# not necessarily from each other globally. That is the honest claim and
# the one the report makes.
#
# ── TWO PATHS, AND WHAT EACH CAN CONCLUDE ────────────────────────────
#
# `:numeric` (`lie_observability`) nests central differences and works on
# anything, including a `BakedModel` that has no symbolic form left. Its
# limit is arithmetic: each nesting level costs roughly half the remaining
# significant digits, so past three or four Lie derivatives the rows being
# ranked are noise. The report therefore distinguishes `:deficient` (a rank
# deficiency was FOUND, within the reliable order) from `:inconclusive`
# (the order cap was reached first). A ten-state model needs nine Lie
# derivatives for a full-rank certificate, so ON HOVORKA THE NUMERIC PATH
# CAN ONLY FALSIFY, NEVER CERTIFY — and it says so instead of returning a
# confident integer.
#
# `:symbolic` (`symbolic_lie_observability`) differentiates the MTK system
# exactly, so it has no differencing error and IS able to certify. It needs
# a model that still carries its `System` — the symbolic `HovorkaModel` /
# `BergmanModel` / `UVAPadovaModel`, not a `BakedModel` — and it is the
# path that blows up: `L_f^k h` grows superexponentially in `k`, so an
# expression-size guard aborts with a clear message rather than letting a
# session hang. Whether it reaches order `n-1` on a given model is an
# empirical question about that model, not a property of the method; the
# report says which order it actually reached.
#
# NEITHER PATH IS A DEFAULT FOR THE OTHER. `observability(model, x;
# method = :lie)` selects the numeric one because it is the one defined for
# every model; ask for the symbolic one by name.

"""
    measurement_jacobian(model, x; observables) -> Matrix

`C = ∂h/∂x` at `x`, one row per entry of `observables` (default: the
model's glucose observable, which is what a CGM-only experiment sees).

Differentiates `observable_value` rather than writing selector rows. On
Hovorka `G_t` is NOT a state — it is the eliminated variable `Q1/(V_G·BW)`
— so a selector row is both wrong and silently wrong: it omits a scaling
of ~0.006 for a 70 kg patient, which would inflate every downstream rank
and Gramian by four orders of magnitude. `sysid/system_identification.jl`
documents the same trap for the FIM; this is the general form of its
`_default_H`.
"""
function measurement_jacobian(model::AbstractModel, x::AbstractVector{<:Real};
                              observables::Union{Nothing,Vector{Symbol}} = nothing,
                              step::Float64 = 1e-6)
    obs = observables === nothing ? [_glucose_observable(model)] : observables
    known = observable_names(model)
    for s in obs
        s in known || throw(ArgumentError(
            "model $(nameof(typeof(model))) has no observable :$s; it has $known"))
    end
    h = z -> Float64[observable_value(model, s, z) for s in obs]
    return numerical_jacobian(h, collect(float.(x)); step = step)
end

"""
    _glucose_observable(model) -> Symbol

The model's glucose observable, by the same name search
`sysid/system_identification.jl` uses. Separate function so the two cannot
disagree about which symbol a CGM reads.
"""
function _glucose_observable(model::AbstractModel)
    obs = observable_names(model)
    i = findfirst(s -> s in (:G_t, :G, :G_u), obs)
    i === nothing && throw(ArgumentError(
        "cannot find a glucose observable on $(nameof(typeof(model))) among " *
        "$obs (looked for :G_t, :G, :G_u). Pass `observables = [...]` explicitly."))
    return obs[i]
end

"""
    observability(A, C; method, labels, rtol, horizon) -> RankAnalysis
    observability(model, x; u, d, t, observables, method, rtol, ...) -> RankAnalysis

Can the output see the state, at this operating point.

Linear `method`s mirror `reachability` and are computed through it by
duality: `:pbh` (default), `:kalman_rank_observability`,
`:observability_gramian`, `:finite_horizon_gramian`.

`method = :lie` switches to the nonlinear observability rank condition
\\cite{hermannKrenerNonlinear1977} — see `lie_observability`.
"""
function observability(A::AbstractMatrix{<:Real}, C::AbstractMatrix{<:Real};
                       method::Symbol = :pbh,
                       labels::Union{Nothing,Vector{Symbol}} = nothing,
                       rtol::Real = 1e-8, horizon::Real = 0.0)
    n = size(A, 1)
    lab = labels === nothing ? [Symbol("x", i) for i in 1:n] : labels
    At, Ct = permutedims(A), permutedims(C)

    if method === :pbh
        r = pbh_analysis(At, Ct, lab; rtol = rtol, quantity = :observability)
        return RankAnalysis(:observability, :pbh, r.target, r.rank, r.singular_values,
                            r.tolerance, r.verdict, r.labels, r.deficient, r.null_basis,
                            (unobservable_modes = r.detail.uncontrollable_modes,
                             min_distance_to_deficiency = r.detail.min_distance_to_deficiency))
    elseif method === :kalman_rank_observability
        return _rank_analysis(:observability, :kalman_rank_observability,
                              observability_matrix(A, C), lab; target = n, rtol = rtol,
                              detail = (caveat = "ill-conditioned by construction; prefer :pbh \\cite{paigeProperties1981}",))
    elseif method === :observability_gramian
        W = observability_gramian(A, C)
        return _rank_analysis(:observability, :observability_gramian, W, lab;
                              target = n, rtol = rtol,
                              detail = (horizon = Inf, condition = _cond(W)))
    elseif method === :finite_horizon_gramian
        horizon > 0 || throw(ArgumentError(
            "method :finite_horizon_gramian needs `horizon` > 0 (minutes); got $horizon"))
        W = finite_horizon_gramian(At, Ct, horizon)
        return _rank_analysis(:observability, :finite_horizon_gramian, W, lab;
                              target = n, rtol = rtol,
                              detail = (horizon = Float64(horizon), condition = _cond(W)))
    end
    throw(ArgumentError("unknown method :$method; expected one of :pbh, " *
        ":kalman_rank_observability, :observability_gramian, :finite_horizon_gramian, :lie"))
end

function observability(model::AbstractModel, x::AbstractVector{<:Real};
                       u::AbstractVector{<:Real} = zeros(length(control_input_names(model))),
                       d::AbstractVector{<:Real} = zeros(length(disturbance_input_names(model))),
                       t::Real = 0.0,
                       observables::Union{Nothing,Vector{Symbol}} = nothing,
                       method::Symbol = :pbh, rtol::Real = 1e-8,
                       horizon::Real = 0.0, scale::Bool = true, kwargs...)
    method === :lie && return lie_observability(model, x; u = u, d = d, t = t,
                                                observables = observables,
                                                rtol = rtol, scale = scale, kwargs...)
    A = Matrix{Float64}(linearize_model(model, x, u, d, t))
    C = measurement_jacobian(model, x; observables = observables)
    if scale
        sv = scale_vector(model)
        A = Diagonal(1 ./ sv) * A * Diagonal(sv)
        C = C * Diagonal(sv)
    end
    return observability(A, C; method = method, labels = state_names(model),
                         rtol = rtol, horizon = horizon)
end

# ── nonlinear: the observability rank condition ──────────────────────

"""
    lie_derivatives(f, h, x, order; step) -> Vector{Vector{Float64}}

`[∇h, ∇L_f h, ..., ∇L_f^order h]` at `x`, each a row of the observability
codistribution, by nested central differences.

ACCURACY DEGRADES WITH `order`, and not gently: a central difference has
error `O(step²) + O(eps/step)`, and nesting it re-differentiates that
error. Empirically the third derivative retains ~4 significant digits and
the fifth is noise. `lie_observability` uses this to decide whether a
shortfall in rank is a finding or an artefact; do not read a rank from
these rows without that check.
"""
function lie_derivatives(f, h, x::AbstractVector{<:Real}, order::Int;
                         step::Float64 = 1e-5)
    order >= 0 || throw(ArgumentError("order must be >= 0, got $order"))
    xv = collect(float.(x))
    rows = Vector{Vector{Float64}}()
    # L_f^0 h = h ; each level differentiates the previous SCALAR field.
    current = h                                     # z -> Vector (one entry per observable)
    for k in 0:order
        J = numerical_jacobian(current, xv; step = step)   # rows: ∂(L^k h_j)/∂x
        for j in 1:size(J, 1)
            push!(rows, collect(Float64, J[j, :]))
        end
        k == order && break
        prev = current
        current = let prev = prev
            z -> numerical_jacobian(prev, collect(float.(z)); step = step) *
                 f(collect(float.(z)))
        end
    end
    return rows
end

"""
    MAX_RELIABLE_LIE_ORDER

How many nested central differences `lie_derivatives` is trusted for.

Each nesting level costs roughly half the remaining significant digits, so
the fourth derivative of a `BakedModel`'s generated `f!` is already mostly
differencing error. Ranking rows past this point manufactures rank, which
is worse than reporting none. 3 is where the third derivative still holds
~4 digits on the models here.
"""

"""
    lie_observability(model, x; u, d, t, observables, order, rtol, scale, step)
        -> RankAnalysis

Observability rank condition \\cite{hermannKrenerNonlinear1977}: the system
is locally weakly observable at `x` if
`rank span{d L_f^k h : k = 0..n-1} = n`.

`order` defaults to `min(n-1, MAX_RELIABLE_LIE_ORDER)`. The cap is not
timidity — see `lie_derivatives`; past it the rows are differencing noise
and ranking them would manufacture rank. The consequence is stated in the
verdict rather than buried:

  * `:full` — full rank was reached within the reliable order. A genuine
    certificate.
  * `:deficient` — full rank was not reached AND the theory's required
    order (`n-1`) was computed. A genuine finding.
  * `:inconclusive` — the cap bit first. Nothing is claimed. On a
    ten-state model the numeric path always lands here unless the rank
    saturates early, which is why `:symbolic` exists.

`detail.rank_by_order` shows where rank stopped growing, which is the
useful diagnostic: rank that saturates at 4 by the second Lie derivative
and never moves is evidence of a real deficiency even when the verdict is
formally `:inconclusive`.
"""
function lie_observability(model::AbstractModel, x::AbstractVector{<:Real};
                           u::AbstractVector{<:Real} = zeros(length(control_input_names(model))),
                           d::AbstractVector{<:Real} = zeros(length(disturbance_input_names(model))),
                           t::Real = 0.0,
                           observables::Union{Nothing,Vector{Symbol}} = nothing,
                           order::Union{Nothing,Int} = nothing,
                           rtol::Real = 1e-8, scale::Bool = true,
                           step::Float64 = 1e-5)
    nx = length(state_names(model))
    obs = observables === nothing ? [_glucose_observable(model)] : observables
    required = nx - 1
    ord = order === nothing ? min(required, MAX_RELIABLE_LIE_ORDER) : order

    f = z -> continuous_rhs(model, z, u, d, t)
    h = z -> Float64[observable_value(model, s, z) for s in obs]

    rows = lie_derivatives(f, h, x, ord; step = step)
    M = permutedims(reduce(hcat, rows))          # (#rows) x nx

    scale && (M = M * Diagonal(scale_vector(model)))

    # Where did rank stop growing? Rows arrive grouped by Lie order.
    per_order = length(obs)
    rank_by_order = Int[]
    for k in 0:ord
        sub = M[1:min(size(M, 1), (k + 1) * per_order), :]
        push!(rank_by_order, first(numerical_rank(sub; rtol = rtol)))
    end

    r, sv, tol, nullb = numerical_rank(M; rtol = rtol)
    verdict = if r >= nx
        :full
    elseif ord >= required
        :deficient
    else
        :inconclusive
    end
    saturated = length(rank_by_order) >= 2 && rank_by_order[end] == rank_by_order[end - 1]

    return RankAnalysis(:observability, :lie_observability_rank, nx, r, sv, tol, verdict,
                        state_names(model), _implicated(state_names(model), nullb), nullb,
                        (path = :numeric, order = ord, required_order = required,
                         order_capped = ord < required,
                         rank_by_order = rank_by_order,
                         rank_saturated = saturated,
                         observables = obs,
                         note = verdict === :inconclusive ?
                            (saturated ?
                             "rank stopped growing before the cap — suggestive of a real deficiency, but not a certificate; use path :symbolic" :
                             "order cap reached while rank was still growing; nothing is claimed") :
                            "verdict reached within the reliable differencing order"))
end

# ── empirical Gramians ───────────────────────────────────────────────

"""
    empirical_observability_gramian(model, x0; u, d, t, horizon, dt, epsilon, scale)
        -> RankAnalysis

Observability Gramian from SIMULATED trajectories
\\cite{lallSubspace2002}: perturb the initial state along each coordinate
by `±epsilon`, integrate the true nonlinear model, and accumulate

    W_o[i,j] = (1/(4 eps^2)) ∫ (y_i^+ − y_i^-)' (y_j^+ − y_j^-) dt

No linearization and no differentiation of the vector field — it asks the
model the question the estimator will actually face, over the horizon it
will actually face it, with the nonlinearity included. That makes it the
one method here that survives a model with saturation or a hard bound in
the operating range, where a Jacobian at a point says nothing about the
neighbourhood.

Cost is the trade: `2n` simulations of length `horizon`. `epsilon` is in
units of `state_scales`, so the perturbation is comparable across states
spanning five orders of magnitude — a single absolute epsilon would
perturb `Q1` imperceptibly and `x1` out of its physical range.
"""
function empirical_observability_gramian(model::AbstractModel, x0::AbstractVector{<:Real};
                                         u::AbstractVector{<:Real} = zeros(length(control_input_names(model))),
                                         d::AbstractVector{<:Real} = zeros(length(disturbance_input_names(model))),
                                         t::Real = 0.0,
                                         observables::Union{Nothing,Vector{Symbol}} = nothing,
                                         horizon::Real = 240.0, dt::Real = 5.0,
                                         epsilon::Real = 1e-3, rtol::Real = 1e-8)
    horizon > 0 || throw(ArgumentError("horizon must be positive, got $horizon"))
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    sv = scale_vector(model)   # sizes the perturbation comparably across states
    obs = observables === nothing ? [_glucose_observable(model)] : observables
    nx = length(state_names(model))
    nsteps = max(1, round(Int, Float64(horizon) / Float64(dt)))

    function rollout(x_init)
        xk = collect(float.(x_init)); tk = Float64(t)
        ys = Vector{Vector{Float64}}(undef, nsteps)
        for k in 1:nsteps
            ys[k] = Float64[observable_value(model, sym, xk) for sym in obs]
            xk = advance(model, xk, u, d, tk, Float64(dt))
            tk += Float64(dt)
        end
        return ys
    end

    eps_i = Float64(epsilon) .* sv
    diffs = Vector{Vector{Vector{Float64}}}(undef, nx)
    for i in 1:nx
        xp = collect(float.(x0)); xm = collect(float.(x0))
        xp[i] += eps_i[i]; xm[i] -= eps_i[i]
        yp, ym = rollout(xp), rollout(xm)
        diffs[i] = [(yp[k] .- ym[k]) ./ (2 * eps_i[i]) for k in 1:nsteps]
    end

    W = zeros(Float64, nx, nx)
    for i in 1:nx, j in 1:nx
        acc = 0.0
        for k in 1:nsteps
            acc += LinearAlgebra.dot(diffs[i][k], diffs[j][k]) * Float64(dt)
        end
        W[i, j] = acc
    end
    # Back into scaled coordinates so the spectrum is dimensionless.
    W = Diagonal(sv) * W * Diagonal(sv)
    W = (W .+ permutedims(W)) ./ 2

    return _rank_analysis(:observability, :empirical_gramian, W, state_names(model);
                          target = nx, rtol = rtol,
                          detail = (horizon = Float64(horizon), dt = Float64(dt),
                                    epsilon = Float64(epsilon),
                                    simulations = 2nx, observables = obs,
                                    condition = _cond(W)))
end

# ── nonlinear, symbolic: the path that can CERTIFY ───────────────────

"""
    MAX_SYMBOLIC_EXPR_CHARS

Size guard on a symbolic Lie derivative, in characters of its printed form.

`L_f^k h` grows superexponentially in `k`. Without a guard, asking for
order 9 on a ten-state model does not fail — it appears to hang, spends
minutes in `simplify`, and eventually exhausts memory, which on this
hardware means taking the machine with it. Aborting with the order
reached and the size that tripped it is strictly more useful than either.

Character count is a PROXY for expression size, chosen because it is
robust across Symbolics versions in a way that walking the term tree is
not. It is monotone in the real thing, which is all a guard needs.
"""

"""
    _observed_substitutions(sys) -> Dict

Eliminated variables mapped to their definitions.

`mtkcompile` removes algebraic variables from the state vector but the
remaining differential equations still MENTION them — Hovorka's renal
clearance term is written in terms of `G_t`, which is exactly one of the
variables that got eliminated. Differentiating `f` without inlining these
leaves `G_t` standing in the result as an unresolvable symbol, which is
how the first version of this failed.
"""
function _observed_substitutions(sys)
    subs = Dict{Any,Any}()
    try
        for eq in ModelingToolkit.observed(sys)
            subs[Symbolics.unwrap(eq.lhs)] = Symbolics.unwrap(eq.rhs)
        end
    catch
        # A system with no observed equations; nothing to inline.
    end
    return subs
end

"""
    _inline_observed(expr, subs; maxiter) -> expr

Substitutes eliminated variables to a fixed point. Iterated because one
eliminated variable may be defined in terms of another; bounded so a
cyclic definition fails loudly instead of spinning.
"""
function _inline_observed(expr, subs; maxiter::Int = 12)
    isempty(subs) && return expr
    e = expr
    for _ in 1:maxiter
        e2 = Symbolics.substitute(e, subs)
        isequal(e2, e) && return e
        e = e2
    end
    throw(ArgumentError(
        "eliminated-variable substitution did not reach a fixed point in " *
        "$maxiter passes; the model's observed equations may be cyclic"))
end

"""
    _symbolic_dynamics(model) -> (xs, f, sys)

The MTK system's unknowns and the right-hand sides `ẋ = f(x)`, ordered to
match `state_names(model)`.

VERIFIES THE ORDERING rather than trusting it. `equations(sys)` is not
promised to come back in the same order as `unknowns(sys)`, and this whole
package exists downstream of a state-ordering contract — silently pairing
`ẋ₃` with `x₇` would produce a plausible full-rank answer about a system
that does not exist.
"""
function _symbolic_dynamics(model::AbstractModel)
    hasproperty(model, :sys) || throw(ArgumentError(
        "symbolic analysis needs a model that still carries its MTK `System`. " *
        "$(nameof(typeof(model))) has no `sys` field — a BakedModel has been " *
        "compiled past its symbolic form. Use the symbolic model variant " *
        "(HovorkaModel/BergmanModel/UVAPadovaModel), or `lie_observability` " *
        "for the numeric path."))
    sys = getproperty(model, :sys)
    xs = ModelingToolkit.unknowns(sys)
    got = Symbol[var_symbol(v) for v in xs]
    want = state_names(model)
    got == want || throw(ArgumentError(
        "MTK unknowns order $got does not match state_names $want; the " *
        "analysis would pair each derivative with the wrong state"))

    n = length(xs)
    f = Vector{Any}(undef, n)
    filled = falses(n)
    for eq in ModelingToolkit.equations(sys)
        lhs = Symbolics.unwrap(eq.lhs)
        SymbolicUtils.iscall(lhs) || continue
        op = SymbolicUtils.operation(lhs)
        op isa Symbolics.Differential || continue
        v = only(SymbolicUtils.arguments(lhs))
        i = findfirst(==(var_symbol(v)), want)
        i === nothing && continue
        f[i] = Symbolics.unwrap(eq.rhs)
        filled[i] = true
    end
    all(filled) || throw(ArgumentError(
        "no differential equation found for state(s) " *
        "$(want[.!filled]) in $(nameof(typeof(model)))'s system"))
    osubs = _observed_substitutions(sys)
    f = Any[_inline_observed(fi, osubs) for fi in f]
    return (xs, f, sys)
end

"""
    _symbolic_observable(model, sym) -> symbolic expression

The observable as an expression in the model's unknowns: the state itself
when `sym` is a state, otherwise its definition from
`trace.eliminated_defs`.

Reading `eliminated_defs` rather than reproducing the algebra is the point.
Hovorka's `G_t ~ Q1/(V_G·BW)` is already transcribed twice in this package
— once in the model equations and once by hand in `observable_value` — and
those two silently disagreed at one time. A third transcription here would
be a third thing to keep in sync.
"""
function _symbolic_observable(model::AbstractModel, sym::Symbol, xs)
    i = findfirst(==(sym), state_names(model))
    i === nothing || return Symbolics.unwrap(xs[i])
    tr = hasproperty(model, :trace) ? getproperty(model, :trace) : nothing
    if tr !== nothing && haskey(tr.eliminated_defs, sym)
        return Symbolics.unwrap(tr.eliminated_defs[sym].rhs)
    end
    throw(ArgumentError(
        "observable :$sym is neither a state of $(nameof(typeof(model))) nor " *
        "an eliminated variable with a recorded definition; " *
        "eliminated_defs has $(tr === nothing ? Symbol[] : sort(collect(keys(tr.eliminated_defs))))"))
end

"""
    _numeric_substitution(model, sys, xs, x, u, d, t; overrides) -> Dict

Symbol-to-number map for evaluating a symbolic expression at an operating
point: unknowns from `x`, inputs from `u`/`d`, everything else from the
system's declared defaults overlaid with the model's `patient_params` and
then with `overrides`.

The precedence is the same one `param_vector` uses on the baked path
(inputs, then patient overrides, then defaults), so the symbolic and baked
analyses evaluate the same model rather than two models that agree by
coincidence.
"""
function _numeric_substitution(model::AbstractModel, sys, xs,
                               x::AbstractVector{<:Real},
                               u::AbstractVector{<:Real},
                               d::AbstractVector{<:Real}, t::Real;
                               overrides::AbstractDict = Dict{Symbol,Float64}())
    subs = Dict{Any,Any}()

    # Parameter values, in the same precedence order `param_vector` uses on
    # the baked path: explicit overrides, then the model's patient_params,
    # then the default declared on the symbolic parameter itself.
    #
    # Read per-parameter via `getdefault` rather than from a system-wide
    # defaults dict: this MTK build exposes no `defaults(sys)`, and the
    # per-variable metadata is where the value actually lives anyway.
    byname = Dict{Symbol,Float64}()
    pp = effective_patient_params(model)
    for k in propertynames(pp)
        v = getproperty(pp, k)
        v isa Number && (byname[k] = Float64(v))
    end
    for (k, v) in overrides; byname[Symbol(k)] = Float64(v); end
    for (j, nm) in pairs(control_input_names(model))
        j <= length(u) && (byname[nm] = Float64(u[j]))
    end
    for (j, nm) in pairs(disturbance_input_names(model))
        j <= length(d) && (byname[nm] = Float64(d[j]))
    end

    unresolved = Symbol[]
    for prm in ModelingToolkit.parameters(sys)
        nm = var_symbol(prm)
        if haskey(byname, nm)
            subs[Symbolics.unwrap(prm)] = byname[nm]
        elseif ModelingToolkit.hasdefault(prm)
            dv = ModelingToolkit.getdefault(prm)
            dv isa Number ? (subs[Symbolics.unwrap(prm)] = Float64(dv)) : push!(unresolved, nm)
        else
            push!(unresolved, nm)
        end
    end
    isempty(unresolved) || throw(ArgumentError(
        "no numeric value for parameter(s) $(unique(unresolved)) of " *
        "$(nameof(typeof(model))): absent from patient_params, from the " *
        "inputs, and carrying no symbolic default. Pass them as " *
        "`param_overrides = Dict(:name => value, ...)`."))

    for (i, v) in pairs(xs)
        subs[Symbolics.unwrap(v)] = Float64(x[i])
    end
    subs[Symbolics.unwrap(ModelingToolkit.get_iv(sys))] = Float64(t)

    # ── DERIVED PARAMETERS ───────────────────────────────────────────────
    #
    # `parameters(sys)` IS NOT THE WHOLE STORY. `structural_simplify` leaves
    # some parameters in the equations without listing them: Hovorka
    # declares `@parameters kb1 = (ka1*S_IT)`, and `kb1` appears in
    # `D(x1) ~ -ka1*x1 + kb1*I_t` while being absent from the 18 names
    # `parameters(sys)` returns.
    #
    # The loop above therefore never substituted it, and neither did
    # `param_overrides` — because overrides are only consulted INSIDE that
    # loop. That is why supplying `Dict(:kb1 => ka1*S_IT)` had no effect and
    # the error kept naming `:kb1`: the remedy the message recommended could
    # not reach the symbol it was about.
    #
    # Symptom: `symbolic_lie_observability` worked at order 1, where `x1` is
    # not yet reached, and failed from order 2 on Hovorka. Bergman has no
    # derived parameters, which is why the symbolic path was "verified on
    # Bergman only".
    #
    # RESOLVED FROM THE SYMBOLIC DEFAULT, RECURSIVELY, because a default may
    # itself reference parameters (`kb1 = ka1*S_IT` needs both). Iterated to
    # a fixed point rather than once, and bounded so a cyclic default
    # terminates instead of hanging.
    derived = Dict{Any,Any}()
    for eq in ModelingToolkit.equations(sys)
        for v in Symbolics.get_variables(eq.rhs)
            uv = Symbolics.unwrap(v)
            (haskey(subs, uv) || haskey(derived, uv)) && continue
            ModelingToolkit.hasdefault(v) || continue
            derived[uv] = ModelingToolkit.getdefault(v)
        end
    end
    for _ in 1:10
        isempty(derived) && break
        progressed = false
        for (k, expr) in collect(derived)
            val = Symbolics.substitute(expr, subs)
            n = Symbolics.value(Symbolics.simplify(val))
            if n isa Number
                subs[k] = Float64(n); delete!(derived, k); progressed = true
            end
        end
        progressed || break
    end
    isempty(derived) || @warn(
        "derived parameter(s) left unresolved after substitution; their " *
        "defaults reference symbols with no numeric value. The symbolic " *
        "path will report them as unresolved downstream.",
        unresolved = [var_symbol(k) for k in keys(derived)])

    return subs
end

"""
    _eval_symbolic(expr, subs, what) -> Float64

Numeric value of a fully-substituted symbolic expression.

THREE LAYERS, because "substituted" and "is a Julia number" are not the
same thing. `Symbolics.value` unwraps a `Num`, but a variable-free
expression tree does not necessarily constant-fold on substitution — a
quotient or a nested call can come back as a `BasicSymbolic` holding only
literals. Testing `isa Number` alone then reports "did not reduce" for an
expression with nothing left to reduce, and the leftover-symbol list comes
back EMPTY, which is a confusing way to say "it folded fine, I just could
not tell".

So: unwrap, then simplify, then — only if no free variables remain —
compile and call it. The error is reserved for genuinely unresolved
symbols, and prints the expression when it cannot classify the failure.
"""
function _eval_symbolic(expr, subs, what::String)
    v = Symbolics.value(Symbolics.substitute(expr, subs))
    v isa Number && return Float64(v)

    v2 = Symbolics.value(Symbolics.simplify(v))
    v2 isa Number && return Float64(v2)

    leftover = unique(Symbol[var_symbol(g) for g in Symbolics.get_variables(v2)])
    if isempty(leftover)
        # Variable-free but unfolded. Compile it and call it; this is exact,
        # not a numerical fallback.
        try
            fn = Symbolics.build_function(v2, Symbolics.Num[]; expression = Val(false))
            return Float64(Base.invokelatest(fn, Float64[]))
        catch err
            throw(ArgumentError(
                "$what substituted to a variable-free expression that could " *
                "neither be folded nor compiled: $(first(string(v2), 200))\n" *
                "underlying error: $(first(sprint(showerror, err), 200))"))
        end
    end
    throw(ArgumentError(
        "$what did not reduce to a number; unresolved symbol(s) $leftover. " *
        "Supply them via `param_overrides = Dict(:name => value, ...)`."))
end

"""
    symbolic_lie_observability(model, x; u, d, t, observables, order, rtol,
                               scale, max_chars, param_overrides) -> RankAnalysis

Observability rank condition \\cite{hermannKrenerNonlinear1977} with EXACT
derivatives, from the model's MTK system.

The difference from `lie_observability` is what a verdict is worth. There
is no differencing error here, so reaching full rank is a CERTIFICATE of
local weak observability rather than a number that survived three nested
finite differences. The price is expression swell: each Lie derivative is
differentiated and simplified symbolically, and `MAX_SYMBOLIC_EXPR_CHARS`
aborts the recursion when it stops being tractable.

`detail.path` is `:symbolic`, and `detail.order` says how far it actually
got. A `:full` verdict at any order is conclusive — extra rows cannot
reduce rank. `:deficient` requires having reached `n-1`; short of that the
verdict is `:inconclusive`, exactly as on the numeric path.
"""
# MOVED to ext/IGCSymbolicExt.jl (2026-08-21). The implementation calls
# ModelingToolkit.observed / .unknowns and Symbolics.substitute, so it
# cannot live in a core that must compile without either.
#
# The generic is declared HERE so the extension supplies a METHOD on the
# exported name, and `observability(...; method = :symbolic)` dispatches
# to it when ModelingToolkit is loaded and raises a MethodError naming the
# argument types when it is not.
#
# The LINEAR paths (:pbh, :kalman_rank_observability, the two Gramians)
# stay in the core: they need only A and C from linearize_model, which has
# no symbolic dependency at all.
"""
    symbolic_lie_observability(model, x; u, d, t, order)

Nonlinear observability rank condition by EXACT symbolic differentiation.
Implemented in ext/IGCSymbolicExt.jl — `using ModelingToolkit`.
"""

# src/estimation/ukf.jl
#
# Sigma-point construction and the spread guard:  tex/main.tex [TEX:ukf]
#
# Unscented Kalman Filter. Same Q/R dimensioning as EKF, plus
# sigma-point spread parameters. The predict/update recursion itself
# (step_estimator's body) is still a STUB.
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@julierUnscented2004]  the canonical UKF reference; the scaled
#                           sigma-point weights and the alpha/beta/kappa
#                           parameterisation implemented below are from
#                           here. Cite this for the algorithm itself.
#   [@murataNormalized2013] normalized UKF variants, if the covariance
#                           conditioning issues the jitter guard patches
#                           turn out to need a structural fix
#   [@eberleUnscented2011]  a UKF applied to plasma insulin estimation —
#                           the closest in-domain precedent

"""
    UKFConfig{M<:AbstractModel} <: AbstractEstimator

    model :: M                — the model this generates sigma points around; must satisfy is_design_capable
    Q     :: Matrix{Float64}  — process noise covariance, n_states × n_states
    R     :: Matrix{Float64}  — measurement noise covariance, n_sensed × n_sensed
    α, β, κ :: Float64        — sigma-point spread/weighting parameters (Julier/Uhlmann)
    jitter  :: Float64        — diagonal regularization added before each Cholesky

ASCII ALIASES. Nothing here requires typing Unicode. The constructor
accepts `alpha`, `beta`, and `kappa` (or `k`) as keyword arguments, and
the fields are readable as `cfg.alpha`, `cfg.beta`, `cfg.kappa`, `cfg.k`.
Supplying a parameter under both spellings is an error rather than a
silent precedence rule. See src/ascii_aliases.jl.

Q/R dimensions validated the same way as EKFConfig, via `validate_qr_dims`.

DEFAULT α CORRECTED (was a real bug): this previously defaulted to
`α=1e-3`, the common textbook value — which is catastrophic at Hovorka's
`n=10`. Worked arithmetic, since it's easy to underestimate how bad:

    α=1e-3, κ=0, n=10  ->  λ = α²(n+κ) − n = −9.99999
                            n+λ = 1.0e−5          (sigma-point spread factor)
                            Wm[1] = −999,999      Wm[i] = 5.0e+4

Sigma points collapse to ~0.003 from the mean while weights blow up five
to six orders of magnitude, so the covariance reconstruction becomes a
difference of enormous nearly-cancelling terms — `P_pred` loses all
precision and typically goes non-positive-definite within a few ticks,
whereupon the Cholesky throws. `α=1e-3` is sane for n≈2–3 and wrong here.

    α=1.0, κ=0, n=10   ->  λ = 0, n+λ = 10, Wm[1] = 0, Wm[i] = 0.05

`α=1.0` is therefore the default. `κ=3−n` (with α=1) is the other
standard choice and is also well-conditioned (n+λ = 3) — switch if you
want nonzero central weight.
"""
struct UKFConfig{M<:AbstractModel} <: AbstractEstimator
    model::M
    sensor::SensorModel   # retained so the measurement ordering R was built
                          # against (sensed_names) is available at step time —
                          # the constructor previously took `sensor` only to
                          # validate dimensions and then discarded it, which is
                          # why the update step had to guess an ordering from
                          # `collect(keys(y))`.
    Q::Matrix{Float64}
    R::Matrix{Float64}
    α::Float64
    β::Float64
    κ::Float64
    jitter::Float64
end

function UKFConfig(model::M, sensor::SensorModel, Q::Matrix{Float64}, R::Matrix{Float64};
                   α = nothing, alpha = nothing,
                   β = nothing, beta = nothing,
                   κ = nothing, kappa = nothing, k = nothing,
                   jitter::Real = 1e-9) where {M<:AbstractModel}
    # ASCII aliases: nothing here ever requires typing a Unicode character.
    # See src/ascii_aliases.jl for the rationale and the property-access
    # equivalents (`cfg.alpha` reads `cfg.α`).
    kappa_ascii = if kappa !== nothing && k !== nothing
        throw(ArgumentError("both `kappa` and `k` were supplied; they are aliases for κ — pass only one."))
    elseif kappa !== nothing
        kappa
    else
        k
    end
    α = resolve_ascii_kwarg(α, alpha, 1.0, "α", "alpha")
    β = resolve_ascii_kwarg(β, beta, 2.0, "β", "beta")
    κ = resolve_ascii_kwarg(κ, kappa_ascii, 0.0, "κ", "kappa (or k)")
    jitter = Float64(jitter)

    validate_qr_dims(model, sensor, Q, R)
    n = size(Q, 1)
    λ = α^2 * (n + κ) - n
    n + λ > 0 || throw(ArgumentError(
        "UKF sigma-point spread factor (n+λ) = $(n + λ) is not positive for α=$α, κ=$κ, n=$n — " *
        "the Cholesky of (n+λ)·P requires it. Try α=1.0, κ=0.0."))
    # The positivity check above is necessary but NOT sufficient: α=1e-3,
    # κ=0, n=10 gives n+λ = 1e-5, which is positive yet catastrophic (central
    # weight ≈ -1e6). Warn on that band rather than silently producing a
    # filter that degrades over tens of ticks.
    if n + λ < 0.1
        @warn "UKF sigma-point spread factor (n+λ) is very small; the filter " *
              "is likely to lose precision and may produce a " *
              "non-positive-definite covariance." α κ n λ spread = (n + λ) central_weight = (λ / (n + λ))
    end
    UKFConfig{M}(model, sensor, Q, R, α, β, κ, jitter)
end

"""
    UKFState

Same shape as EKFState — belief mean/covariance. Sigma points themselves
are regenerated each step from (x̂, P), not stored between ticks.
"""
struct UKFState
    x̂::Vector{Float64}
    P::Matrix{Float64}
end

belief_mean(s::UKFState) = s.x̂
belief_covariance(s::UKFState) = s.P

"""
    step_estimator(cfg::UKFConfig, state::UKFState, u_reported::Dict{Symbol,Float64},
                   y::SensorReading, ctx::TickContext)
        -> (x̂::Vector{Float64}, new_state::UKFState)

Textbook Julier/Uhlmann UKF against the canonical `TickContext` signature.
`ctx.t` is the START of the interval being predicted across and
`u_reported` is what was applied over it, so `ctx.d_forecast(ctx.t)` gives
the disturbance that acted over the same interval — insulin and meal
inputs are consistently lagged.

ASSUMPTION (not settled in design discussion): the disturbance forecast is
the ANNOUNCED meal rate the true simulation also uses — i.e. this UKF
assumes announced meals, the standard baseline in published closed-loop
insulin work. An unannounced-meal estimator needs a materially different
design. Uses `u_reported`, never `u_actual`, consistent with the
actual/reported split.

Sigma points are generated from `(x̂, P)` and propagated through `advance`
(the expensive part — `2n+1` ODE solves), then a SECOND draw from the
predicted `(x_pred, P_pred)` feeds the measurement step, standard practice
to avoid folding process-noise-inflated covariance into the measurement
points. The second draw is cheap: `observable_value` is a lookup or
algebraic expression, not another solve.

Measurement ordering comes from `y.fresh`, which `measure` builds in
`sensed_names(cfg.sensor)` order — matching the ordering `R` was built
against, and NOT `collect(keys(...))`, whose `Dict` order is unspecified
and could silently transpose `R` once more than one sensor exists. When
only a subset is fresh, `fresh_indices` selects the corresponding rows and
columns of `R`.

If NOTHING is fresh this tick the update is skipped entirely and the
predicted `(x_pred, P_pred)` is returned. Correcting against a held value
would condition on the same observation on every tick between samples,
contracting `P` geometrically and producing a confident, wrong filter —
silently, since the trace still looks plausible.

Numerical safeguards: `cfg.jitter` is added to the diagonal before each
Cholesky, and `P` is re-symmetrized after the update. Combined with the
corrected `α` default (see `UKFConfig`), this is what keeps
`cholesky(Symmetric(·))` from failing after a few dozen ticks at n=10.
"""
function step_estimator(cfg::UKFConfig, state::UKFState, u_reported::Dict{Symbol,Float64},
                         y::SensorReading, ctx::TickContext)
    n = length(state.x̂)
    α, β, κ = cfg.α, cfg.β, cfg.κ
    λ = α^2 * (n + κ) - n

    Wm = fill(1.0 / (2 * (n + λ)), 2n + 1)
    Wc = copy(Wm)
    Wm[1] = λ / (n + λ)
    Wc[1] = λ / (n + λ) + (1 - α^2 + β)

    function sigma_points(x̂::Vector{Float64}, P::Matrix{Float64})
        # NOTE: `+` and `*`, NOT `.+`/`.*`, with UniformScaling — broadcasting
        # over a UniformScaling (`A .+ I`) is not supported in Julia and
        # errors; `A + λ*I` is the defined operation. This was a genuine bug
        # in the first draft of this file.
        M = Symmetric((n + λ) .* P + cfg.jitter * LinearAlgebra.I)
        L = cholesky(M).L
        pts = Vector{Vector{Float64}}(undef, 2n + 1)
        pts[1] = x̂
        for i in 1:n
            pts[i+1]   = x̂ .+ L[:, i]
            pts[i+1+n] = x̂ .- L[:, i]
        end
        return pts
    end

    # --- predict across [ctx.t, ctx.t + ctx.dt] ---
    # Positional per the model's own input lists — no channel name appears here.
    u_prev = input_vector(control_input_names(cfg.model), u_reported)
    d_prev = ctx.d_forecast(ctx.t)
    pts = sigma_points(state.x̂, state.P)
    # EnsembleProblem-backed: one problem built for the shared parameters,
    # u0 varied across the 2n+1 trajectories. Amortizes the parameter-map
    # allocation that a per-sigma-point `advance` loop repeats, and lets
    # `ctx.ensemble_alg` thread the propagation when the policy allows.
    propagated = propagate_ensemble(cfg.model, pts, u_prev, d_prev, ctx.t, ctx.dt;
                                     ensemble_alg = ctx.ensemble_alg)
    x_pred = sum(Wm[i] .* propagated[i] for i in 1:2n+1)
    P_pred = sum(Wc[i] .* (propagated[i] .- x_pred) * (propagated[i] .- x_pred)' for i in 1:2n+1) .+ cfg.Q

    # --- update ---
    # Predict-only when nothing was freshly sampled this tick. Running the
    # correction against a HELD value would condition on the same
    # observation repeatedly, contracting P geometrically and driving the
    # innovation to zero artificially. See SensorReading.
    if !has_fresh(y)
        return x_pred, UKFState(x_pred, Matrix(Symmetric(P_pred)))
    end

    pts2 = sigma_points(x_pred, Matrix(Symmetric(P_pred)))
    syms = y.fresh                       # already in sensed_names order
    ridx = fresh_indices(cfg.sensor, y)  # matching rows/cols of the full R
    R = cfg.R[ridx, ridx]
    Y = [[observable_value(cfg.model, sym, χ) for sym in syms] for χ in pts2]
    y_pred = sum(Wm[i] .* Y[i] for i in 1:2n+1)
    Pyy = sum(Wc[i] .* (Y[i] .- y_pred) * (Y[i] .- y_pred)' for i in 1:2n+1) .+ R
    Pxy = sum(Wc[i] .* (pts2[i] .- x_pred) * (Y[i] .- y_pred)' for i in 1:2n+1)

    K = Pxy / Pyy
    y_actual = [y[sym] for sym in syms]
    x_new = x_pred .+ K * (y_actual .- y_pred)
    P_new = Matrix(Symmetric(P_pred .- K * Pyy * K'))

    return x_new, UKFState(x_new, P_new)
end

"""
    UKFConfig(model, sensor; kwargs...)

Two-argument form: `Q` and `R` come from the TUNED noise scales for
this model when the registry has an entry, and from `scaled_covariance`
fallbacks otherwise. See `tuned_qr` for why the scaled constructor is
not optional. An explicit `Q`/`R` still wins.
"""
function UKFConfig(model::AbstractModel, sensor::SensorModel; kwargs...)
    Q, R = tuned_qr(:ukf, model, sensor)
    return UKFConfig(model, sensor, Q, R; kwargs...)
end

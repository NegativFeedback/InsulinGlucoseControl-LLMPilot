# src/estimation/fie.jl
#
# Full Information Estimation: the same batch MAP fit as MHE, but over
# the ENTIRE measurement history rather than a sliding window — MHE is
# precisely FIE truncated to a fixed horizon so it stays tractable.
#
# Same single-shooting, deterministic formulation and the same caveats as
# mhe.jl; see that file's header, which documents the restriction and the
# multiple-shooting upgrade path. `chunk_size` caps how much history is
# retained, since unbounded FIE grows without limit and eventually
# dominates runtime — with `chunk_size` reached, this becomes MHE with a
# long horizon, which is the honest description of what any practical
# "FIE" implementation actually is.
# ── LITERATURE ───────────────────────────────────────────────────────
#   [@allanLyapunovlike2019]  a Lyapunov-like function for full
#                             information estimation — the stability
#                             result FIE is worth implementing for, and
#                             the reason FIE is the reference against
#                             which MHE's horizon truncation is judged
#   [@raoConstrained2003]     the constrained-estimation framing FIE and
#                             MHE share

"""
    FIEConfig{M<:AbstractModel} <: AbstractEstimator

    model          :: M                — model the batch fit is performed against
    sensor         :: SensorModel      — canonical measurement ordering (matches R)
    Q              :: Matrix{Float64}  — retained for interface symmetry; unused by the
                                         single-shooting formulation (see mhe.jl header)
    R              :: Matrix{Float64}  — measurement noise covariance
    chunk_size     :: Int              — maximum retained history length
    arrival_weight :: Matrix{Float64}  — weight on deviation from the initial prior
    max_iters      :: Int              — inner optimizer iteration cap
"""
struct FIEConfig{M<:AbstractModel} <: AbstractEstimator
    model::M
    sensor::SensorModel
    Q::Matrix{Float64}
    R::Matrix{Float64}
    chunk_size::Int
    arrival_weight::Matrix{Float64}
    max_iters::Int
end

function FIEConfig(model::M, sensor::SensorModel, Q::Matrix{Float64}, R::Matrix{Float64},
                    chunk_size::Int; arrival_weight::Union{Nothing,Matrix{Float64}} = nothing,
                    max_iters::Int = 200) where {M<:AbstractModel}
    validate_qr_dims(model, sensor, Q, R)
    chunk_size > 0 || throw(ArgumentError("chunk_size must be positive, got $(chunk_size)"))
    Π = arrival_weight === nothing ? Matrix(1.0 * LinearAlgebra.I, size(Q)...) : arrival_weight
    size(Π) == size(Q) || throw(DimensionMismatch(
        "arrival_weight is $(size(Π)) but must match Q's $(size(Q))"))
    FIEConfig{M}(model, sensor, Q, R, chunk_size, Π, max_iters)
end

"""
    FIEState

    x̂        :: Vector{Float64}
    x_prior  :: Vector{Float64}                 — the ORIGINAL initial-condition prior, held fixed
    u_history:: Vector{Dict{Symbol,Float64}}
    y_history:: Vector{Dict{Symbol,Float64}}
    t_start  :: Float64
"""
struct FIEState
    x̂::Vector{Float64}
    x_prior::Vector{Float64}
    u_history::Vector{Dict{Symbol,Float64}}
    y_history::Vector{Dict{Symbol,Float64}}
    t_start::Float64
end

FIEState(x0::Vector{Float64}, t0::Float64 = 0.0) =
    FIEState(copy(x0), copy(x0), Dict{Symbol,Float64}[], Dict{Symbol,Float64}[], t0)

belief_mean(s::FIEState) = s.x̂

"""
    step_estimator(cfg::FIEConfig, state::FIEState, u_reported, y, ctx) -> (x̂, new_state)

Refits the initial state against the whole retained history each tick.

Unlike MHE, the prior anchor stays at the ORIGINAL initial condition for
as long as history fits within `chunk_size` — that is what makes this
"full information" rather than windowed. Once `chunk_size` is exceeded the
oldest records are dropped and the anchor advances, at which point the
distinction from MHE is only one of horizon length.

Cost grows linearly in retained history per objective evaluation, and the
optimizer performs many evaluations per tick, so this is by a wide margin
the most expensive estimator in the package.
"""
function step_estimator(cfg::FIEConfig, state::FIEState, u_reported::Dict{Symbol,Float64},
                         y::SensorReading, ctx::TickContext)
    u_hist = vcat(state.u_history, [u_reported])
    # NOTE (staleness): see the equivalent note in estimation/mhe.jl — FIE
    # accumulates the full history and needs the same per-tick fresh mask.
    y_hist = vcat(state.y_history, [y.values])
    t_start = state.t_start
    x_prior = state.x_prior

    while length(u_hist) > cfg.chunk_size
        x_prior = advance(cfg.model, x_prior, input_vector(control_input_names(cfg.model), u_hist[1]),
                           ctx.d_forecast(t_start), t_start, ctx.dt)
        popfirst!(u_hist)
        popfirst!(y_hist)
        t_start += ctx.dt
    end

    obj = _horizon_objective(cfg.model, cfg.sensor, cfg.R, cfg.arrival_weight,
                              x_prior, u_hist, y_hist, t_start, ctx.dt, ctx.d_forecast)
    res = Optim.optimize(obj, x_prior, Optim.NelderMead(),
                          Optim.Options(iterations = cfg.max_iters))
    x_0 = Optim.minimizer(res)

    xk = x_0
    tk = t_start
    for k in eachindex(u_hist)
        xk = advance(cfg.model, xk, input_vector(control_input_names(cfg.model), u_hist[k]), ctx.d_forecast(tk), tk, ctx.dt)
        tk += ctx.dt
    end

    return xk, FIEState(xk, x_prior, u_hist, y_hist, t_start)
end

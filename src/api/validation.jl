# src/api/validation.jl
#
# THE single validation layer. Both user-facing routes — native
# (Julia/Python) and C/MATLAB — funnel through the functions here.
#
# ── WHY VALIDATION IS SHARED AND MARSHALLING IS NOT ──────────────────
#
# The obvious reading of "two routes, each type-checked" is two validation
# implementations. That is the version that rots: the C path starts
# accepting a horizon of 0 that the Julia path rejects, and now there are
# two specifications of what the package accepts, differing in ways nobody
# wrote down. Every divergence is a bug that only manifests on one route.
#
# So the split is by RESPONSIBILITY, not by route:
#
#   C / MATLAB   ──► marshal (Ptr, len → Vector)  ──┐
#                                                    ├─► validate ─► core
#   Python/Julia ──► marshal (near-identity)     ──┘
#
# Marshalling is representation conversion and is necessarily per-route:
# `Ptr{Cdouble}` plus a length is a different thing from a `Vector{Float64}`
# and there is no way to unify them. Validation is semantics — is this
# horizon positive, is this covariance the right shape, does this model
# support what is being asked of it — and there is exactly one right answer
# per question, so there is exactly one implementation.
#
# The C route additionally wraps everything in a try/catch that converts
# exceptions to error codes, because a Julia exception must never unwind
# across a C frame. That is genuinely per-route and lives in c_abi.jl.
#
# Note the package already validates internally at construction time
# (`validate_qr_dims`, `assert_design_capable`, `assert_dimensionality`).
# This layer does not replace those. It is the user-surface check: it runs
# BEFORE anything is constructed, so a bad C call gets a clean error code
# rather than a Julia stack trace from three layers down.

"""
    ValidationError

Raised by this layer for a malformed user-surface call. Distinct from the
package's internal `ArgumentError`s so the C adapter can map user error
(caller's fault, code `IGC_ERR_INVALID_ARGUMENT`) separately from an
internal failure (our fault, `IGC_ERR_INTERNAL`). Without that distinction
a C caller cannot tell "you passed nonsense" from "we have a bug".
"""
struct ValidationError <: Exception
    argument::Symbol
    message::String
end

Base.showerror(io::IO, e::ValidationError) =
    print(io, "ValidationError(", e.argument, "): ", e.message)

_verr(arg::Symbol, msg::AbstractString) = throw(ValidationError(arg, msg))

"""
    validate_state_vector(x, model) -> Vector{Float64}

Length must match `state_names(model)`, all entries finite. Returns a
canonical `Vector{Float64}`.

Finiteness is checked at the surface rather than left to the solver: a NaN
entering here surfaces as "argument x contains NaN at index 4", whereas the
same NaN reaching the integrator surfaces as a solver convergence failure
several layers down, which is a much worse diagnostic for someone calling
from MATLAB.
"""
function validate_state_vector(x, model)
    n = length(state_names(model))
    length(x) == n || _verr(:x, "expected $n states for $(typeof(model)), got $(length(x))")
    xv = Vector{Float64}(undef, n)
    for i in 1:n
        xi = Float64(x[i])
        isfinite(xi) || _verr(:x, "non-finite value at index $i ($(x[i]))")
        xv[i] = xi
    end
    return xv
end

"""
    validate_timestep(dt) -> Float64

Strictly positive and finite.
"""
function validate_timestep(dt)
    dtf = Float64(dt)
    isfinite(dtf) || _verr(:dt, "dt must be finite, got $dt")
    dtf > 0 || _verr(:dt, "dt must be strictly positive, got $dt")
    return dtf
end

"""
    validate_insulin_rate(u; max_rate = 100.0) -> Float64

Non-negative, finite, and below a sanity ceiling.

The ceiling is deliberately loose and is NOT a safety constraint — it
catches unit confusion, which is the realistic failure here. A basal of
0.8 U/min instead of 0.8 U/h is ~40x physiological and produces plausible
looking output; that class of error is exactly what a surface check should
catch and an internal one will not.
"""
function validate_insulin_rate(u; max_rate::Float64 = 100.0)
    uf = Float64(u)
    isfinite(uf) || _verr(:u, "insulin rate must be finite, got $u")
    uf >= 0 || _verr(:u, "insulin rate must be non-negative, got $u")
    uf <= max_rate || _verr(:u,
        "insulin rate $uf exceeds the sanity ceiling of $max_rate. This is a " *
        "unit-confusion guard, not a clinical limit — check U/min versus U/h.")
    return uf
end

"""
    validate_disturbance_rate(d) -> Float64

Finite and non-negative.
"""
function validate_disturbance_rate(d)
    df = Float64(d)
    isfinite(df) || _verr(:d, "disturbance rate must be finite, got $d")
    df >= 0 || _verr(:d, "disturbance rate must be non-negative, got $d")
    return df
end

"""
    validate_horizon(n; name = :horizon) -> Int

Positive integer.
"""
function validate_horizon(n; name::Symbol = :horizon)
    ni = Int(n)
    ni > 0 || _verr(name, "$name must be a positive integer, got $n")
    return ni
end

"""
    validate_covariance(M, n; name = :Q) -> Matrix{Float64}

Square, correctly sized, finite, symmetric to tolerance. Positive
definiteness is NOT checked here — that is the estimator's business and it
already does it at construction (`validate_qr_dims`). Duplicating it would
be exactly the drift this layer exists to prevent.
"""
function validate_covariance(M, n::Int; name::Symbol = :Q)
    size(M) == (n, n) || _verr(name, "expected $(n)x$(n), got $(size(M))")
    Mf = Matrix{Float64}(M)
    all(isfinite, Mf) || _verr(name, "contains non-finite entries")
    maximum(abs.(Mf .- Mf')) <= 1e-8 * max(1.0, maximum(abs.(Mf))) ||
        _verr(name, "not symmetric to tolerance")
    return Mf
end

"""
    validate_model_capability(model; simulator = false, design = false)

Checks the trait requirements the call implies. Wraps the package's own
capability assertions so the user surface reports them as
`ValidationError` (mappable to a C error code) rather than letting an
internal `ArgumentError` escape with a different meaning.
"""
function validate_model_capability(model; simulator::Bool = false, design::Bool = false)
    if simulator && !is_simulator_capable(model)
        _verr(:model, "$(typeof(model)) is not simulator-capable but the call requires it")
    end
    if design && !is_design_capable(model)
        _verr(:model, "$(typeof(model)) is not design-capable but the call requires it")
    end
    return model
end

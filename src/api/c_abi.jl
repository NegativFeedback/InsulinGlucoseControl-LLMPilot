# src/api/c_abi.jl
#
# The C / MATLAB entry route. Marshals flat C types to canonical Julia
# types, runs the SAME validation as the native route (api/validation.jl),
# and converts every failure to an integer error code.
#
# ── THE THREE RULES THIS FILE EXISTS TO ENFORCE ──────────────────────
#
# 1. NO EXCEPTION CROSSES THE BOUNDARY. A Julia exception unwinding through
#    a C frame is undefined behaviour. Every entry point is wrapped in
#    try/catch that returns a code. This is the one part of the design that
#    genuinely cannot be shared with the native route, which throws.
#
# 2. NO RAW JULIA POINTER LEAVES THE BOUNDARY. Handing C a `Ptr` to a Julia
#    object means the GC can move or collect it while C holds it. Instead
#    objects live in a module-level registry and C gets an opaque `Int32`.
#    The registry is also what keeps them rooted.
#
# 3. THE CALLER OWNS OUTPUT MEMORY. Every function writes into a buffer the
#    caller allocated and sized. Nothing here allocates memory that C is
#    expected to free — that convention needs a matching free function per
#    allocation and is the usual source of cross-language leaks.
#
# ── STATUS (verified 2026-08-04) ──────────────────────────────────────
#
# WHAT WORKS: every function body below is correct and now covered by
# test/test_api.jl (31 tests). Handle registration, state count, advance,
# observable-by-name, argument validation, error-code conversion, and
# buffer-overflow rejection all behave as documented when called with real
# pointers.
#
# STATUS (corrected 2026-08-18 — the text here had been stale since
# 2026-08-05 and described three blockers that were already cleared. It
# caused the same wrong report three times, so the correction is recorded
# rather than silently overwritten):
#
#   * `Base.@ccallable` IS ENABLED, applied directly to each definition.
#     See the note at the foot of this file for why it is not a separate
#     forwarding block.
#   * `igc_model_create` EXISTS. The API is no longer a closed loop.
#   * CHANNEL GENERALITY IS SETTLED. `igc_advance_n` takes `u` and `d` as
#     ARRAYS with explicit `nu`/`nd`, validated against
#     `control_input_names` / `disturbance_input_names`. It was added
#     BEFORE ccallable was switched on, which is the right order: widening
#     a published signature is breaking, narrowing is worse.
#     `igc_advance` is retained as a single-channel convenience and
#     REFUSES on a multi-channel model — the scalar `advance` shim asserts
#     `nc == 1 && nd == 1` and throws naming the channels, so it cannot
#     silently use only the first.
#   * `build/build_library.jl` and `build/igc.h` exist.
#
# THE BUILD HAS BEEN EXECUTED, and the library agrees with Julia.
#
#   `create_library` runs (build/build_library.jl); the emitted .so exports
#   28 igc_ symbols, exactly matching build/igc.h. A C caller drives the
#   full path -- create, introspect, advance 72 steps, read an observable --
#   and lands on the same doubles as the Julia path, not merely close:
#   8.2986410596205271 from C against 8.298641059620527 from Julia after
#   6 simulated hours on Hovorka. That is one-off 6.3, settled 2026-08-23.
#
#   What that does NOT establish: no MATLAB caller has exercised the header,
#   and the .so has only been loaded on its build host. The multiversioned
#   cpu_target means it SHOULD load on any x86-64 baseline; that is an
#   argument from the emitted clones, not a measurement on another machine.
#
# Note also that a trimmed (small, standalone) build is not available while
# the live-symbolic path is in the dependency graph — ModelingToolkit does
# runtime code generation, which `--trim` prohibits. That is precisely what
# `BakedModel` plus `RK4Integrator` exists to sidestep: baked RHS, fixed
# step, no symbolic stack, no solver package.

# ── error codes ──────────────────────────────────────────────────────

"""ABI version. Bump the MINOR on additions, the MAJOR on any change to an
existing signature. Foreign callers should check this before anything else."""
const IGC_ABI_VERSION = "1.1.0"

const IGC_OK                  = Cint(0)
const IGC_ERR_INVALID_ARGUMENT = Cint(-1)   # caller's fault
const IGC_ERR_INVALID_HANDLE   = Cint(-2)
const IGC_ERR_BUFFER_TOO_SMALL = Cint(-3)
const IGC_ERR_INTERNAL         = Cint(-4)   # our fault — a bug, report it

# ── handle registry ──────────────────────────────────────────────────

const _HANDLES = Dict{Cint,Any}()
const _HANDLE_LOCK = ReentrantLock()
const _NEXT_HANDLE = Ref(Cint(1))

"""
    _register!(obj) -> Cint

Store a Julia object and return an opaque handle. The registry is what
keeps `obj` rooted for the GC — this is rule 2 above, not bookkeeping.
"""
function _register!(obj)
    lock(_HANDLE_LOCK) do
        h = _NEXT_HANDLE[]
        _NEXT_HANDLE[] = h + Cint(1)
        _HANDLES[h] = obj
        return h
    end
end

function _lookup(h::Cint)
    lock(_HANDLE_LOCK) do
        obj = get(_HANDLES, h, nothing)
        obj === nothing && throw(ValidationError(:handle, "no live object for handle $h"))
        return obj
    end
end

function _release!(h::Cint)
    lock(_HANDLE_LOCK) do
        haskey(_HANDLES, h) || return false
        delete!(_HANDLES, h)
        return true
    end
end

# ── last-error channel ───────────────────────────────────────────────
#
# An error code alone is not a diagnostic. C callers get a code from the
# call and can then pull the message. Stored per-task rather than globally
# so a threaded caller does not read another thread's error.

const _LAST_ERROR = Dict{UInt,String}()
const _ERR_LOCK = ReentrantLock()

_set_error!(msg::AbstractString) =
    lock(_ERR_LOCK) do
        _LAST_ERROR[objectid(current_task())] = String(msg)
    end

_get_error() =
    lock(_ERR_LOCK) do
        get(_LAST_ERROR, objectid(current_task()), "")
    end

"""
    _guard(f) -> Cint

Rule 1. Runs `f`, maps outcomes to codes, records the message.
`ValidationError` maps to `INVALID_ARGUMENT` and anything else to
`INTERNAL` — the distinction matters because it tells a C caller whether to
fix their call or file a bug.
"""
function _guard(f::Function)
    try
        v = f()
        _set_error!("")
        # PASS THROUGH A Cint RESULT. Entry points that return a BYTE COUNT
        # rather than a status (`igc_state_name`, and `igc_last_error_message`
        # which bypasses this guard entirely) were silently flattened to
        # IGC_OK = 0 by the original `return IGC_OK`. The caller then sliced
        # its output buffer to zero characters and got an empty string from a
        # correctly-filled buffer — the failure looked like a marshalling bug
        # in the caller. Anything that is not a Cint is a void entry point and
        # still reports IGC_OK.
        return v isa Cint ? v : IGC_OK
    catch err
        _set_error!(sprint(showerror, err))
        if err isa ValidationError
            return err.argument === :handle ? IGC_ERR_INVALID_HANDLE : IGC_ERR_INVALID_ARGUMENT
        else
            return IGC_ERR_INTERNAL
        end
    end
end

# ── entry points ─────────────────────────────────────────────────────

"""
    igc_last_error_message(buf::Ptr{Cchar}, buflen::Cint) -> Cint

Copies the calling task's last error into `buf`, NUL-terminated. Returns
the number of bytes written, or `IGC_ERR_BUFFER_TOO_SMALL`.
"""
Base.@ccallable function igc_last_error_message(buf::Ptr{Cchar}, buflen::Cint)::Cint
    msg = _get_error()
    bytes = Vector{UInt8}(codeunits(msg))
    n = length(bytes)
    n + 1 <= buflen || return IGC_ERR_BUFFER_TOO_SMALL
    GC.@preserve bytes unsafe_copyto!(Ptr{UInt8}(buf), pointer(bytes), n)
    unsafe_store!(Ptr{UInt8}(buf) + n, 0x00)
    return Cint(n)
end

"""
    igc_model_release(handle::Cint) -> Cint

Drop a registered object. Idempotent; releasing an unknown handle is an
`INVALID_HANDLE` error rather than a crash.
"""
Base.@ccallable function igc_model_release(handle::Cint)::Cint
    return _guard() do
        _release!(handle) || throw(ValidationError(:handle, "no live object for handle $handle"))
    end
end

"""
    igc_state_count(handle::Cint, out::Ptr{Cint}) -> Cint

Number of states. A C caller must be able to size its buffers before it can
call anything else, so this is the first call in any correct sequence.
"""
Base.@ccallable function igc_state_count(handle::Cint, out::Ptr{Cint})::Cint
    return _guard() do
        model = _lookup(handle)
        unsafe_store!(out, Cint(length(state_names(model))))
    end
end

"""
    igc_advance(handle, x, nx, u, d, t, dt, out) -> Cint

One plant step. `x` and `out` are caller-allocated arrays of `nx` doubles;
`out` may alias `x`.

Marshals, then hands off to the shared validation layer — the same checks
the native route runs, which is the whole point of the split.
"""
Base.@ccallable function igc_advance(handle::Cint, x::Ptr{Cdouble}, nx::Cint,
                      u::Cdouble, d::Cdouble, t::Cdouble, dt::Cdouble,
                      out::Ptr{Cdouble})::Cint
    return _guard() do
        model = _lookup(handle)
        n = length(state_names(model))
        nx == n || throw(ValidationError(:nx, "expected $n states, caller passed $nx"))
        xv = unsafe_wrap(Array, x, Int(nx); own = false)
        result = api_advance(model, xv, u, d, t, dt)
        for i in 1:n
            unsafe_store!(out, Cdouble(result[i]), i)
        end
    end
end

"""
    igc_observable(handle, name, x, nx, out) -> Cint

Read an observable by NUL-terminated name. Name rather than index because
index ordering is exactly the thing a cross-language caller gets wrong.
"""
Base.@ccallable function igc_observable(handle::Cint, name::Ptr{Cchar}, x::Ptr{Cdouble}, nx::Cint,
                         out::Ptr{Cdouble})::Cint
    return _guard() do
        model = _lookup(handle)
        sym = Symbol(unsafe_string(Ptr{UInt8}(name)))
        xv = unsafe_wrap(Array, x, Int(nx); own = false)
        unsafe_store!(out, Cdouble(api_observable(model, sym, xv)))
    end
end

"""
    igc_linearize(handle, x, nx, u, d, t, out) -> Cint

Continuous A = ∂f/∂x into a caller-allocated `nx*nx` buffer, COLUMN-MAJOR
(Julia, Fortran and MATLAB agree; C callers indexing row-major will get a
silent transpose, so this is stated rather than assumed).
"""
Base.@ccallable function igc_linearize(handle::Cint, x::Ptr{Cdouble}, nx::Cint,
                        u::Cdouble, d::Cdouble, t::Cdouble,
                        out::Ptr{Cdouble})::Cint
    return _guard() do
        model = _lookup(handle)
        xv = unsafe_wrap(Array, x, Int(nx); own = false)
        A = api_linearize(model, xv, u, d, t)
        k = 1
        for j in 1:size(A, 2), i in 1:size(A, 1)
            unsafe_store!(out, Cdouble(A[i, j]), k)
            k += 1
        end
    end
end

"""
    igc_version(buf::Ptr{Cchar}, buflen::Cint) -> Cint

Package version into `buf`, NUL-terminated. Returns bytes written or
`IGC_ERR_BUFFER_TOO_SMALL`.

A version query is the first thing a foreign caller needs and the last
thing anyone remembers to provide: without it a MATLAB script cannot tell
which ABI it loaded, and an ABI change becomes a silent wrong answer
instead of a check.
"""
Base.@ccallable function igc_version(buf::Ptr{Cchar}, buflen::Cint)::Cint
    v = IGC_ABI_VERSION
    bytes = Vector{UInt8}(codeunits(v))
    n = length(bytes)
    n + 1 <= buflen || return IGC_ERR_BUFFER_TOO_SMALL
    GC.@preserve bytes unsafe_copyto!(Ptr{UInt8}(buf), pointer(bytes), n)
    unsafe_store!(Ptr{UInt8}(buf) + n, 0x00)
    return Cint(n)
end

"""
    igc_model_create(name, param_names, param_values, nparams, out_handle) -> Cint

THE ENTRANCE. Construct a baked model by name and return a handle.

`name` is a NUL-terminated model name: `"hovorka"`, `"bergman"`,
`"uva_padova"`. `param_names` is a NUL-terminated COMMA-SEPARATED list of
patient-parameter names (`"BW,S_IT"`), and `param_values` an array of
`nparams` doubles in the same order. Pass `nparams = 0` and a NULL or
empty `param_names` for model defaults.

## Why comma-separated names and not `char**`

`Ptr{Ptr{Cchar}}` is the obvious C shape and is painful from MATLAB,
whose `calllib` marshals arrays of strings poorly and whose users would
have to build a cell array of `libpointer`s. A single delimited string
plus a parallel double array is trivially constructible from C, MATLAB,
Python and Fortran alike. The cost is parsing; the benefit is that every
target language can actually call it.

## Why this did not exist until 2026-08-05

Six `igc_*` functions were written and none created a handle —
`_register!` was internal and unexported, so a C caller could release a
handle and use a handle but never obtain one. The API was a closed loop
with no entrance, and nothing caught it because `src/api/` had no tests
at all.
"""
Base.@ccallable function igc_model_create(name::Ptr{Cchar}, param_names::Ptr{Cchar},
                           param_values::Ptr{Cdouble}, nparams::Cint,
                           out_handle::Ptr{Cint})::Cint
    return _guard() do
        name == C_NULL && throw(ValidationError(:name, "model name pointer is NULL"))
        mname = unsafe_string(Ptr{UInt8}(name))
        nparams >= 0 || throw(ValidationError(:nparams, "nparams must be >= 0, got $nparams"))

        pairs = Pair{Symbol,Float64}[]
        if nparams > 0
            param_names == C_NULL && throw(ValidationError(:param_names,
                "nparams = $nparams but param_names is NULL"))
            param_values == C_NULL && throw(ValidationError(:param_values,
                "nparams = $nparams but param_values is NULL"))
            keys_ = split(unsafe_string(Ptr{UInt8}(param_names)), ',')
            length(keys_) == nparams || throw(ValidationError(:param_names,
                "param_names has $(length(keys_)) entries, nparams says $nparams"))
            for (i, k) in pairs_enumerate(keys_)
                ks = strip(k)
                isempty(ks) && throw(ValidationError(:param_names,
                    "empty parameter name at position $i"))
                push!(pairs, Symbol(ks) => unsafe_load(param_values, i))
            end
        end
        params = NamedTuple(pairs)
        model = _construct_named_model(mname, params)
        unsafe_store!(out_handle, _register!(model), 1)
    end
end

pairs_enumerate(v) = zip(1:length(v), v)

"""
    _construct_named_model(name, params) -> AbstractModel

Name-to-constructor table for the C entrance. An unknown name lists the
known ones rather than failing opaquely, because a foreign caller cannot
inspect the registry.
"""
function _construct_named_model(name::AbstractString, params::NamedTuple)
    n = lowercase(strip(name))
    n == "hovorka"     && return baked_hovorka(params)
    n == "bergman"     && return baked_bergman(params)
    n in ("uva_padova", "uvapadova", "uva/padova") && return baked_uva_padova(params)
    throw(ValidationError(:name,
        "unknown model \"$name\"; known names are hovorka, bergman, uva_padova"))
end

"""
    igc_state_name(handle, index, buf, buflen) -> Cint

The name of state `index` (1-based) into `buf`, NUL-terminated. Returns
bytes written, or an error code.

## Why a foreign caller needs this more than a Julia one does

The storage order of the state vector is chosen by `structural_simplify`
and is NOT the order the equations are written in. For Hovorka it is
currently `[x3, x2, x1, s2, s1, Q2, Q1, I_t, G2, G1]` — glucose mass sits
at index 7, not 1. A C or MATLAB caller who assumes the published ordering
writes glucose into an insulin-action state, and the first integration
step divides by a zero glucose concentration and returns NaN. That
mistake was made while writing this package's own introductory example.

Julia callers are protected by `state_names(model)`. This is that
function, marshalled, and it is the first call a foreign binding should
make.
"""
Base.@ccallable function igc_state_name(handle::Cint, index::Cint,
                         buf::Ptr{Cchar}, buflen::Cint)::Cint
    return _guard() do
        model = _lookup(handle)
        sn = state_names(model)
        1 <= index <= length(sn) || throw(ValidationError(:index,
            "state index $index out of range 1:$(length(sn))"))
        bytes = Vector{UInt8}(codeunits(String(sn[index])))
        n = length(bytes)
        n + 1 <= buflen || return IGC_ERR_BUFFER_TOO_SMALL
        GC.@preserve bytes unsafe_copyto!(Ptr{UInt8}(buf), pointer(bytes), n)
        unsafe_store!(Ptr{UInt8}(buf) + n, 0x00)
        return Cint(n)
    end
end

"""
    igc_control_input_count(handle, out) -> Cint

How many control channels the model has. `igc_advance`'s scalar `u` is
valid only when this is 1; see that function.
"""
Base.@ccallable function igc_control_input_count(handle::Cint, out::Ptr{Cint})::Cint
    return _guard() do
        unsafe_store!(out, Cint(length(control_input_names(_lookup(handle)))), 1)
    end
end

"""
    igc_advance_n(handle, x, nx, u, nu, d, nd, t, dt, out) -> Cint

Multi-channel advance: `u` and `d` are ARRAYS of length `nu` and `nd`,
ordered per `control_input_names` / `disturbance_input_names`.

## Why this exists alongside the scalar `igc_advance`

The package core is generic over channels; the original C signature took
scalar `u` and `d` and was therefore single-channel/Hovorka-shaped while
the thing underneath it was not. Widening a *published* C signature is a
breaking change, so the generic form is introduced now, before the ABI is
committed to, rather than after. `igc_advance` is retained as a
convenience for the single-channel case and REFUSES on multi-channel
models rather than silently using only the first channel.
"""
Base.@ccallable function igc_advance_n(handle::Cint, x::Ptr{Cdouble}, nx::Cint,
                        u::Ptr{Cdouble}, nu::Cint, d::Ptr{Cdouble}, nd::Cint,
                        t::Cdouble, dt::Cdouble, out::Ptr{Cdouble})::Cint
    return _guard() do
        model = _lookup(handle)
        n  = length(state_names(model))
        nc = length(control_input_names(model))
        ndist = length(disturbance_input_names(model))
        nx == n  || throw(ValidationError(:nx, "expected $n states, caller passed $nx"))
        nu == nc || throw(ValidationError(:nu, "model has $nc control inputs, caller passed $nu"))
        nd == ndist || throw(ValidationError(:nd,
            "model has $ndist disturbance inputs, caller passed $nd"))
        xv = collect(unsafe_wrap(Array, x, Int(nx); own = false))
        uv = collect(unsafe_wrap(Array, u, Int(nu); own = false))
        dv = collect(unsafe_wrap(Array, d, Int(nd); own = false))
        result = advance(model, xv, uv, dv, Float64(t), Float64(dt))
        for i in 1:n
            unsafe_store!(out, Cdouble(result[i]), i)
        end
    end
end

"""
    _write_cstring(buf, buflen, str) -> Cint

Copy `str` into `buf`, NUL-terminated. Returns bytes written or
`IGC_ERR_BUFFER_TOO_SMALL`. Factored out because eight entry points return
strings and each hand-rolled copy is a chance to forget the terminator.
"""
function _write_cstring(buf::Ptr{Cchar}, buflen::Cint, str::AbstractString)
    bytes = Vector{UInt8}(codeunits(String(str)))
    n = length(bytes)
    n + 1 <= buflen || return IGC_ERR_BUFFER_TOO_SMALL
    GC.@preserve bytes unsafe_copyto!(Ptr{UInt8}(buf), pointer(bytes), n)
    unsafe_store!(Ptr{UInt8}(buf) + n, 0x00)
    return Cint(n)
end

"""Split a NUL-terminated comma-separated list; empty/NULL gives no names."""
function _csv_names(p::Ptr{Cchar})
    p == C_NULL && return String[]
    s = unsafe_string(Ptr{UInt8}(p))
    isempty(strip(s)) && return String[]
    return [String(strip(x)) for x in split(s, ',')]
end

# ── registry introspection ───────────────────────────────────────────
#
# These four make the C surface SELF-DESCRIBING. A foreign caller can
# enumerate what exists and what parameters it takes without a header
# constant or a hardcoded list, which is what allows the registry to grow
# without the ABI changing. See src/api/registry.jl.

"""    igc_kind_count(out) -> Cint  — number of registered kinds."""
Base.@ccallable function igc_kind_count(out::Ptr{Cint})::Cint
    return _guard() do
        unsafe_store!(out, Cint(length(api_kinds())), 1)
    end
end

"""    igc_kind_name(index, buf, buflen) -> Cint  — 1-based. Returns bytes written."""
Base.@ccallable function igc_kind_name(index::Cint, buf::Ptr{Cchar}, buflen::Cint)::Cint
    return _guard() do
        ks = api_kinds()
        1 <= index <= length(ks) || throw(ValidationError(:index,
            "kind index $index out of range 1:$(length(ks))"))
        return _write_cstring(buf, buflen, String(ks[index]))
    end
end

"""    igc_entry_count(kind, out) -> Cint  — registered names of that kind."""
Base.@ccallable function igc_entry_count(kind::Ptr{Cchar}, out::Ptr{Cint})::Cint
    return _guard() do
        unsafe_store!(out, Cint(length(api_names(Symbol(unsafe_string(Ptr{UInt8}(kind)))))), 1)
    end
end

"""    igc_entry_name(kind, index, buf, buflen) -> Cint  — 1-based."""
Base.@ccallable function igc_entry_name(kind::Ptr{Cchar}, index::Cint,
                                         buf::Ptr{Cchar}, buflen::Cint)::Cint
    return _guard() do
        ns = api_names(Symbol(unsafe_string(Ptr{UInt8}(kind))))
        1 <= index <= length(ns) || throw(ValidationError(:index,
            "entry index $index out of range 1:$(length(ns))"))
        return _write_cstring(buf, buflen, ns[index])
    end
end

"""
    igc_param_count(kind, name, out) -> Cint
    igc_param_info(kind, name, index, buf, buflen) -> Cint

Parameter introspection. `igc_param_info` writes
`"<name>|<kind>|<required>|<default>|<doc>"` — one delimited record rather
than five entry points, because the caller almost always wants all of it
and a delimited string needs no struct layout agreement across languages.
"""
Base.@ccallable function igc_param_count(kind::Ptr{Cchar}, name::Ptr{Cchar},
                                          out::Ptr{Cint})::Cint
    return _guard() do
        ps = api_params(Symbol(unsafe_string(Ptr{UInt8}(kind))),
                         unsafe_string(Ptr{UInt8}(name)))
        unsafe_store!(out, Cint(length(ps)), 1)
    end
end

Base.@ccallable function igc_param_info(kind::Ptr{Cchar}, name::Ptr{Cchar},
                                         index::Cint, buf::Ptr{Cchar},
                                         buflen::Cint)::Cint
    return _guard() do
        ps = api_params(Symbol(unsafe_string(Ptr{UInt8}(kind))),
                         unsafe_string(Ptr{UInt8}(name)))
        1 <= index <= length(ps) || throw(ValidationError(:index,
            "parameter index $index out of range 1:$(length(ps))"))
        p = ps[index]
        rec = string(p.name, "|", p.kind, "|", p.required ? 1 : 0, "|",
                     p.default === nothing ? "" : p.default, "|", p.doc)
        return _write_cstring(buf, buflen, rec)
    end
end

# ── generic construction ─────────────────────────────────────────────

"""
    igc_create(kind, name, param_names, param_values, nparams,
               model_handle, sensor_handle, out_handle) -> Cint

THE generic constructor. Builds any registered type and returns a handle.

`model_handle` and `sensor_handle` supply the non-scalar context; pass 0
for either when the entry does not need it (`igc_param_info` does not say
which are needed — `api_construct` raises a named error if one is missing,
which is retrievable via `igc_last_error_message`).

This is the entry point that does NOT grow. A new controller is a
`register_api!` line; the ABI is unchanged.
"""
Base.@ccallable function igc_create(kind::Ptr{Cchar}, name::Ptr{Cchar},
                                     param_names::Ptr{Cchar},
                                     param_values::Ptr{Cdouble}, nparams::Cint,
                                     model_handle::Cint, sensor_handle::Cint,
                                     out_handle::Ptr{Cint})::Cint
    return _guard() do
        k = Symbol(unsafe_string(Ptr{UInt8}(kind)))
        n = unsafe_string(Ptr{UInt8}(name))
        keys_ = _csv_names(param_names)
        nparams >= 0 || throw(ValidationError(:nparams, "nparams must be >= 0"))
        length(keys_) == nparams || throw(ValidationError(:param_names,
            "param_names has $(length(keys_)) entries, nparams says $nparams"))
        params = Dict{Symbol,Any}()
        for (i, kn) in pairs(keys_)
            params[Symbol(kn)] = unsafe_load(param_values, i)
        end
        # SYMBOL PARAMETERS cannot arrive as doubles. A caller needing one
        # (solver, observable, noise kind) encodes it as `name=value` inside
        # param_names, which is why the split below exists.
        for kn in keys_
            occursin('=', kn) || continue
            lhs, rhs = split(kn, '='; limit = 2)
            delete!(params, Symbol(kn))
            params[Symbol(strip(lhs))] = Symbol(strip(rhs))
        end
        ctx = NamedTuple()
        model_handle != 0 && (ctx = merge(ctx, (model = _lookup(model_handle),)))
        sensor_handle != 0 && (ctx = merge(ctx, (sensor = _lookup(sensor_handle),)))
        # CONTEXT HANDLES BEYOND THE TWO DEDICATED SLOTS.
        #
        # `model` and `sensor` have their own arguments because they came
        # first. Everything else a constructor needs from its context — a
        # stage cost today, an inner controller or a linearized model when
        # composite construction lands — arrives as `ctx:<field>` in the
        # name list, carrying the HANDLE as its double value.
        #
        # The alternative was a third `Cint` argument, and then a fourth.
        # That is precisely the per-constructor ABI growth this registry
        # exists to avoid: the header, the ccallable block, and every
        # existing C caller would change each time a constructor gained a
        # non-scalar dependency. Encoding it in the name list keeps the
        # signature frozen, exactly as `name=value` does for symbols.
        #
        # A handle is an Int, but every value crosses as a Cdouble; the
        # round-trip is exact for handles far past any plausible count.
        for kn in keys_
            startswith(kn, "ctx:") || continue
            field = Symbol(strip(kn[5:end]))
            isempty(String(field)) && throw(ValidationError(:param_names,
                "\"$kn\" names no context field; expected `ctx:<field>`"))
            raw = params[Symbol(kn)]
            h = round(Int, raw)
            h == raw || throw(ValidationError(:param_names,
                "context handle for `$field` must be a whole number, got $raw"))
            delete!(params, Symbol(kn))
            # `_lookup` raises on a stale or unknown handle, so a dangling
            # context reference is a named error, not a silent default.
            ctx = merge(ctx, NamedTuple{(field,)}((_lookup(Cint(h)),)))
        end
        unsafe_store!(out_handle, _register!(api_construct(k, n, params; ctx = ctx)), 1)
    end
end

# ── simulate and read back ───────────────────────────────────────────

"""
    igc_simulate(model, controller, estimator, sensor, actuator,
                 x0, nx, meal_carbs, meal_times, nmeals,
                 t0, tf, dt, seed, p0_scale, out_trace) -> Cint

Run a closed loop and return a TRACE HANDLE. See src/api/simulate_api.jl
for why a handle rather than caller-filled buffers.

Controller and estimator internal states are constructed internally from
`initial_state`, so a caller never marshals a warm start or a covariance.
"""
Base.@ccallable function igc_simulate(model::Cint, controller::Cint, estimator::Cint,
                                       sensor::Cint, actuator::Cint,
                                       x0::Ptr{Cdouble}, nx::Cint,
                                       meal_carbs::Ptr{Cdouble},
                                       meal_times::Ptr{Cdouble}, nmeals::Cint,
                                       t0::Cdouble, tf::Cdouble, dt::Cdouble,
                                       seed::Cint, p0_scale::Cdouble,
                                       out_trace::Ptr{Cint})::Cint
    return _guard() do
        m = _lookup(model)
        nx == length(state_names(m)) || throw(ValidationError(:nx,
            "expected $(length(state_names(m))) states, caller passed $nx"))
        nmeals >= 0 || throw(ValidationError(:nmeals, "nmeals must be >= 0"))
        xv = collect(unsafe_wrap(Array, x0, Int(nx); own = false))
        carbs = nmeals > 0 ? collect(unsafe_wrap(Array, meal_carbs, Int(nmeals); own = false)) : Float64[]
        times = nmeals > 0 ? collect(unsafe_wrap(Array, meal_times, Int(nmeals); own = false)) : Float64[]
        tr = api_simulate(m, _lookup(controller), _lookup(estimator),
                           _lookup(sensor), _lookup(actuator);
                           x0 = xv, meal_carbs = carbs, meal_times = times,
                           tspan = (Float64(t0), Float64(tf)), dt = Float64(dt),
                           seed = seed == 0 ? nothing : seed,
                           p0_scale = Float64(p0_scale))
        unsafe_store!(out_trace, _register!(tr), 1)
    end
end

"""    igc_trace_length(trace, out) -> Cint  — samples in the trace."""
Base.@ccallable function igc_trace_length(trace::Cint, out::Ptr{Cint})::Cint
    return _guard() do
        unsafe_store!(out, Cint(length(_lookup(trace).t)), 1)
    end
end

"""    igc_trace_series_count(trace, out) -> Cint"""
Base.@ccallable function igc_trace_series_count(trace::Cint, out::Ptr{Cint})::Cint
    return _guard() do
        unsafe_store!(out, Cint(length(api_trace_series_names(_lookup(trace)))), 1)
    end
end

"""    igc_trace_series_name(trace, index, buf, buflen) -> Cint  — 1-based."""
Base.@ccallable function igc_trace_series_name(trace::Cint, index::Cint,
                                                buf::Ptr{Cchar}, buflen::Cint)::Cint
    return _guard() do
        ns = api_trace_series_names(_lookup(trace))
        1 <= index <= length(ns) || throw(ValidationError(:index,
            "series index $index out of range 1:$(length(ns))"))
        return _write_cstring(buf, buflen, ns[index])
    end
end

"""
    igc_trace_series(trace, name, out, n) -> Cint

Copy one named series into `out`. Names are `"t"`, an observable,
`"u:<channel>"` or `"x:<state>"` — call `igc_trace_series_name` to
enumerate. `n` must equal `igc_trace_length`.
"""
Base.@ccallable function igc_trace_series(trace::Cint, name::Ptr{Cchar},
                                           out::Ptr{Cdouble}, n::Cint)::Cint
    return _guard() do
        v = api_trace_series(_lookup(trace), unsafe_string(Ptr{UInt8}(name)))
        length(v) == n || throw(ValidationError(:n,
            "series has $(length(v)) samples, caller buffer is $n"))
        for i in eachindex(v)
            unsafe_store!(out, Cdouble(v[i]), i)
        end
    end
end

"""    igc_trace_metric(trace, name, target, out) -> Cint"""
Base.@ccallable function igc_trace_metric(trace::Cint, name::Ptr{Cchar},
                                           target::Cdouble, out::Ptr{Cdouble})::Cint
    return _guard() do
        v = api_trace_metric(_lookup(trace), unsafe_string(Ptr{UInt8}(name));
                              target = isnan(target) ? nothing : target)
        unsafe_store!(out, Cdouble(v), 1)
    end
end

# ── @ccallable exports ────────────────────────────────────────────────
#
"""
    igc_trace_metric_count(trace, out) -> Cint
    igc_trace_metric_name(trace, index, buf, buflen) -> Cint

Enumerate the metrics this trace supports. `igc_trace_metric` reads one by
NAME, which is only usable if the caller knows the names — without
enumeration a foreign caller must hard-code a list and silently miss
anything added later. Same introspection contract as
`igc_trace_series_count` / `igc_trace_series_name`.
"""
Base.@ccallable function igc_trace_metric_count(trace::Cint, out::Ptr{Cint})::Cint
    return _guard() do
        unsafe_store!(out, Cint(length(api_metric_names(_lookup(trace)))))
    end
end

Base.@ccallable function igc_trace_metric_name(trace::Cint, index::Cint,
                                                buf::Ptr{Cchar}, buflen::Cint)::Cint
    return _guard() do
        ns = api_metric_names(_lookup(trace))
        1 <= index <= length(ns) || throw(ValidationError(:index,
            "metric index $index out of range 1:$(length(ns))"))
        return _write_cstring(buf, buflen, ns[index])
    end
end

"""
    igc_trace_covariance(trace, k, out, n) -> Cint

The estimator covariance at tick `k` (1-based), written ROW-MAJOR into
`out` as `n*n` doubles.

`P:<state>` via `igc_trace_series` gives the diagonal, which is what an
uncertainty band needs. This exists for the cases the diagonal cannot
serve — correlation between states, and any consistency check (NEES needs
the full inverse). Row-major because that is what C callers expect;
Julia's native column-major would silently transpose for them.
"""
Base.@ccallable function igc_trace_covariance(trace::Cint, k::Cint,
                                               out::Ptr{Cdouble}, n::Cint)::Cint
    return _guard() do
        tr = _lookup(trace)
        tr.P === nothing && throw(ValidationError(:trace,
            "trace carries no covariance series"))
        1 <= k <= length(tr.P) || throw(ValidationError(:k,
            "tick $k out of range 1:$(length(tr.P))"))
        P = tr.P[Int(k)]
        size(P, 1) == n || throw(ValidationError(:n,
            "covariance is $(size(P,1))x$(size(P,2)), caller passed n=$n"))
        for i in 1:Int(n), j in 1:Int(n)
            unsafe_store!(out, Cdouble(P[i, j]), (i - 1) * Int(n) + j)
        end
    end
end

"""
    igc_trace_report(trace, buf, buflen) -> Cint

The full markdown report for a trace, as a NUL-terminated string.

WHY THIS IS IN THE C ABI. Visualization is not part of the compiled core —
Plots pulls a video/graphics toolchain that has no business in a shared
library. That makes read-back load-bearing rather than convenient: a
foreign caller must be able to obtain everything needed to reconstruct
both the numbers and the narrative on its own side. `report_markdown` is
pure text, so it crosses the boundary intact.

Returns `IGC_ERR_BUFFER_TOO_SMALL` if `buflen` is short; call once with a
generous buffer, or size it from a first failed call.
"""
Base.@ccallable function igc_trace_report(trace::Cint, buf::Ptr{Cchar}, buflen::Cint)::Cint
    return _guard() do
        return _write_cstring(buf, buflen, report_markdown(_lookup(trace)))
    end
end

# ENABLED 2026-08-05. `Base.@ccallable` is applied directly to each
# definition above — NOT as a separate forwarding block, which redefines
# the method and fails precompilation with "Method overwriting is not
# permitted during Module precompilation".
#
# These emit real C entry points when built with PackageCompiler
# `create_library`; see `build/build_library.jl`. Enabling them commits to
# a STABLE ABI: once a signature is published, widening it is a breaking
# change and narrowing it is worse. That is why `igc_advance_n`
# (channel-generic) was added BEFORE this switch was thrown, and why
# `igc_version` exists.
#
# Adding an entry point is compatible. Changing or removing one is not.

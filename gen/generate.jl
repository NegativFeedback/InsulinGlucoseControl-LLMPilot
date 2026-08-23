# gen/generate.jl
#
# Bakes an MTK model into plain Julia source with NO symbolic dependency,
# and optionally into C. Run:
#
#   julia --project=gen gen/generate.jl
#
# Emits into src/models/baked/. Those files are COMMITTED — they are build
# artifacts, but committing them is what lets the runtime package drop
# ModelingToolkit entirely.
#
# WHAT GETS BAKED, and why each one is here rather than derived at runtime:
#
#   f!(du,u,p,t)     the RHS.
#   J!(J,u,p,t)      ∂f/∂x, the CONTINUOUS-time Jacobian. Note this is NOT
#                    the EKF's F: F is the Jacobian of the discrete flow map
#                    over dt. See BakedModel for the three ways to get F
#                    from A, and why the finite-difference path is kept.
#   Jp!(Jp,u,p,t)    ∂f/∂θ, the parameter Jacobian. Baked over ALL
#                    parameters so a caller can slice whichever subset it
#                    wants. This is the one that is cheap now and expensive
#                    to have skipped: oed_fim.jl needs these sensitivities
#                    to build a FIM, and without them OED drags the whole
#                    symbolic stack back into the runtime.
#   observed         the eliminated variables, as real functions. This
#                    replaces the hand-written `:G_t => Q1/VG` special case
#                    in observable_value with something generic.
#   index maps       state and parameter ORDER, frozen. The ordering that
#                    hovorka.jl's `advance` currently flags as
#                    "VERIFY LOCALLY: assumes sol[end] returns values in
#                    the same order as post_simplify_states" stops being an
#                    assumption once it is written down here.
#
# PROVENANCE: every emitted file carries a hash of the symbolic source and
# the versions used. `check_provenance.jl` fails if they drift. Generated
# code silently disagreeing with the equations it claims to represent is
# the main risk of this whole approach, so it is a CI failure, not a
# convention.

using InsulinGlucoseControl
using ModelingToolkit

# GENERATION NEEDS THE SYMBOLIC EXTENSION. `using ModelingToolkit` above
# triggers it; this asserts the trigger actually worked rather than letting
# a `nothing` system reach the emitter and fail there.
if !InsulinGlucoseControl.symbolic_available()
    error("the symbolic extension did not load. Generation reads each " *
          "model's compiled MTK system, which lives in ext/IGCSymbolicExt.jl. " *
          "`using ModelingToolkit` should trigger it -- check that " *
          "ModelingToolkit is resolvable in this environment (gen/Project.toml).")
end
using Symbolics
using SHA
using Unitful   # parameter defaults may carry units; see _tofloat

const OUT_DIR = joinpath(@__DIR__, "..", "src", "models", "baked")
# Fallback for tools that want "all sources"; per-model lists live in
# MODEL_REGISTRY and are what generation actually hashes.
const SRC_FILES = [joinpath(@__DIR__, "..", "src", "models", "hovorka.jl")]

"""
    source_hash(paths) -> String

SHA-256 over the symbolic source files, so a change to the equations
invalidates the generated artifacts.
"""
function source_hash(paths::Vector{String})
    ctx = SHA.SHA256_CTX()
    for p in sort(paths)
        SHA.update!(ctx, read(p))
    end
    return bytes2hex(SHA.digest!(ctx))
end

"""
    header(model_name, hash) -> String

Provenance banner. Regeneration must be byte-identical, so nothing
nondeterministic (timestamps included) goes into the hashed region.
"""
function header(model_name::AbstractString, hash::AbstractString; source_files::Vector{String} = String[])
    src_label = isempty(source_files) ? "src/models/\$(model_name).jl" : join(source_files, ", ")
    return """
    # ==========================================================
    # GENERATED FILE — DO NOT EDIT BY HAND.
    #
    # Model      : $model_name
    # Source     : $src_label
    # SourceHash : $hash
    # Generator  : gen/generate.jl
    # Julia      : $(VERSION)
    # MTK        : $(pkgversion(ModelingToolkit))
    #
    # Regenerate with:  julia --project=gen gen/generate.jl
    # Verify with:      julia --project=gen gen/check_provenance.jl
    #
    # Edits here are lost on regeneration. Change src/models/hovorka.jl
    # instead — that file remains the source of truth.
    # ==========================================================

    """
end

"""
    _free_symbols(exprs, known) -> Vector

Symbols appearing in `exprs` that are not in `known`. Used to find symbols
the generated code would reference but never receive.
"""
function _free_symbols(exprs, known)
    seen = Any[]
    for e in exprs
        for v in Symbolics.get_variables(e)
            if !any(k -> isequal(k, v), known) && !any(k -> isequal(k, v), seen)
                push!(seen, v)
            end
        end
    end
    return seen
end

"""
    _substitution_map(sys) -> Dict

Everything the emitted code must have inlined, from ALL the places MTK keeps
it. The previous version consulted only `defaults(sys)` and so missed both
categories that actually appear:

  * OBSERVED variables (`G_t(t)`, `U_g(t)`) — eliminated by `mtkcompile`, so
    they are neither unknowns nor parameters, but the equations still
    reference them. Their definitions live in `observed(sys)`, not defaults.
  * BOUND parameters (`kb1`, `kb2`, `kb3`) — declared with an expression
    default, excluded from `parameters(sys)`. Depending on MTK version their
    relation lives in `parameter_dependencies(sys)` or in `defaults(sys)`.

Collected in that precedence order: an observed equation is a definition, a
parameter dependency is a binding, and defaults are the fallback.
"""
const _SYSTEM_DEFAULTS_ACCESSORS = (:default_values, :defaults, :get_defaults)

function _substitution_map(sys)
    sub = Dict{Any,Any}()

    for eq in observed(sys)
        sub[eq.lhs] = eq.rhs
    end

    if isdefined(ModelingToolkit, :parameter_dependencies)
        try
            for eq in ModelingToolkit.parameter_dependencies(sys)
                haskey(sub, eq.lhs) || (sub[eq.lhs] = eq.rhs)
            end
        catch
            # absent or shaped differently on this version; defaults cover it
        end
    end

    # THE SYSTEM-LEVEL DEFAULTS MAP HAS BEEN RENAMED ACROSS MTK VERSIONS.
    # On MTK 11.37 it is `default_values`; `defaults` and
    # `parameter_dependencies` are BOTH absent. The previous version of this
    # function called `ModelingToolkit.defaults(sys)` inside a bare
    # `try/catch` with an empty handler, so the rename presented as an empty
    # substitution map rather than as an error — and the generator then failed
    # much later, complaining about unresolved kb1/kb2/kb3 with no indication
    # that an API had moved. Try the known names and say so if none work.
    found = false
    for name in _SYSTEM_DEFAULTS_ACCESSORS
        isdefined(ModelingToolkit, name) || continue
        try
            for (k, v) in getfield(ModelingToolkit, name)(sys)
                haskey(sub, k) || (sub[k] = v)
            end
            found = true
            break
        catch
            continue
        end
    end
    found || @warn """
        No system-level defaults accessor worked on this ModelingToolkit
        version. Tried: $(_SYSTEM_DEFAULTS_ACCESSORS). Bound parameters will
        fall back to the per-symbol `getdefault` path in `_inline_bound`;
        if that also fails, generation will stop with an explicit list of
        unresolved symbols rather than emitting broken code.
        """ mtk_version = pkgversion(ModelingToolkit)

    return sub
end

"""
    _inline_bound(exprs, xs, ps, iv, sub) -> Vector

Substitute until only states, parameters and the independent variable
remain. Iterated because observed equations reference other observed
variables and bound parameters reference each other.

Inlining the RELATION rather than a frozen value also means the baked model
recomputes `kb1` from `ka1` and `S_IT` at runtime, so overriding `S_IT` in
`patient_params` propagates on the baked path exactly as it does
symbolically.
"""
function _inline_bound(exprs, xs, ps, iv, sub)
    known = vcat(collect(xs), collect(ps), Any[iv])
    out = collect(exprs)
    for _ in 1:25
        free = _free_symbols(out, known)
        isempty(free) && break
        step = Dict{Any,Any}()
        for v in free, (k, val) in sub
            isequal(k, v) && (step[v] = val)
        end

        # PER-SYMBOL FALLBACK. Anything still unresolved is asked directly for
        # its own default, which is metadata on the SYMBOL rather than on the
        # system — so it survives the system-level accessor being renamed.
        # This is what actually resolves Hovorka's kb1/kb2/kb3 on MTK 11.37:
        # they are declared `@parameters kb1 = (ka1*S_IT)`, are excluded from
        # `parameters(sys)` as bound, and appear in no system-level map this
        # version exposes — but `getdefault(kb1)` still returns `S_IT*ka1`.
        #
        # Driving this off WHAT IS ACTUALLY FREE, rather than off which API
        # happens to exist, is the version-robust ordering: a future rename
        # degrades to "resolved anyway" instead of "silently empty".
        for v in free
            haskey(step, v) && continue
            d = try
                ModelingToolkit.getdefault(v)
            catch
                nothing
            end
            d === nothing || (step[v] = d)
        end

        isempty(step) && break          # nothing left we know how to resolve
        out = [Symbolics.substitute(e, step) for e in out]
    end
    return out
end

"""
    _tofloat(v) -> Union{Float64,Nothing}

Coerce a parameter default to a plain `Float64`, or return `nothing`.

Defaults arrive wrapped in several ways and a naive `v isa Number` /
`Float64(v)` handles only the simplest. Hovorka's parameters carry unit
metadata (`@parameters F01 = 0.0097 [unit=u"mmol*kg^-1*minute^-1"]`), so a
default can come back as a `Symbolics.Num` wrapper, a `Unitful.Quantity`,
or a fully symbolic expression. Silently dropping any of these is how the
baked model ended up with no value for F01 while generation still reported
success.
"""
function _tofloat(v)
    x = try
        Symbolics.value(v)
    catch
        v
    end
    x isa Real || return nothing
    try
        return Float64(x)
    catch
    end
    try                                  # units-carrying default
        return Float64(Unitful.ustrip(x))
    catch
    end
    return nothing
end

"""
    resolve_defaults(sys) -> Dict

Parameter defaults as NUMBERS, resolving defaults that are EXPRESSIONS in
other parameters by repeated substitution.

Necessary because several Hovorka parameters are declared as e.g.
`F01 = 0.0097*BW` or `kb1 = ka1*S_IT`. `getdefault` hands those back as
symbolic expressions, so a naive `d isa Number` filter silently drops them
and the baked model then has no value for `F01` at all.

CAVEAT worth knowing before relying on the baked path: this FREEZES derived
parameters at the values implied by the DEFAULTS. In the symbolic path MTK
re-resolves a binding when its inputs are overridden, so
`HovorkaModel((BW = 90.0,))` recomputes `F01`. A BakedModel built with these
defaults will NOT — it will use the `BW = 70` value unless the caller also
passes `F01` explicitly in `patient_params`. That is exactly the propagation
hazard the original `_hovorka_param_map` was hedging against, reappearing on
the other side. Per-patient work on the baked path should pass derived
parameters explicitly, or regenerate per patient.
"""
function resolve_defaults(sys)
    defs = try
        Dict{Any,Any}(ModelingToolkit.defaults(sys))
    catch
        Dict{Any,Any}()
    end
    for _ in 1:20                      # fixed point; depth is tiny in practice
        progress = false
        for (k, v) in collect(defs)
            v isa Number && continue
            nv = try
                Symbolics.value(Symbolics.substitute(v, defs))
            catch
                continue
            end
            if nv isa Number || !isequal(nv, v)
                defs[k] = nv
                progress = true
            end
        end
        progress || break
    end
    return defs
end

"""
    derived_inputs(sys) -> Vector{Symbol}

The model's structural inputs, IN DECLARATION ORDER, taken from the compiled
system rather than from anything a developer wrote down.

`mtkcompile(sys; inputs = [...])` turns inputs into parameters, so they are
indistinguishable from ordinary parameters by position — but MTK keeps the
`[input = true]` metadata, and `ModelingToolkit.inputs(sys)` returns them in
declaration order. Deriving them here is what lets the input ordering carry
the same guarantee the state ordering already has: it is not a choice, so it
cannot silently disagree between the live system and the artifact.

Falls back to filtering `parameters(sys)` by `isinput` if the system-level
accessor is missing on some version — same version-robustness ordering used
in `_substitution_map`.
"""
function derived_inputs(sys)
    syms = nothing
    for name in (:inputs, :unbound_inputs)
        isdefined(ModelingToolkit, name) || continue
        syms = try
            collect(getfield(ModelingToolkit, name)(sys))
        catch
            nothing
        end
        syms === nothing || break
    end
    if syms === nothing
        syms = filter(p -> (try ModelingToolkit.isinput(p) catch; false end),
                      collect(parameters(sys)))
    end
    return Symbol[s for s in _var_symbol.(syms) if s !== nothing]
end

"""
    validate_input_partition(model_name, derived, control, disturbance)

The declared control/disturbance split must exactly partition the DERIVED
input set. Checked at generation time because every failure mode here is
silent at runtime: a typo gives an actuator a channel the model does not
have, a stale declaration leaves a real input unclaimed by anything, and an
overlap makes one input both actuated and not.
"""
function validate_input_partition(model_name, derived::Vector{Symbol},
                                   control::Vector{Symbol}, disturbance::Vector{Symbol})
    dset, cset, gset = Set(derived), Set(control), Set(disturbance)

    overlap = intersect(cset, gset)
    isempty(overlap) || error("""
        Model :$model_name declares $(collect(overlap)) as BOTH a control and a
        disturbance input. An input is actuator-mediated or it is not.""")

    unknown = setdiff(union(cset, gset), dset)
    isempty(unknown) || error("""
        Model :$model_name declares input(s) $(collect(unknown)) that the compiled
        system does not have. Its actual inputs are $derived.
        Likely a typo, or a declaration left behind when the equations changed.""")

    unclaimed = setdiff(dset, union(cset, gset))
    isempty(unclaimed) || error("""
        Model :$model_name has input(s) $(collect(unclaimed)) that are declared
        neither control nor disturbance. Every input must be one or the other,
        or nothing will ever drive it. Its actual inputs are $derived.""")

    return nothing
end

"""
    emit_julia(sys, model_name, hash; control_inputs, disturbance_inputs, out_dir)
        -> String

Bakes `sys` to plain Julia. Uses `expression = Val{true}` throughout, which
returns the code as an `Expr` rather than a compiled function — that is the
whole mechanism, and it is a supported Symbolics target rather than a
workaround.

`control_inputs`/`disturbance_inputs` come from the model's `ModelSpec` and
are REQUIRED: they are the one piece of input metadata that cannot be
derived, since MTK knows a variable is an input but not whether an actuator
drives it. They are validated against the derived input set before anything
is emitted — see `validate_input_partition`.
"""
function emit_julia(sys, model_name::AbstractString, hash::AbstractString;
                     control_inputs::Vector{Symbol},
                     disturbance_inputs::Vector{Symbol},
                     state_scales::Dict{Symbol,Float64} = Dict{Symbol,Float64}(),
                     nonnegative_states::Vector{Symbol} = Symbol[],
                     simulator_capable::Bool = true,
                     design_capable::Bool = true,
                     glucose_units::Symbol = :mmoll,
                     insulin_units::Symbol = :mu_per_min,
                     meal_units::Symbol = :mmol_per_min,
                     source_files::Vector{String} = String[],
                     out_dir::AbstractString = OUT_DIR)
    xs = unknowns(sys)
    ps = parameters(sys)
    iv = ModelingToolkit.get_iv(sys)
    obs = observed(sys)

    inputs_derived = derived_inputs(sys)
    validate_input_partition(model_name, inputs_derived, control_inputs, disturbance_inputs)

    # PER-STATE PHYSICAL METADATA. Declared in MODEL_REGISTRY because nothing
    # symbolic knows it — MTK has no notion of "Q1 is about 100 mmol" or "Q1
    # cannot be negative". Validated against the DERIVED state set for the
    # same reason the input partition is: a name that is not a state, or a
    # state left undeclared, is a silent wrong answer at runtime. Scales in
    # particular fail invisibly — an unscaled covariance does not error, it
    # just makes an estimator diverge somewhere unrelated.
    state_syms = Symbol[s for s in _var_symbol.(xs) if s !== nothing]
    validate_state_metadata(model_name, state_syms, state_scales, nonnegative_states)

    # Observed definitions + parameter bindings + defaults, in that order.
    sub = _substitution_map(sys)
    rhs = _inline_bound([eq.rhs for eq in equations(sys)], xs, ps, iv, sub)

    # Fail loudly at GENERATION time rather than at first solve. Anything the
    # emitted code references but never receives becomes an UndefVarError
    # buried inside an ODE solve, which is a far worse place to find it.
    leftover = _free_symbols(rhs, vcat(collect(xs), collect(ps), Any[iv]))
    if !isempty(leftover)
        error("""
        Generated RHS for $(model_name) references symbols that are neither
        states, parameters, nor the independent variable: $(leftover).
        The emitted function would close over them as globals and fail at the
        first solve. Check for bound parameters with no default.
        """)
    end

    # NO `fname`. `build_function(...; expression = Val{true})` returns an
    # ANONYMOUS function expression — `:(function (out, u, p, t) ... end)` —
    # so writing it to a file at top level defines NOTHING and the caller
    # gets `UndefVarError: hovorka_f! not defined`. The names are bound
    # explicitly below with `const NAME = <expr>`, which works whether or not
    # a given Symbolics version honours `fname`.
    f_ex  = build_function(rhs, xs, ps, iv; expression = Val{true})[2]   # [2] = in-place
    J_ex  = build_function(Symbolics.jacobian(rhs, xs), xs, ps, iv;
                            expression = Val{true})[2]
    Jp_ex = build_function(Symbolics.jacobian(rhs, ps), xs, ps, iv;
                            expression = Val{true})[2]

    obs_syms = Symbol[]
    obs_exprs = String[]
    for eq in obs
        nm = _var_symbol(eq.lhs)
        nm === nothing && continue
        push!(obs_syms, nm)
        # Observed equations need the same inlining — they reference the
        # same bound parameters.
        rhs_o = _inline_bound([eq.rhs], xs, ps, iv, sub)[1]
        ex = build_function(rhs_o, xs, ps, iv; expression = Val{true})
        # `name = value`, not `:name => value`: the container below is a
        # NamedTuple (chosen over Dict{Symbol,Function} so each entry keeps
        # its concrete type). Pair syntax would silently build a Tuple of
        # Pairs, which `get(..., :G_t, nothing)` cannot index.
        push!(obs_exprs, "    $(nm) = " * string(ex) * ",")
    end

    io = IOBuffer()
    print(io, header(model_name, hash; source_files = source_files))
    println(io, "const ", uppercase(model_name), "_STATES = ", repr(Symbol.(_var_symbol.(xs))), "")
    println(io, "const ", uppercase(model_name), "_PARAMS = ", repr(Symbol.(_var_symbol.(ps))), "")
    println(io, "const ", uppercase(model_name), "_OBSERVED_NAMES = ", repr(obs_syms), "")
    # Inputs: the SET and ORDER are derived from the system; the CONTROL vs
    # DISTURBANCE split is declared in MODEL_REGISTRY and validated against
    # that derived set above. Emitting all three means the baked model no
    # longer has to hardcode any model's channel names.
    println(io, "const ", uppercase(model_name), "_INPUTS = ", repr(inputs_derived), "")
    println(io, "const ", uppercase(model_name), "_CONTROL_INPUTS = ", repr(control_inputs), "")
    println(io, "const ", uppercase(model_name), "_DISTURBANCE_INPUTS = ", repr(disturbance_inputs), "")
    println(io, "const ", uppercase(model_name), "_STATE_SCALES = ", repr(state_scales), "")
    println(io, "const ", uppercase(model_name), "_NONNEGATIVE_STATES = ", repr(nonnegative_states), "")
    # CAPABILITY TRAITS travel with the artifact. Hardcoding them `true` on
    # BakedModel silently promoted a design-only model to a plant.
    println(io, "const ", uppercase(model_name), "_SIMULATOR_CAPABLE = ", repr(simulator_capable), "")
    println(io, "const ", uppercase(model_name), "_DESIGN_CAPABLE = ", repr(design_capable), "")
    println(io, "const ", uppercase(model_name), "_GLUCOSE_UNITS = ", repr(glucose_units), "")
    println(io, "const ", uppercase(model_name), "_INSULIN_UNITS = ", repr(insulin_units), "")
    println(io, "const ", uppercase(model_name), "_MEAL_UNITS = ", repr(meal_units), "")
    println(io, "const ", uppercase(model_name), "_SOURCE_HASH = ", repr(hash), "")
    # Emit the DEFAULT parameter values too. Without these the baked
    # artifact is not self-contained: test/ had to import
    # HOVORKA_PARAM_DEFAULTS from src/models/hovorka.jl, which needs
    # ModelingToolkit to load — defeating the whole point of baking.
    defaults = Dict{Symbol,Float64}()
    resolved = resolve_defaults(sys)
    for p in ps
        nm = _var_symbol(p)
        nm === nothing && continue
        # Prefer the fixed-point-resolved value: it turns expression defaults
        # such as F01 = 0.0097*BW into numbers. Fall back to getdefault only
        # if the parameter is absent from the resolved map.
        rv = _tofloat(get(resolved, p, nothing))
        if rv !== nothing
            defaults[nm] = rv
            continue
        end
        # getdefault THROWS for parameters that have no default rather than
        # returning nothing, and two kinds legitimately have none:
        #   * the structural INPUTS (U_i, D_g), which are supplied per call
        #     by the controller and the disturbance profile
        #   * bound parameters (kb1/kb2/kb3), whose value comes from their
        #     binding relation
        # Both are correct to omit — BakedModel.param_vector already fills
        # the inputs explicitly and never assigns bound parameters.
        d = try
            ModelingToolkit.getdefault(p)
        catch
            nothing
        end
        dv = _tofloat(d)
        dv === nothing || (defaults[nm] = dv)
    end

    # REPORT what has no numeric default. Some absences are correct — the
    # structural inputs U_i and D_g are supplied per call — but anything else
    # here will make BakedModel.param_vector throw at first use, which is a
    # far worse place to discover it than generation time.
    missing_defaults = [nm for nm in Symbol.(_var_symbol.(ps))
                        if nm !== nothing && !haskey(defaults, nm) &&
                           !(nm in (:U_i, :D_g))]
    if !isempty(missing_defaults)
        @warn """
        Parameters with no resolvable numeric default. The generated model
        will throw on these unless the caller passes them in patient_params.
        """ model = model_name missing = missing_defaults
    end
    println(io, "const ", uppercase(model_name), "_DEFAULTS = ", repr(defaults), "")
    println(io)
    println(io, "# --- RHS: du = f(u, p, t) ---")
    println(io, "const ", model_name, "_f! = ", string(f_ex))
    println(io)
    println(io, "# --- A = ∂f/∂x (continuous-time Jacobian; NOT the discrete F) ---")
    println(io, "const ", model_name, "_J! = ", string(J_ex))
    println(io)
    println(io, "# --- ∂f/∂θ over ALL parameters; slice for a FIM subset ---")
    println(io, "const ", model_name, "_Jp! = ", string(Jp_ex))
    println(io)
    println(io, "# --- observed / eliminated variables, keyed by symbol ---")
    # NamedTuple, not Dict{Symbol,Function}: `Function` is abstract, so a
    # Dict of them makes every observed lookup a dynamic dispatch and blocks
    # static compilation. A NamedTuple keeps each function's concrete type.
    println(io, "const ", uppercase(model_name), "_OBSERVED = (")
    for line in obs_exprs
        println(io, line)
    end
    println(io, ")")

    path = joinpath(out_dir, "$(model_name)_baked.jl")
    write(path, String(take!(io)))
    return path
end

"""
    validate_state_metadata(model_name, states, scales, nonneg)

Declared per-state metadata must refer only to real states, and `scales`
must cover every state if it is supplied at all. A PARTIAL scale map is
rejected rather than defaulted: a missing entry would silently become
whatever the consumer picks, which is how an unscaled covariance gets into
a filter unnoticed.
"""
function validate_state_metadata(model_name, states::Vector{Symbol},
                                  scales::Dict{Symbol,Float64}, nonneg::Vector{Symbol})
    sset = Set(states)
    bad_scale = setdiff(keys(scales), sset)
    isempty(bad_scale) || error("""
        Model :$model_name declares state_scales for $(collect(bad_scale)), which are not
        states of the compiled system. Its states are $states.""")
    bad_neg = setdiff(Set(nonneg), sset)
    isempty(bad_neg) || error("""
        Model :$model_name declares nonnegative_states $(collect(bad_neg)), which are not
        states of the compiled system. Its states are $states.""")
    if !isempty(scales)
        missing_scale = setdiff(sset, keys(scales))
        isempty(missing_scale) || error("""
            Model :$model_name has no state_scale for $(collect(missing_scale)). Supply a
            scale for EVERY state or none: a partial map silently leaves some states
            unscaled, which is exactly the failure that makes a filter diverge.""")
    end
    return nothing
end

"""
    emit_c(sys, model_name; out_dir) -> String

Emits the RHS as a C function via `Symbolics.CTarget()`. This is the piece
that makes the C/MATLAB route not require a Julia ABI at all for the plant
— the model crosses as C source, not as a libjulia call.

CAVEAT: `CTarget` is real but far less exercised than `JuliaTarget`. The
equivalence test in test/ compares it numerically against the Julia path
before anything trusts it. Do not skip that.
"""
function emit_c(sys, model_name::AbstractString; out_dir::AbstractString = OUT_DIR)
    xs = unknowns(sys)
    ps = parameters(sys)
    iv = ModelingToolkit.get_iv(sys)

    # SAME INLINING AS emit_julia. This previously passed the RAW equation
    # RHS straight to CTarget, skipping `_substitution_map`/`_inline_bound`
    # entirely, and emitted C referencing `kb1`, `kb2`, `kb3` as undeclared
    # identifiers and `G_t(t)` / `U_g(t)` as undefined function calls. That
    # file could not compile, but generation reported success and wrote it
    # anyway — the exact failure mode `emit_julia`'s guard exists to prevent.
    sub = _substitution_map(sys)
    rhs = _inline_bound([eq.rhs for eq in equations(sys)], xs, ps, iv, sub)

    leftover = _free_symbols(rhs, vcat(collect(xs), collect(ps), Any[iv]))
    if !isempty(leftover)
        error("""
        Generated C RHS for $(model_name) references symbols that are neither
        states, parameters, nor the independent variable: $(leftover).
        The emitted C would not compile. Same cause and same fix as the
        Julia path — see emit_julia's guard.
        """)
    end

    csrc = build_function(rhs, xs, ps, iv;
                           target = Symbolics.CTarget(),
                           expression = Val{true},
                           fname = Symbol(model_name, "_f"))
    path = joinpath(out_dir, "$(model_name)_f.c")
    write(path, string(csrc))

    # `ifelse` IS NOT C, AND NOW IT DOES NOT HAVE TO BE.
    #
    # Symbolics' CTarget emits Hovorka's and UVA/Padova's split conditionals
    # as `ifelse(cond, a, b)` and does not lower them to a ternary. That is
    # a real Julia function, so the Julia artifact was always fine; the C
    # artifact simply would not compile, and this was flagged as a known gap
    # rather than fixed.
    #
    # The fix is a three-line prelude rather than a reformulation of the
    # conditionals. Reformulating would change the EXPRESSIONS, and the
    # emitted C is supposed to be the same mathematics as the Julia path —
    # a divergence there would be undetectable by the equivalence tests,
    # which only compare Julia against symbolic. A prelude leaves every
    # expression byte-identical and gives `ifelse` a C definition.
    #
    # `int` for the condition because a C relational operator yields int,
    # and `static inline` so multiple artifacts can be linked together
    # without duplicate-symbol errors.
    body = read(path, String)
    if occursin("ifelse", body)
        prelude = """
        /* Emitted expressions use `ifelse`, which Symbolics' CTarget does not
           lower to a ternary. Defining it here keeps the emitted mathematics
           byte-identical to the Julia artifact rather than reformulating the
           conditionals, which would diverge the two without any test noticing. */
        static inline double ifelse(int cond, double a, double b) { return cond ? a : b; }

        """
        write(path, prelude * body)
        @info "added an `ifelse` prelude so the artifact compiles" file = path
    end

    # COMPILE IT. The previous version asserted the C was valid and had no
    # way to know; a syntax-only compile turns that into a checked claim,
    # and costs milliseconds.
    cc = Sys.which("cc") === nothing ? Sys.which("gcc") : Sys.which("cc")
    if cc !== nothing
        try
            run(pipeline(`$cc -fsyntax-only -xc $path`; stdout = devnull, stderr = devnull))
            @info "C artifact compiles (syntax-only)" file = path
        catch
            @warn """
            Emitted C does NOT compile. This is a generator defect, not a
            downstream problem: the Julia artifact may still be correct, but
            the C/MATLAB surface cannot use this file.
            """ file = path
        end
    else
        @info "no C compiler found; skipped the syntax check" file = path
    end
    return path
end

# `var_symbol` already exists in the package for exactly this job — pulling
# a plain Symbol off a symbolic variable, with the `(t)` call-wrapper
# stripped. Reuse it rather than re-deriving the same fiddly logic here.
_var_symbol(v) = try
    InsulinGlucoseControl.var_symbol(v)
catch
    nothing
end

"""
    emit_julia_for(spec::ModelSpec, hash; out_dir = OUT_DIR) -> String

Emit the baked artifact for `spec`, forwarding EVERY field the generator
needs from the one place that knows them.

# WHY THIS EXISTS RATHER THAN A KWARG LIST AT EACH CALL SITE

There were two call sites -- the bake driver and `test_generation.jl`'s
staleness check -- each hand-copying the same eight keyword arguments out
of a `ModelSpec`. Adding `insulin_units` to the spec updated one and not
the other, so the test regenerated with the DEFAULT unit and compared it
against a committed artifact carrying the declared one. Hovorka and
Bergman are both `:mu_per_min` and matched by luck; UVA/Padova is
`:pmol_per_kg_min` and was reported stale while generation was in fact
perfectly deterministic -- identical md5 across repeated runs and across
environments.

A staleness guard that regenerates differently from the generator does not
check staleness; it checks that two copies of an argument list agree. One
function, called by both, is the only version of this that stays true as
`ModelSpec` grows.
"""
emit_julia_for(spec, hash; out_dir::AbstractString = OUT_DIR) =
    emit_julia(registry_system(spec), String(spec.name), hash;
               control_inputs = spec.control_inputs,
               disturbance_inputs = spec.disturbance_inputs,
               state_scales = spec.state_scales,
               nonnegative_states = spec.nonnegative_states,
               simulator_capable = spec.simulator_capable,
               design_capable = spec.design_capable,
               glucose_units = spec.glucose_units,
               insulin_units = spec.insulin_units,
               meal_units = spec.meal_units,
               source_files = spec.source_files,
               out_dir = out_dir)

function main()
    mkpath(OUT_DIR)

    # Iterate MODEL_REGISTRY rather than naming a model. Adding a model to
    # the registry bakes it here, snapshots its ordering in
    # gen/snapshot_orderings.jl, and gives it the full ordering and
    # equivalence test suite — with no edit to any of those files.
    specs = filter(InsulinGlucoseControl.bakeable, InsulinGlucoseControl.MODEL_REGISTRY)
    if isempty(specs)
        @warn "No bakeable models in MODEL_REGISTRY (need bake = true and a symbolic system)."
        return
    end

    for spec in specs
        name = String(spec.name)
        hash = source_hash(String.(spec.source_files))
        sys  = registry_system(spec)
        @info "Baking" model=spec.name states=length(unknowns(sys)) params=length(parameters(sys)) hash

        jl = emit_julia_for(spec, hash)
        @info "wrote" jl

        try
            c = emit_c(sys, name)
            @info "wrote" c
        catch err
            @warn """
            C emission failed for :$(spec.name). NOT fatal — the Julia path is
            what the package consumes, and CTarget is the experimental half.
            Investigate before relying on the C/MATLAB route.
            """ exception = err
        end
    end

    @info """
    Done ($(length(specs)) model(s)). Next:
      julia --project=gen gen/snapshot_orderings.jl   # refresh ordering snapshot
      julia --project=. -e 'using Pkg; Pkg.test()'    # equivalence + ordering
    """
end

# `if ... end`, not `cond && main()`. Julia macros are GREEDY: in
# `abspath(PROGRAM_FILE) == @__FILE__ && main()` the parser hands `&& main()`
# to @__FILE__ as arguments and rejects it as an invalid identifier. The
# other gen/ scripts already use this form; this one had not been fixed.
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

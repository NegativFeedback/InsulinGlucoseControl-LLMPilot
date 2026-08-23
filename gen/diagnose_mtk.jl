# gen/diagnose_mtk.jl — dump compiled MTK system state for generator debugging.

using InsulinGlucoseControl
using ModelingToolkit
using Symbolics

const sys = InsulinGlucoseControl.HovorkaModel_sys

sep(t) = println("\n", "="^62, "\n", t, "\n", "="^62)

sep("1. WHAT build_function WAS BEING GIVEN")
xs = unknowns(sys); ps = parameters(sys); iv = ModelingToolkit.get_iv(sys)
println("unknowns ($(length(xs))): ", xs)
println("\nparameters ($(length(ps))): ", ps)
println("\nindependent variable: ", iv)

sep("2. OBSERVED EQUATIONS (eliminated by mtkcompile)")
obs = observed(sys)
println("count: ", length(obs))
for eq in obs
    println("  ", eq.lhs, "  =  ", eq.rhs)
end

sep("3. WHAT THE RHS ACTUALLY REFERENCES")
rhs = [eq.rhs for eq in equations(sys)]
known = vcat(collect(xs), collect(ps), Any[iv])
free = Any[]
for e in rhs, v in Symbolics.get_variables(e)
    any(k -> isequal(k, v), known) || any(k -> isequal(k, v), free) || push!(free, v)
end
println("free symbols (neither state nor parameter nor t): ", free)

sep("4. ARE THE FREE SYMBOLS IN defaults()?")
defs = try
    Dict{Any,Any}(ModelingToolkit.defaults(sys))
catch err
    println("defaults(sys) FAILED: ", err); Dict{Any,Any}()
end
println("defaults() has $(length(defs)) entries")
for v in free
    hit = nothing
    for (k, val) in defs
        isequal(k, v) && (hit = val)
    end
    println("  ", v, " => ", hit === nothing ? "NOT IN defaults()" : hit)
end

sep("5. DOES MTK EXPOSE PARAMETER DEPENDENCIES?")
for f in (:parameter_dependencies, :full_parameters, :defaults, :observed, :get_ps)
    ok = isdefined(ModelingToolkit, f)
    print("  ModelingToolkit.$f : ", ok ? "EXISTS" : "absent")
    if ok && f === :parameter_dependencies
        try
            println("  -> ", ModelingToolkit.parameter_dependencies(sys))
        catch err
            println("  -> call failed: ", err)
        end
    else
        println()
    end
end

sep("6. THE ALTERNATIVE: MTK'S OWN generate_function")
# This is what should have been used from the start — MTK handles observed
# substitution and parameter dependencies internally.
if isdefined(ModelingToolkit, :generate_function)
    println("ModelingToolkit.generate_function EXISTS")
    try
        gf = ModelingToolkit.generate_function(sys; expression = Val{true})
        println("returns a ", typeof(gf), gf isa Tuple ? " of length $(length(gf))" : "")
        code = gf isa Tuple ? gf[2] : gf
        str = string(code)
        println("\n--- first 1200 chars of the in-place form ---")
        println(str[1:min(end, 1200)])
        # does IT leave anything free?
        println("\n--- does the generated code mention kb1/kb2/kb3/G_t/U_g? ---")
        for nm in ("kb1", "kb2", "kb3", "G_t", "U_g")
            println("  ", nm, ": ", occursin(nm, str) ? "PRESENT" : "absent")
        end
    catch err
        println("generate_function FAILED: ", err)
    end
else
    println("ModelingToolkit.generate_function is NOT defined")
end

sep("7. AND FOR THE JACOBIANS")
for f in (:generate_jacobian, :calculate_jacobian)
    println("  ModelingToolkit.$f : ", isdefined(ModelingToolkit, f) ? "EXISTS" : "absent")
end

println("\nDone. Paste this output back.")

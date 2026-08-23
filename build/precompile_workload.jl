# Precompile workload for PackageCompiler — exercises C entry points.
using InsulinGlucoseControl
const IGC = InsulinGlucoseControl

nm = Vector{UInt8}("hovorka\0"); pn = Vector{UInt8}("BW\0"); pv = [70.0]
h  = Ref{Cint}(0)
GC.@preserve nm pn pv h IGC.igc_model_create(Ptr{Cchar}(pointer(nm)),
    Ptr{Cchar}(pointer(pn)), pointer(pv), Cint(1),
    Base.unsafe_convert(Ptr{Cint}, h))

nx = Ref{Cint}(0)
IGC.igc_state_count(h[], Base.unsafe_convert(Ptr{Cint}, nx))
names = String[]
for i in 1:nx[]
    b = zeros(UInt8, 32)
    n = GC.@preserve b IGC.igc_state_name(h[], Cint(i), Ptr{Cchar}(pointer(b)), Cint(32))
    push!(names, first(String(copy(b)), n))
end
d  = Dict("Q1" => 100.0, "Q2" => 100.0, "I_t" => 5.0)
xs = [get(d, s, 0.0) for s in names]
out = zeros(length(xs)); uv = [10.0]; dv = [0.0]
GC.@preserve xs uv dv out IGC.igc_advance_n(h[], pointer(xs), Cint(length(xs)),
    pointer(uv), Cint(1), pointer(dv), Cint(1), 0.0, 5.0, pointer(out))
GC.@preserve xs out IGC.igc_advance(h[], pointer(xs), Cint(length(xs)),
    10.0, 0.0, 0.0, 5.0, pointer(out))
ov = Ref{Cdouble}(0.0); g = Vector{UInt8}("G_t\0")
GC.@preserve g xs ov IGC.igc_observable(h[], Ptr{Cchar}(pointer(g)), pointer(xs),
    Cint(length(xs)), Base.unsafe_convert(Ptr{Cdouble}, ov))
J = zeros(length(xs)^2)
GC.@preserve xs J IGC.igc_linearize(h[], pointer(xs), Cint(length(xs)), 10.0, 0.0, 0.0, pointer(J))
b = zeros(UInt8, 64)
GC.@preserve b IGC.igc_version(Ptr{Cchar}(pointer(b)), Cint(64))
GC.@preserve b IGC.igc_last_error_message(Ptr{Cchar}(pointer(b)), Cint(64))
IGC.igc_model_release(h[])

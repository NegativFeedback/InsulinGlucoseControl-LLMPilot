# src/ascii_aliases.jl — ASCII aliases for Unicode fields/properties.

""" ascii_field_aliases(T) -> NamedTuple — ASCII → Unicode field map. """
ascii_field_aliases(::Type) = NamedTuple()

ascii_field_aliases(::Type{<:UKFConfig}) = (alpha = :α, beta = :β, kappa = :κ, k = :κ)
ascii_field_aliases(::Type{<:UKFState}) = (x_hat = :x̂,)
ascii_field_aliases(::Type{<:EKFState}) = (x_hat = :x̂,)
ascii_field_aliases(::Type{<:MHEState}) = (x_hat = :x̂,)
ascii_field_aliases(::Type{<:FIEState}) = (x_hat = :x̂,)
ascii_field_aliases(::Type{<:SimulationTrace}) = (x_hat = :x̂,)
ascii_field_aliases(::Type{<:GaussianNoise}) = (sigma = :σ,)
ascii_field_aliases(::Type{<:ColoredNoise}) = (sigma = :σ,)

# Generated rather than written out eight times: this is pure boilerplate,
# and top-level `@eval` for generating global definitions is explicitly
# sanctioned by the SciML guide. `getfield` (never `x.field`) inside the
# body, or these would recurse forever.
for T in (:UKFConfig, :UKFState, :EKFState, :MHEState, :FIEState,
          :SimulationTrace, :GaussianNoise, :ColoredNoise)
    @eval begin
        function Base.getproperty(x::$T, s::Symbol)
            aliases = ascii_field_aliases(typeof(x))
            return getfield(x, get(aliases, s, s))
        end

        # Both spellings are advertised, so tab-completion and
        # `propertynames` surface the ASCII forms rather than hiding them.
        function Base.propertynames(x::$T, private::Bool = false)
            return (fieldnames(typeof(x))..., keys(ascii_field_aliases(typeof(x)))...)
        end
    end
end

""" resolve_ascii_kwarg — pick one of unicode/ascii alias, error if both given. """
function resolve_ascii_kwarg(unicode_value, ascii_value, default::Float64,
                             unicode_name::String, ascii_name::String)
    if unicode_value !== nothing && ascii_value !== nothing
        throw(ArgumentError(
            "both `$unicode_name` and `$ascii_name` were supplied, but they are aliases " *
            "for the same parameter — pass only one."))
    end
    unicode_value !== nothing && return Float64(unicode_value)
    ascii_value !== nothing && return Float64(ascii_value)
    return default
end

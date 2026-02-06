module BeamToyModel

using Healpix
using LinearAlgebra


include("./functions/realbeam.jl")
# Write your package code here.
export hello

hello(name::AbstractString="world") = "Hello, $name!"
end


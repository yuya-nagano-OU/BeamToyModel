module BeamToyModel

using Healpix
using LinearAlgebra


include("./functions/realbeam.jl")
include("./functions/harmonicbeam.jl")
# Write your package code here.
export gaussian_beam,elliptical_beam
export gaussian_harmonic

end


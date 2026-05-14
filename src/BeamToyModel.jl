module BeamToyModel

using Healpix
using LinearAlgebra


include("./functions/realbeam.jl")
include("./functions/harmonicbeam.jl")
include("./functions/tools.jl")

# real-space beams
export gaussian_beam, offset_gaussian_beam, elliptical_beam
export ring_sidelobe, ring_sidelobe_normalize

# harmonic-space beams
export gaussian_harmonic

# tools
export alm_idx, truncate_alm

end

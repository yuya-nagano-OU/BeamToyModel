module BeamToyModel

using Healpix
using LinearAlgebra


include("./functions/realbeam.jl")
include("./functions/harmonicbeam.jl")
include("./functions/tools.jl")

# real-space beams
export gaussian_beam, offset_gaussian_beam, elliptical_beam
export ring_sidelobe, ring_sidelobe_normalize
export beaded_ring_sidelobe, concentric_ring_sidelobe, spillover_sidelobe
export apply_baffle, combine_beams

# harmonic-space beams
export gaussian_harmonic

# tools
export alm_idx, truncate_alm

end

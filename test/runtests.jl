using BeamToyModel
using Healpix
using Test

@testset "BeamToyModel.jl" begin
    @testset "offset Gaussian beam" begin
        nside = 1
        fwhm = 0.5
        centered = gaussian_beam(nside, fwhm)
        offset_at_pole = offset_gaussian_beam(nside, fwhm, 0.0, 1.3)

        @test offset_at_pole.I isa HealpixMap{Float64, RingOrder}
        @test offset_at_pole.Q isa HealpixMap{Float64, RingOrder}
        @test offset_at_pole.U isa HealpixMap{Float64, RingOrder}
        @test offset_at_pole.sigma == centered.sigma
        @test offset_at_pole.I.pixels ≈ centered.I.pixels
        @test offset_at_pole.Q.pixels ≈ centered.Q.pixels
        @test offset_at_pole.U.pixels ≈ centered.U.pixels
    end
end

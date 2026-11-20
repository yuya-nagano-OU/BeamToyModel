using BeamToyModel
using Healpix
using Test

# Integral over the sphere by summing equal-area pixels.
sphere_integral(m::HealpixMap) = sum(m.pixels) * 4π / length(m.pixels)

pixel_angles(nside) = [pix2angRing(Resolution(nside), i) for i in 1:nside2npix(nside)]

# Every real-space beam is a co-polar beam: Q = I cos 2φ, U = -I sin 2φ.
function check_copolar(maps, nside)
    φ = last.(pixel_angles(nside))
    @test maps.I isa HealpixMap{Float64, RingOrder}
    @test maps.Q isa HealpixMap{Float64, RingOrder}
    @test maps.U isa HealpixMap{Float64, RingOrder}
    @test maps.Q.pixels ≈ maps.I.pixels .* cos.(2 .* φ)
    @test maps.U.pixels ≈ -maps.I.pixels .* sin.(2 .* φ)
end

@testset "BeamToyModel.jl" begin
    @testset "Gaussian beam" begin
        nside = 128
        fwhm = deg2rad(5.0)
        g = gaussian_beam(nside, fwhm)

        @test g.sigma ≈ fwhm / sqrt(8log(2))
        check_copolar(g, nside)
        @test sphere_integral(g.I) ≈ 1 rtol = 5e-3
        @test argmax(g.I.pixels) ≤ 4  # peak in the first ring around the north pole
    end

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

        nside = 128
        fwhm = deg2rad(5.0)
        θc, φc = deg2rad(30.0), deg2rad(60.0)
        o = offset_gaussian_beam(nside, fwhm, θc, φc)
        check_copolar(o, nside)
        @test sphere_integral(o.I) ≈ 1 rtol = 2e-3

        # The brightest pixel sits within one pixel of the requested center.
        θp, φp = pix2angRing(Resolution(nside), argmax(o.I.pixels))
        cosγ = sin(θp) * sin(θc) * cos(φp - φc) + cos(θp) * cos(θc)
        @test acos(clamp(cosγ, -1, 1)) < sqrt(4π / nside2npix(nside))
    end

    @testset "elliptical beam" begin
        nside = 128
        fwhm = deg2rad(5.0)

        circular = elliptical_beam(nside, fwhm, 1.0)
        reference = gaussian_beam(nside, fwhm)
        @test circular.I.pixels ≈ reference.I.pixels
        @test circular.Q.pixels ≈ reference.Q.pixels
        @test circular.U.pixels ≈ reference.U.pixels

        angles = pixel_angles(nside)
        θ, φ = first.(angles), last.(angles)
        dΩ = 4π / nside2npix(nside)
        for q in (1.3, 0.8)
            e = elliptical_beam(nside, fwhm, q)
            σ = e.sigma
            check_copolar(e, nside)
            @test sphere_integral(e.I) ≈ 1 rtol = 5e-3

            # Second moments: σ_x = q σ along φ = 0 and σ_y = σ along φ = π/2.
            x2 = sum(e.I.pixels .* (θ .* cos.(φ)) .^ 2) * dΩ
            y2 = sum(e.I.pixels .* (θ .* sin.(φ)) .^ 2) * dΩ
            @test x2 ≈ (q * σ)^2 rtol = 5e-3
            @test y2 ≈ σ^2 rtol = 5e-3
        end
    end

    @testset "ring sidelobe" begin
        nside = 128
        fwhm = deg2rad(5.0)
        σ = fwhm / sqrt(8log(2))
        θ0 = deg2rad(30.0)

        ring = ring_sidelobe(nside, fwhm, θ0)
        normalized = ring_sidelobe_normalize(nside, fwhm, θ0)
        check_copolar(ring, nside)
        check_copolar(normalized, nside)

        @test sphere_integral(normalized.I) ≈ 1 rtol = 2e-3

        # Peak lies on the ring.
        θpeak = pix2angRing(Resolution(nside), argmax(ring.I.pixels))[1]
        @test abs(θpeak - θ0) < sqrt(4π / nside2npix(nside))

        # Same profile; only the normalization differs.
        mask = normalized.I.pixels .> 1e-3 * maximum(normalized.I.pixels)
        @test ring.I.pixels[mask] ./ normalized.I.pixels[mask] ≈
              fill(sqrt(2π) * sin(θ0) / σ, count(mask))
    end

    @testset "harmonic Gaussian beam" begin
        lmax = 64
        fwhm = deg2rad(10.0)
        h = gaussian_harmonic(lmax, fwhm)
        σ = h.sigma
        @test σ ≈ fwhm / sqrt(8log(2))

        # Only T(l, m=0) and E, B(l, m=2) are non-zero, with B = i E.
        for l in 0:lmax, m in 0:l
            i = almIndex(h.blmT, l, m)
            m == 0 || @test h.blmT.alm[i] == 0
            if m == 2 && l ≥ 2
                @test h.blmE.alm[i] != 0
                @test h.blmB.alm[i] ≈ im * h.blmE.alm[i]
            else
                @test h.blmE.alm[i] == 0
                @test h.blmB.alm[i] == 0
            end
        end

        # Window functions: b_l^T = exp(-l(l+1)σ²/2) and b_l^P = b_l^T exp(2σ²),
        # matching healpy's gauss_beam(pol=True).
        for l in 2:lmax
            norm = sqrt((2l + 1) / 4π)
            bT = real(h.blmT.alm[almIndex(h.blmT, l, 0)]) / norm
            bP = -2 * real(h.blmE.alm[almIndex(h.blmE, l, 2)]) / norm
            @test bT ≈ exp(-0.5 * l * (l + 1) * σ^2)
            @test bP ≈ bT * exp(2σ^2)
        end

        # mmax < 2 leaves no room for the polarized m = 2 coefficients.
        h1 = gaussian_harmonic(lmax, fwhm; mmax=1)
        @test all(iszero, h1.blmE.alm)
        @test all(iszero, h1.blmB.alm)
        @test h1.blmT.alm[almIndex(h1.blmT, 10, 0)] ≈ h.blmT.alm[almIndex(h.blmT, 10, 0)]
    end

    @testset "harmonic vs real-space Gaussian beam" begin
        nside = 64
        fwhm = deg2rad(10.0)  # wide beam: σ² is large enough to resolve exp(±2σ²)
        lmax = 3nside - 1
        g = gaussian_beam(nside, fwhm)
        T, E, B = map2alm(PolarizedHealpixMap(g.I, g.Q, g.U); lmax=lmax, niter=3)
        h = gaussian_harmonic(lmax, fwhm)

        for l in 2:round(Int, 2 / h.sigma)
            i0 = almIndex(T, l, 0)
            i2 = almIndex(T, l, 2)
            rT = real(T.alm[i0]) / real(h.blmT.alm[i0])
            rE = real(E.alm[i2]) / real(h.blmE.alm[i2])
            rB = imag(B.alm[i2]) / imag(h.blmB.alm[i2])
            # Flat-sky normalization of the real-space beam costs ~σ²/3.
            @test rT ≈ 1 rtol = 3e-3
            @test rE ≈ 1 rtol = 3e-3
            @test rB ≈ 1 rtol = 3e-3
            # The polarized/temperature ratio must agree far more tightly.
            @test rE / rT ≈ 1 rtol = 1e-4
            @test rB / rT ≈ 1 rtol = 1e-3
        end
    end

    @testset "alm_idx" begin
        for (lmax, mmax) in ((8, 8), (8, 3))
            alm = Healpix.Alm(lmax, mmax, zeros(ComplexF64, Healpix.numberOfAlms(lmax, mmax)))
            for m in 0:mmax, l in m:lmax
                @test alm_idx(l, m, lmax) == almIndex(alm, l, m)
            end
            @test alm_idx(lmax, mmax, lmax) == Healpix.numberOfAlms(lmax, mmax)
        end
    end

    @testset "truncate_alm" begin
        lmax_in = 10
        value(c, l, m) = complex(100c + l, m)
        alm_in = zeros(ComplexF64, 3, alm_idx(lmax_in, lmax_in, lmax_in))
        for c in 1:3, m in 0:lmax_in, l in m:lmax_in
            alm_in[c, alm_idx(l, m, lmax_in)] = value(c, l, m)
        end

        for (lmax_out, mmax_out) in ((6, 6), (6, 2), (lmax_in, lmax_in))
            out = truncate_alm(alm_in; lmax_in=lmax_in, lmax_out=lmax_out, mmax_out=mmax_out)
            @test size(out) == (3, Healpix.numberOfAlms(lmax_out, mmax_out))
            @test all(
                out[c, alm_idx(l, m, lmax_out)] == value(c, l, m)
                for c in 1:3 for m in 0:mmax_out for l in m:lmax_out
            )
        end
    end
end

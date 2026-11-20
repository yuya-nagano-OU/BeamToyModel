using BeamToyModel
using Healpix
using Test

@testset "BeamToyModel.jl" begin
    @testset "Gaussian beam" begin
        nside = 128
        fwhm = deg2rad(5.0)
        g = gaussian_beam(nside, fwhm)

        # 全天積分が 1
        @test sum(g.I.pixels) * 4π / nside2npix(nside) ≈ 1 rtol = 5e-3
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

        # 最も明るいピクセルは指定した中心から 1 ピクセル以内
        nside = 128
        fwhm = deg2rad(5.0)
        θc = deg2rad(30.0)
        φc = deg2rad(60.0)
        res = Resolution(nside)
        npix = nside2npix(nside)
        o = offset_gaussian_beam(nside, fwhm, θc, φc)
        theta_peak, phi_peak = pix2angRing(res, argmax(o.I.pixels))
        cosγ = sin(theta_peak) * sin(θc) * cos(phi_peak - φc) + cos(theta_peak) * cos(θc)
        @test acos(clamp(cosγ, -1, 1)) < sqrt(4π / npix)
    end

    @testset "elliptical beam" begin
        nside = 128
        fwhm = deg2rad(5.0)
        q = 1.3
        e = elliptical_beam(nside, fwhm, q)

        # 全天積分が 1
        @test sum(e.I.pixels) * 4π / nside2npix(nside) ≈ 1 rtol = 5e-3
    end

    @testset "ring sidelobe" begin
        nside = 128
        fwhm = deg2rad(5.0)
        θ0 = deg2rad(30.0)
        ring_norm = ring_sidelobe_normalize(nside, fwhm, θ0)

        # 全天積分が 1
        @test sum(ring_norm.I.pixels) * 4π / nside2npix(nside) ≈ 1 rtol = 2e-3
    end

    @testset "harmonic vs real-space Gaussian beam" begin
        nside = 64
        fwhm = deg2rad(10.0)  # σ² が大きいので exp(±2σ²) の違いが見える
        lmax = 3nside - 1

        g = gaussian_beam(nside, fwhm)
        pmap = PolarizedHealpixMap(g.I, g.Q, g.U)
        blmT_real, blmE_real, blmB_real = map2alm(pmap; lmax=lmax, niter=3)
        h = gaussian_harmonic(lmax, fwhm)

        ls = 2:round(Int, 2 / h.sigma)
        ratio_T = Vector{Float64}(undef, length(ls))
        ratio_E = Vector{Float64}(undef, length(ls))
        ratio_B = Vector{Float64}(undef, length(ls))
        for (k, l) in enumerate(ls)
            i0 = almIndex(blmT_real, l, 0)
            i2 = almIndex(blmT_real, l, 2)
            ratio_T[k] = real(blmT_real.alm[i0]) / real(h.blmT.alm[i0])
            ratio_E[k] = real(blmE_real.alm[i2]) / real(h.blmE.alm[i2])
            ratio_B[k] = imag(blmB_real.alm[i2]) / imag(h.blmB.alm[i2])
        end

        # 実空間ビームは flat-sky の規格化なので ~σ²/3 ずれる
        @test maximum(abs.(ratio_T .- 1)) < 3e-3
        # 偏光と温度の比はもっと精度よく一致する
        @test maximum(abs.(ratio_E ./ ratio_T .- 1)) < 1e-4
        @test maximum(abs.(ratio_B ./ ratio_T .- 1)) < 1e-3
    end

    @testset "alm_idx" begin
        lmax = 8
        mmax = 3
        alm = Healpix.Alm(lmax, mmax, zeros(ComplexF64, Healpix.numberOfAlms(lmax, mmax)))
        idx_ours = Int[]
        idx_healpix = Int[]
        for m in 0:mmax
            for l in m:lmax
                push!(idx_ours, alm_idx(l, m, lmax))
                push!(idx_healpix, almIndex(alm, l, m))
            end
        end
        @test idx_ours == idx_healpix
    end

    @testset "truncate_alm" begin
        lmax_in = 10
        lmax_out = 6
        mmax_out = 2
        # (c, l, m) ごとに異なる値を入れておく
        alm_in = zeros(ComplexF64, 3, alm_idx(lmax_in, lmax_in, lmax_in))
        for c in 1:3
            for m in 0:lmax_in
                for l in m:lmax_in
                    alm_in[c, alm_idx(l, m, lmax_in)] = 100c + l + im * m
                end
            end
        end

        alm_out = truncate_alm(alm_in; lmax_in=lmax_in, lmax_out=lmax_out, mmax_out=mmax_out)
        alm_expected = zeros(ComplexF64, 3, Healpix.numberOfAlms(lmax_out, mmax_out))
        for c in 1:3
            for m in 0:mmax_out
                for l in m:lmax_out
                    alm_expected[c, alm_idx(l, m, lmax_out)] = 100c + l + im * m
                end
            end
        end
        @test alm_out == alm_expected
    end
end

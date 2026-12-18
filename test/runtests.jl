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

    @testset "offset Gaussian beam polarization" begin
        # 北極のガウシアンを ZYZ オイラー角 (α, β, γ) = (φc, θc, -φc + pol_angle) で
        # 剛体回転 (Wigner D と同じ) したものと一致する
        nside = 16
        fwhm = deg2rad(20.0)
        sigma = fwhm / (2 * sqrt(2 * log(2)))
        θc = deg2rad(100.0)
        φc = deg2rad(200.0)
        pol_angle = deg2rad(25.0)
        o = offset_gaussian_beam(nside, fwhm, θc, φc; pol_angle=pol_angle)

        α = φc
        β = θc
        γ = -φc + pol_angle
        Rz_α = [cos(α) -sin(α) 0; sin(α) cos(α) 0; 0 0 1]
        Ry_β = [cos(β) 0 sin(β); 0 1 0; -sin(β) 0 cos(β)]
        Rz_γ = [cos(γ) -sin(γ) 0; sin(γ) cos(γ) 0; 0 0 1]
        R = Rz_α * Ry_β * Rz_γ

        res = Resolution(nside)
        npix = nside2npix(nside)
        I_rot = Vector{Float64}(undef, npix)
        P_rot = Vector{ComplexF64}(undef, npix)
        for i in 1:npix
            theta, phi = pix2angRing(res, i)
            eθ = [cos(theta) * cos(phi), cos(theta) * sin(phi), -sin(theta)]
            eφ = [-sin(phi), cos(phi), 0.0]
            # 北極の座標系で見たピクセルの位置
            n0 = R' * [sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)]
            theta0 = acos(clamp(n0[3], -1, 1))
            phi0 = atan(n0[2], n0[1])
            eθ0 = [cos(theta0) * cos(phi0), cos(theta0) * sin(phi0), -sin(theta0)]
            eφ0 = [-sin(phi0), cos(phi0), 0.0]
            # 北極のビーム (Q = I cos 2φ, U = -I sin 2φ) の偏光の向き cos φ e_θ - sin φ e_φ を回転させる
            v = R * (cos(phi0) .* eθ0 .- sin(phi0) .* eφ0)
            psi = atan(sum(v .* eφ), sum(v .* eθ))
            I_rot[i] = exp(-theta0^2 / (2 * sigma^2)) / (2 * pi * sigma^2)
            P_rot[i] = I_rot[i] * exp(2im * psi)
        end

        @test o.I.pixels ≈ I_rot
        @test complex.(o.Q.pixels, o.U.pixels) ≈ P_rot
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

    @testset "beaded ring sidelobe" begin
        nside = 64
        fwhm = deg2rad(5.0)
        θ0 = deg2rad(30.0)
        nbead = 6
        b = beaded_ring_sidelobe(nside, fwhm, θ0, nbead)

        # 全天積分が 1
        @test sum(b.I.pixels) * 4π / nside2npix(nside) ≈ 1 rtol = 2e-3

        # 強度の b_lm は m が nbead の倍数のときだけ値を持つ
        lmax = 3nside - 1
        blmT = map2alm(b.I; lmax=lmax, niter=3)
        blm_on = Float64[]
        blm_off = Float64[]
        for m in 0:lmax
            for l in m:lmax
                if m % nbead == 0
                    push!(blm_on, abs(blmT.alm[almIndex(blmT, l, m)]))
                else
                    push!(blm_off, abs(blmT.alm[almIndex(blmT, l, m)]))
                end
            end
        end
        @test maximum(blm_off) < 1e-6 * maximum(blm_on)
    end

    @testset "concentric ring sidelobe" begin
        nside = 128
        fwhm = deg2rad(2.0)
        θs = deg2rad.([20.0, 30.0, 40.0])
        weights = [1.0, 0.5, 0.25]
        c = concentric_ring_sidelobe(nside, fwhm, θs, weights)
        res = Resolution(nside)
        npix = nside2npix(nside)

        # 全天積分が 1
        @test sum(c.I.pixels) * 4π / npix ≈ 1 rtol = 2e-3

        # 各リングのまわり (±5°) のパワーが weights の割合になる
        power = zeros(length(θs))
        for i in 1:npix
            theta, phi = pix2angRing(res, i)
            for k in eachindex(θs)
                if abs(theta - θs[k]) < deg2rad(5.0)
                    power[k] += c.I.pixels[i] * 4π / npix
                end
            end
        end
        @test power ≈ weights ./ sum(weights) rtol = 5e-3
    end

    @testset "spillover sidelobe" begin
        nside = 64
        fwhm = deg2rad(60.0)  # flat-sky のガウシアンでは規格化がずれる幅
        s = spillover_sidelobe(nside, fwhm, deg2rad(120.0), deg2rad(30.0))

        # 全天積分が 1
        @test sum(s.I.pixels) * 4π / nside2npix(nside) ≈ 1 rtol = 1e-3
    end

    @testset "spillover polarization" begin
        nside = 32
        fwhm = deg2rad(30.0)
        res = Resolution(nside)
        npix = nside2npix(nside)
        thetas = Vector{Float64}(undef, npix)
        phis = Vector{Float64}(undef, npix)
        for i in 1:npix
            theta, phi = pix2angRing(res, i)
            thetas[i] = theta
            phis[i] = phi
        end

        # ローブが北極にあるときは、他のビームと同じ co-polar パターンになる
        s0 = spillover_sidelobe(nside, fwhm, 0.0, 0.0)
        @test s0.Q.pixels ≈ s0.I.pixels .* cos.(2 .* phis)
        @test s0.U.pixels ≈ -s0.I.pixels .* sin.(2 .* phis)

        # ローブが赤道 (φc = 0) にあるとき、ローブ中心を通る赤道上では偏光の向きが一定
        pol_frac = 0.5
        pol_angle = pi / 8
        s = spillover_sidelobe(nside, fwhm, pi / 2, 0.0; pol_frac=pol_frac, pol_angle=pol_angle)
        equator = abs.(thetas .- pi / 2) .< 1e-10
        @test s.Q.pixels[equator] ≈ pol_frac .* s.I.pixels[equator] .* cos(2 * pol_angle)
        @test s.U.pixels[equator] ≈ pol_frac .* s.I.pixels[equator] .* sin(2 * pol_angle)

        # 偏光強度は pol_frac × I
        @test sqrt.(s.Q.pixels .^ 2 .+ s.U.pixels .^ 2) ≈ pol_frac .* s.I.pixels
    end

    @testset "forebaffle" begin
        nside = 32
        fwhm = deg2rad(10.0)
        θbaffle = deg2rad(15.0)
        σbaffle = deg2rad(3.0)
        baffle_floor = 1e-12

        # θbaffle までは元の値、十分外側では baffle_floor まで落ちる
        @test apply_baffle(5.0, θbaffle, θbaffle, σbaffle, baffle_floor) == 5.0
        @test apply_baffle(5.0, θbaffle + 10σbaffle, θbaffle, σbaffle, baffle_floor) ≈ baffle_floor rtol = 1e-6
        # もともと baffle_floor 以下の部分は持ち上げない
        @test apply_baffle(0.0, θbaffle + 10σbaffle, θbaffle, σbaffle, baffle_floor) == 0.0
        @test apply_baffle(1e-14, θbaffle + 10σbaffle, θbaffle, σbaffle, baffle_floor) <= 1e-14
        # θbaffle が nothing なら何もしない
        @test apply_baffle(5.0, pi, nothing, nothing, baffle_floor) == 5.0

        # 引数を渡すと、どの関数もバッフルをかけたマップを返す
        res = Resolution(nside)
        npix = nside2npix(nside)
        thetas = Vector{Float64}(undef, npix)
        for i in 1:npix
            theta, phi = pix2angRing(res, i)
            thetas[i] = theta
        end

        baffle = (θbaffle=θbaffle, σbaffle=σbaffle, baffle_floor=baffle_floor)
        θ0 = deg2rad(20.0)
        θs = deg2rad.([10.0, 20.0])
        beams = [
            (gaussian_beam(nside, fwhm), gaussian_beam(nside, fwhm; baffle...)),
            (offset_gaussian_beam(nside, fwhm, θ0, 0.0), offset_gaussian_beam(nside, fwhm, θ0, 0.0; baffle...)),
            (elliptical_beam(nside, fwhm, 1.3), elliptical_beam(nside, fwhm, 1.3; baffle...)),
            (ring_sidelobe(nside, fwhm, θ0), ring_sidelobe(nside, fwhm, θ0; baffle...)),
            (ring_sidelobe_normalize(nside, fwhm, θ0), ring_sidelobe_normalize(nside, fwhm, θ0; baffle...)),
            (beaded_ring_sidelobe(nside, fwhm, θ0, 6), beaded_ring_sidelobe(nside, fwhm, θ0, 6; baffle...)),
            (concentric_ring_sidelobe(nside, fwhm, θs, [1.0, 0.5]), concentric_ring_sidelobe(nside, fwhm, θs, [1.0, 0.5]; baffle...)),
            (spillover_sidelobe(nside, deg2rad(40.0), deg2rad(90.0), 0.0), spillover_sidelobe(nside, deg2rad(40.0), deg2rad(90.0), 0.0; baffle...)),
        ]
        for (nobaffle, withbaffle) in beams
            expected = apply_baffle.(nobaffle.I.pixels, thetas, θbaffle, σbaffle, baffle_floor)
            @test withbaffle.I.pixels ≈ expected
        end

        # 主ビームとサイドローブを足してからバッフルを一度だけかける
        f = 0.01
        main = gaussian_beam(nside, fwhm)
        side = spillover_sidelobe(nside, deg2rad(40.0), deg2rad(60.0), 0.0; pol_angle=deg2rad(30.0))
        nobaffle = combine_beams([main, side], [1 - f, f])
        withbaffle = combine_beams([main, side], [1 - f, f]; baffle...)
        P_main = complex.(main.Q.pixels, main.U.pixels)
        P_side = complex.(side.Q.pixels, side.U.pixels)
        P_nobaffle = complex.(nobaffle.Q.pixels, nobaffle.U.pixels)
        P_withbaffle = complex.(withbaffle.Q.pixels, withbaffle.U.pixels)
        @test P_nobaffle ≈ (1 - f) .* P_main .+ f .* P_side
        # フロアは成分ごとではなくビーム全体に対して決まる (遠方で f * baffle_floor にならない)。
        # 遠方の小さい値まで見るため、配列全体ではなくピクセルごとに比べる
        @test all(isapprox.(withbaffle.I.pixels, apply_baffle.(nobaffle.I.pixels, thetas, θbaffle, σbaffle, baffle_floor)))
        # Q, U は I と同じ割合で減衰する
        @test P_withbaffle ≈ P_nobaffle .* withbaffle.I.pixels ./ nobaffle.I.pixels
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

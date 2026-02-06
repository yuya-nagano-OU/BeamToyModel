function gaussian_harmonic(lmax::Int, fwhm::Real; mmax::Int=lmax)
    @assert 0 ≤ mmax ≤ lmax
    nalm = Healpix.numberOfAlms(lmax, mmax)  # 係数数 :contentReference[oaicite:2]{index=2}
    blmT = Healpix.Alm(lmax, mmax, zeros(ComplexF64, nalm))
    blmE = Healpix.Alm(lmax, mmax, zeros(ComplexF64, nalm))
    blmB = Healpix.Alm(lmax, mmax, zeros(ComplexF64, nalm))
    σ = fwhm / sqrt(8.0 * log(2.0))
    for l in 0:lmax
        # --- T: (l, m=0) のみ
        if 0 ≤ mmax
            i0 = almIndex(blmT, l, 0)
            blmT.alm[i0] = sqrt((2l + 1) / (4π)) * exp(-0.5 * l * (l + 1) * σ^2)
        end
        # --- E,B: (l, m=2) のみ（l>=2 かつ mmax>=2 のとき）
        if l ≥ 2 && mmax ≥ 2
            i2 = almIndex(blmT, l, 2)
            fac = sqrt((2l + 1) / (16π)) * exp(-0.5 * (l * (l + 1) + 4) * σ^2)
            blmE.alm[i2] = -fac
            blmB.alm[i2] = -im * fac
        end
    end
    return (blmT=blmT, blmE=blmE, blmB=blmB, sigma=σ)  # map2alm/alm2map と同様に T,E,B の並び :contentReference[oaicite:3]{index=3}
end


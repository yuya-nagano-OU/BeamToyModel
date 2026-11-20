function gaussian_beam(nside, fwhm)
    res = Resolution(nside)
    sigma = fwhm / (2 * sqrt(2 * log(2)))
    npix = nside2npix(nside)
    #maps = zeros(Float64, 3, npix)
    pixs = collect(1:npix)
    I = Vector{Float64}(undef, npix)
    Q = Vector{Float64}(undef, npix)
    U = Vector{Float64}(undef, npix)
    for i in eachindex(pixs)
        theta, phi = pix2angRing(res, i) # 1-indexed
        result = 1 / (2 * pi * sigma^2 ) .* exp.(
        -1 .* (theta.^2 ./ (2 * sigma^2 ))
    )
        I[i] = result
        Q[i] = result .* cos.(2 .* phi)
        U[i] = -result .* sin.(2 .* phi)
    end
    # Use pix2angNest instead if the map ordering is changed to NESTED.
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, sigma=sigma)
end

function offset_gaussian_beam(nside, fwhm, θc, φc)
    res = Resolution(nside)
    sigma = fwhm / (2 * sqrt(2 * log(2)))
    npix = nside2npix(nside)
    pixs = collect(1:npix)
    I = Vector{Float64}(undef, npix)
    Q = Vector{Float64}(undef, npix)
    U = Vector{Float64}(undef, npix)
    for i in eachindex(pixs)
        theta, phi = pix2angRing(res, i) # 1-indexed
        gamma = angular_distance(theta, phi, θc, φc)
        result = 1 / (2 * pi * sigma^2) * exp(-(gamma^2 / (2 * sigma^2)))
        I[i] = result
        Q[i] = result * cos(2 * phi)
        U[i] = -result * sin(2 * phi)
    end
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, sigma=sigma)
end

function angular_distance(θ1, φ1, θ2, φ2)
    cosγ = sin(θ1) * sin(θ2) * cos(φ1 - φ2) + cos(θ1) * cos(θ2)
    return acos(clamp(cosγ, -1, 1))
end

function elliptical_beam(nside, fwhm, q)
    res = Resolution(nside)
    sigma = fwhm / (2 * sqrt(2 * log(2)))
    npix = nside2npix(nside)
    #maps = zeros(Float64, 3, npix)
    pixs = collect(1:npix)
    I = Vector{Float64}(undef, npix)
    Q = Vector{Float64}(undef, npix)
    U = Vector{Float64}(undef, npix)
    for i in eachindex(pixs)
        theta, phi = pix2angRing(res, i) # 1-indexed
        # Widths are σ_x = q σ (along φ = 0) and σ_y = σ (along φ = π/2),
        # so the flat-sky normalization is 1 / (2π σ_x σ_y) = 1 / (2π σ^2 q).
        result = 1 / (2 * pi * sigma^2 * q) .* exp.(
        -(cos.(phi).^2 .+ q^2 .* sin.(phi).^2) .* (theta.^2 ./ (2 * sigma^2 * q^2))
    )
        I[i] = result
        Q[i] = result .* cos.(2 .* phi)
        U[i] = -result .* sin.(2 .* phi)
    end
    # Use pix2angNest instead if the map ordering is changed to NESTED.
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, sigma=sigma)
end


function ring_sidelobe_normalize(nside, fwhm, θ0)
    # Compute the Gaussian standard deviation.
    res = Resolution(nside)
    sigma = fwhm / (2 * sqrt(2 * log(2)))
    npix = nside2npix(nside)  # Total number of HEALPix pixels.
    I = Vector{Float64}(undef, npix)
    Q = Vector{Float64}(undef, npix)
    U = Vector{Float64}(undef, npix)
    # Pixel indices.
    pixs = collect(1:npix)  # Equivalent to Python's `np.linspace(0, npix-1, npix)`.
    # Evaluate the Gaussian profile.
    for i in eachindex(pixs)
        theta, phi = pix2angRing(res, i)
        result = (1 / (2 * pi*sqrt(2pi)* sin(θ0)* sigma)) * exp.(-(theta .- θ0).^2 / (2 * sigma^2))
        # Compute the Q and U components.
        I[i] = result
        Q[i] = result .* cos.(2 .* phi)
        U[i] = -result .* sin.(2 .* phi)
    end
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU)
end

function ring_sidelobe(nside, fwhm, θ0)
    # Compute the Gaussian standard deviation.
    res = Resolution(nside)
    sigma = fwhm / (2 * sqrt(2 * log(2)))
    npix = nside2npix(nside)  # Total number of HEALPix pixels.
    I = Vector{Float64}(undef, npix)
    Q = Vector{Float64}(undef, npix)
    U = Vector{Float64}(undef, npix)
    # Pixel indices.
    pixs = collect(1:npix)  # Equivalent to Python's `np.linspace(0, npix-1, npix)`.
    # Evaluate the Gaussian profile.
    for i in eachindex(pixs)
        theta, phi = pix2angRing(res, i)
        result = (1 / (2 * pi * sigma^2)) * exp.(-(theta .- θ0).^2 / (2 * sigma^2))
        # Compute the Q and U components.
        I[i] = result
        Q[i] = result .* cos.(2 .* phi)
        U[i] = -result .* sin.(2 .* phi)
    end
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU)
end

function beaded_ring_sidelobe(nside, fwhm, θ0, nbead, φ0=0.0)
    # ポンデリング型: 半径 θ0 のリング上に nbead 個のガウシアンを等間隔に並べる。
    # 強度の b_lm は m = 0, ±nbead, ±2nbead, ... にだけ値を持つ。
    res = Resolution(nside)
    sigma = fwhm / (2 * sqrt(2 * log(2)))
    npix = nside2npix(nside)
    pixs = collect(1:npix)
    I = Vector{Float64}(undef, npix)
    Q = Vector{Float64}(undef, npix)
    U = Vector{Float64}(undef, npix)
    φbeads = [φ0 + 2 * pi * k / nbead for k in 0:nbead-1]
    for i in eachindex(pixs)
        theta, phi = pix2angRing(res, i)
        result = 0.0
        for φk in φbeads
            gamma = angular_distance(theta, phi, θ0, φk)
            result += exp(-(gamma^2 / (2 * sigma^2)))
        end
        # 各ガウシアンを 1/(2πσ²) で規格化し、nbead で割って全天積分を 1 にする
        result = result / (2 * pi * sigma^2 * nbead)
        I[i] = result
        Q[i] = result * cos(2 * phi)
        U[i] = -result * sin(2 * phi)
    end
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, sigma=sigma)
end

function concentric_ring_sidelobe(nside, fwhm, θs, weights)
    # 同心リング: 半径 θs[k] のガウシアンリングを重み weights[k] で足し合わせる。
    # 各リングは ring_sidelobe_normalize と同じく全天積分 1 に規格化し、
    # 全体を sum(weights) で割る。weights[k] はリング k が持つパワーの割合になる。
    @assert length(θs) == length(weights)
    res = Resolution(nside)
    sigma = fwhm / (2 * sqrt(2 * log(2)))
    npix = nside2npix(nside)
    pixs = collect(1:npix)
    I = Vector{Float64}(undef, npix)
    Q = Vector{Float64}(undef, npix)
    U = Vector{Float64}(undef, npix)
    wsum = sum(weights)
    for i in eachindex(pixs)
        theta, phi = pix2angRing(res, i)
        result = 0.0
        for k in eachindex(θs)
            ring = (1 / (2 * pi * sqrt(2pi) * sin(θs[k]) * sigma)) * exp(-(theta - θs[k])^2 / (2 * sigma^2))
            result += weights[k] * ring
        end
        result = result / wsum
        I[i] = result
        Q[i] = result * cos(2 * phi)
        U[i] = -result * sin(2 * phi)
    end
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, sigma=sigma)
end

function spillover_sidelobe(nside, fwhm, θc, φc)
    # 遠方サイドローブ (spillover): (θc, φc) を中心とする幅の広いローブ。
    # 幅が広いと flat-sky のガウシアンでは規格化がずれるので、球面上のガウシアン
    # (Fisher 分布) exp(κ (cos γ - 1)) を使う。半値全幅が fwhm になるよう κ を決める。
    res = Resolution(nside)
    kappa = log(2) / (1 - cos(fwhm / 2))
    amp = kappa / (2 * pi * (1 - exp(-2 * kappa)))  # 全天積分が 1 になる係数
    npix = nside2npix(nside)
    pixs = collect(1:npix)
    I = Vector{Float64}(undef, npix)
    Q = Vector{Float64}(undef, npix)
    U = Vector{Float64}(undef, npix)
    for i in eachindex(pixs)
        theta, phi = pix2angRing(res, i)
        gamma = angular_distance(theta, phi, θc, φc)
        result = amp * exp(kappa * (cos(gamma) - 1))
        I[i] = result
        Q[i] = result * cos(2 * phi)
        U[i] = -result * sin(2 * phi)
    end
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, kappa=kappa)
end

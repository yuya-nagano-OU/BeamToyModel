function gaussian_beam(nside, fwhm; θbaffle=nothing, σbaffle=nothing, baffle_floor=1e-12)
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
        result = apply_baffle(result, theta, θbaffle, σbaffle, baffle_floor)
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

function offset_gaussian_beam(nside, fwhm, θc, φc; pol_frac=1.0, pol_angle=0.0, θbaffle=nothing, σbaffle=nothing, baffle_floor=1e-12)
    # 偏光は spillover_sidelobe と同じく、ビーム中心を極とした座標での co-polar パターン。
    # 北極のガウシアンをオイラー角 (φc, θc, -φc + pol_angle) で回転 (Wigner D) したものと同じになる。
    ψc = -φc + pol_angle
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
        result = apply_baffle(result, theta, θbaffle, σbaffle, baffle_floor)
        psi = transport_pol_angle(theta, phi, θc, φc, ψc)
        I[i] = result
        Q[i] = pol_frac * result * cos(2 * psi)
        U[i] = pol_frac * result * sin(2 * psi)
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

function bearing(θ1, φ1, θ2, φ2)
    # 点 1 から点 2 へ向かう大円の方位角 (北から東へ測る)
    return atan(sin(φ2 - φ1) * sin(θ2), sin(θ1) * cos(θ2) - cos(θ1) * sin(θ2) * cos(φ2 - φ1))
end

function transport_pol_angle(theta, phi, θc, φc, ψc)
    # 点 (θc, φc) での偏光角 ψc を、大円に沿ってピクセル (theta, phi) まで平行移動した偏光角。
    # 偏光角は各点の e_θ から e_φ の向きに測る (Q = cos 2ψ, U = sin 2ψ)。
    # 平行移動では大円の進行方向との角度が保たれるので、
    # ψ = ψc + (c → n の方位角) - (n → c の方位角)  (mod π) になる。
    # (θc, φc) を極とした座標での co-polar パターン (Ludwig-3) と同じもの。
    if sin(θc) == 0
        # 中心が北極のときは方位角が退化するので、子午線に沿って運ぶ式を直接使う
        return ψc + φc - phi
    end
    return ψc + bearing(θc, φc, theta, phi) - bearing(theta, phi, θc, φc)
end

function apply_baffle(result, theta, θbaffle, σbaffle, baffle_floor)
    # フォアバッフルによる減衰。望遠鏡の光軸 (北極) からの角度 theta で決まる。
    # θbaffle までは result のまま。そこから外側は幅 σbaffle のガウシアンで
    # 強度 baffle_floor (マップと同じ単位の絶対値) まで落ちていく。
    # もともと baffle_floor 以下の部分 (0 だったところなど) は持ち上げない。
    # θbaffle が nothing のときは何もしない。
    #
    # result * g + (1 - g) * min(result, baffle_floor) の min を
    # 滑らかな min (result * baffle_floor / (result + baffle_floor)) に置き換えている。
    # min のままだと result = baffle_floor の等高線で傾きが折れ、b_lm が高い l まで残る。
    # 滑らかな min は min 以下なので、値を持ち上げることはない。
    # その代わり result ≈ baffle_floor の付近は min より小さくなる (result = baffle_floor で約半分)。
    if θbaffle === nothing
        return result
    end
    @assert σbaffle !== nothing "θbaffle を指定するときは σbaffle も指定してください"
    if theta <= θbaffle
        return result
    end
    if result <= 0
        return result
    end
    g = exp(-(theta - θbaffle)^2 / (2 * σbaffle^2))
    smooth_min = result * baffle_floor / (result + baffle_floor)
    return result * g + (1 - g) * smooth_min
end

function combine_beams(beams, weights; θbaffle=nothing, σbaffle=nothing, baffle_floor=1e-12)
    # 複数のビーム (主ビーム + サイドローブなど) を重み weights で足し合わせ、
    # その後でフォアバッフルを一度だけかける。
    # 各ビームはバッフルなしで作っておくこと。成分ごとにかけてから足すと、
    # 重みの分だけフロアの値がずれる (f 倍したサイドローブのフロアは f * baffle_floor になる)。
    # 全体は sum(weights) で割る。weights = [1 - f, f] なら主ビームのパワーが 1 - f、
    # サイドローブのパワーが f になる。
    # Q, U は I と同じ割合で減衰させる (偏光度を保つ)。
    @assert length(beams) == length(weights)
    nside = beams[1].I.resolution.nside
    res = Resolution(nside)
    npix = nside2npix(nside)
    pixs = collect(1:npix)
    I = Vector{Float64}(undef, npix)
    Q = Vector{Float64}(undef, npix)
    U = Vector{Float64}(undef, npix)
    wsum = sum(weights)
    for k in eachindex(beams)
        @assert beams[k].I.resolution.nside == nside "nside をそろえてください"
    end
    for i in eachindex(pixs)
        theta, phi = pix2angRing(res, i)
        result = 0.0
        resultQ = 0.0
        resultU = 0.0
        for k in eachindex(beams)
            result += weights[k] * beams[k].I[i]
            resultQ += weights[k] * beams[k].Q[i]
            resultU += weights[k] * beams[k].U[i]
        end
        result = result / wsum
        resultQ = resultQ / wsum
        resultU = resultU / wsum
        baffled = apply_baffle(result, theta, θbaffle, σbaffle, baffle_floor)
        ratio = 1.0
        if result > 0
            ratio = baffled / result
        end
        I[i] = baffled
        Q[i] = ratio * resultQ
        U[i] = ratio * resultU
    end
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU)
end

function elliptical_beam(nside, fwhm, q; θbaffle=nothing, σbaffle=nothing, baffle_floor=1e-12)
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
        result = apply_baffle(result, theta, θbaffle, σbaffle, baffle_floor)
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


function ring_sidelobe_normalize(nside, fwhm, θ0; θbaffle=nothing, σbaffle=nothing, baffle_floor=1e-12)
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
        result = apply_baffle(result, theta, θbaffle, σbaffle, baffle_floor)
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

function ring_sidelobe(nside, fwhm, θ0; θbaffle=nothing, σbaffle=nothing, baffle_floor=1e-12)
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
        result = apply_baffle(result, theta, θbaffle, σbaffle, baffle_floor)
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

function beaded_ring_sidelobe(nside, fwhm, θ0, nbead, φ0=0.0; θbaffle=nothing, σbaffle=nothing, baffle_floor=1e-12)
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
        result = apply_baffle(result, theta, θbaffle, σbaffle, baffle_floor)
        I[i] = result
        Q[i] = result * cos(2 * phi)
        U[i] = -result * sin(2 * phi)
    end
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, sigma=sigma)
end

function concentric_ring_sidelobe(nside, fwhm, θs, weights; θbaffle=nothing, σbaffle=nothing, baffle_floor=1e-12)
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
        result = apply_baffle(result, theta, θbaffle, σbaffle, baffle_floor)
        I[i] = result
        Q[i] = result * cos(2 * phi)
        U[i] = -result * sin(2 * phi)
    end
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, sigma=sigma)
end

function spillover_sidelobe(nside, fwhm, θc, φc; pol_frac=1.0, pol_angle=0.0, θbaffle=nothing, σbaffle=nothing, baffle_floor=1e-12)
    # 遠方サイドローブ (spillover): (θc, φc) を中心とする幅の広いローブ。
    # 幅が広いと flat-sky のガウシアンでは規格化がずれるので、球面上のガウシアン
    # (Fisher 分布) exp(κ (cos γ - 1)) を使う。半値全幅が fwhm になるよう κ を決める。
    #
    # 偏光はローブ中心を極とした座標での co-polar パターンにする (ローブの中で偏光の向きがそろう)。
    # ローブ中心での偏光角は、光軸 (北極) の偏光方向を子午線に沿って運んだ -φc を基準に
    # pol_angle だけ回したもの。偏光度は pol_frac。
    ψc = -φc + pol_angle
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
        result = apply_baffle(result, theta, θbaffle, σbaffle, baffle_floor)
        psi = transport_pol_angle(theta, phi, θc, φc, ψc)
        I[i] = result
        Q[i] = pol_frac * result * cos(2 * psi)
        U[i] = pol_frac * result * sin(2 * psi)
    end
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, kappa=kappa)
end

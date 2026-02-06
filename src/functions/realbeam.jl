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
    # ※ordering=:NEST を選ぶなら pix2angNest を使う方が筋が良い（下に補足）
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, sigma=sigma)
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
        result = 1 / (2 * pi * sigma^2 * q^2) .* exp.(
        -(cos.(phi).^2 .+ q^2 .* sin.(phi).^2) .* (theta.^2 ./ (2 * sigma^2 * q^2))
    )
        I[i] = result
        Q[i] = result .* cos.(2 .* phi)
        U[i] = -result .* sin.(2 .* phi)
    end
    # ※ordering=:NEST を選ぶなら pix2angNest を使う方が筋が良い（下に補足）
    mI = HealpixMap{Float64, RingOrder}(I)
    mQ = HealpixMap{Float64, RingOrder}(Q)
    mU = HealpixMap{Float64, RingOrder}(U)

    return (I=mI, Q=mQ, U=mU, sigma=sigma)
end

function elliptical_beam(nside, fwhm, q)
    sigma = fwhm / (2 * sqrt(2 * log(2)))
    npix = nside2npix(nside)
    maps = zeros(Float64, 3, npix)
    pixs = collect(1:npix)
    theta, phi = pix2ang(nside, pixs) # 1-indexed
    result = 1 / (2 * pi * sigma^2 * q^2) .* exp.(
        -(cos.(phi).^2 .+ q^2 .* sin.(phi).^2) .* (theta.^2 ./ (2 * sigma^2 * q^2))
    )
    maps[1, :] .= result
    maps[2, :] .= result .* cos.(2 .* phi)
    maps[3, :] .= -result .* sin.(2 .* phi)
    return maps
end
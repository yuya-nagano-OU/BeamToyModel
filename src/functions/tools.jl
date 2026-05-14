function alm_idx(l, m::Integer, lmax::Integer)
    return Int(m * (2 * lmax + 1 - m) // 2 + l)+1
end

function truncate_alm(alm; lmax_in, lmax_out, mmax_out)
    size_out = alm_idx(lmax_out,mmax_out,lmax_out)
    alm_new = zeros(ComplexF64, 3, size_out)
    for m in 0:mmax_out
        idx_start_out = alm_idx(m,m,lmax_out)
        idx_stop_out = alm_idx(lmax_out, m,lmax_out)
        idx_start_in = alm_idx(m, m,lmax_in)
        idx_stop_in = alm_idx(lmax_out, m, lmax_in)
        
        alm_new[1, idx_start_out:idx_stop_out] = alm[1, idx_start_in:idx_stop_in]
        alm_new[2, idx_start_out:idx_stop_out] = alm[2, idx_start_in:idx_stop_in]
        alm_new[3, idx_start_out:idx_stop_out] = alm[3, idx_start_in:idx_stop_in]
    end
    
    return alm_new
end
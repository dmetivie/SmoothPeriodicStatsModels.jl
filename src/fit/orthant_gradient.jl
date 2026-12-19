# # The gradient of the fixed-order QMC emission, by reverse accumulation through the separation of variables
#
# For one lattice point: tᵢ = sᵢ (cᵢ - Σ_{l<i} L_il z_l) / L_ii, pᵢ = Φ(tᵢ), zᵢ = sᵢ Φ⁻¹(uᵢ pᵢ), f = ∏ pᵢ; the estimate
# is the mean of f over the points. The adjoint of log f runs the sites backwards, and the gradient of the log of the
# estimate is the f-weighted mean of the points' gradients. The adjoint of the Cholesky factor L goes to the correlation
# C by the Cholesky adjoint (Murray 2016), and to the range through ∂C_ab/∂R = C_ab h_ab / R².

struct _QMCGradWork
    L::Matrix{Float64}
    Lbar::Matrix{Float64}
    S::Matrix{Float64}
    z::Vector{Float64}
    t::Vector{Float64}
    q::Vector{Float64}
    u::Vector{Float64}
    sg::Vector{Float64}
    cc::Vector{Float64}
    sbar::Vector{Float64}
    cbar::Vector{Float64}
    shift::Vector{Float64}
end
_QMCGradWork(D) = _QMCGradWork(zeros(D, D), zeros(D, D), zeros(D, D), (zeros(D) for _ in 1:9)...)

# log P̂, with ∂ log P̂ / ∂c written in `cbar_out` (site order) and ∂ log P̂ / ∂R returned; C = exp(-h / R).
function _fixed_qmc_gradient!(cbar_out, g::_QMCGradWork, C, h, R, y, c, order, M, shift, rich)
    D = length(c)
    L, Lbar = g.L, g.Lbar
    for b in 1:D, a in 1:D
        L[a, b] = C[order[a], order[b]]
    end
    cholesky!(Symmetric(L, :L))
    for b in 1:D, a in 1:b-1
        L[a, b] = 0.0
    end
    for i in 1:D
        g.sg[i] = y[order[i]] ? 1.0 : -1.0
        g.cc[i] = c[order[i]]
    end
    z, t, q, u, sg, cc, sbar, cbar = g.z, g.t, g.q, g.u, g.sg, g.cc, g.sbar, g.cbar
    fill!(Lbar, 0.0)
    fill!(cbar, 0.0)
    total = 0.0
    @inbounds for j in 1:M
        f = 1.0
        for i in 1:D
            s = 0.0
            for l in 1:i-1
                s += L[i, l] * z[l]
            end
            t[i] = sg[i] * (cc[i] - s) / L[i, i]
            pr = _Phi(t[i])
            f *= pr
            if i < D
                v = j * rich[i] + shift[i]
                v -= floor(v)
                u[i] = 1 - abs(2v - 1)
                q[i] = _Phiinv(max(u[i] * pr, floatmin(Float64)))
                z[i] = sg[i] * q[i]
            end
        end
        total += f
        f == 0 && continue
        for i in D:-1:1
            zbar = 0.0
            for m in i+1:D
                zbar += sbar[m] * L[m, i]
            end
            tb = exp(_lnphi(t[i]) - _lnPhi(t[i]))
            i < D && (tb += zbar * sg[i] * u[i] * exp(_lnphi(t[i]) - _lnphi(q[i])))
            sbar[i] = -tb * sg[i] / L[i, i]
            cbar[i] += f * tb * sg[i] / L[i, i]
            Lbar[i, i] -= f * tb * t[i] / L[i, i]
            fs = f * sbar[i]
            for l in 1:i-1
                Lbar[i, l] += fs * z[l]
            end
        end
    end
    if total == 0
        fill!(cbar_out, 0.0)
        return -Inf, 0.0
    end
    for i in 1:D
        cbar_out[order[i]] = cbar[i] / total
    end
    Lbar ./= total
    # The Cholesky adjoint: S = L⁻ᵀ Φ(Lᵀ L̄) L⁻¹, Φ the lower triangle with half the diagonal; Ḡ = (S + Sᵀ) / 2.
    S = g.S
    mul!(S, transpose(L), Lbar)
    for b in 1:D
        S[b, b] /= 2
        for a in 1:b-1
            S[a, b] = 0.0
        end
    end
    ldiv!(transpose(LowerTriangular(L)), S)
    rdiv!(S, LowerTriangular(L))
    dR = 0.0
    for b in 1:D, a in 1:D
        pa, pb = order[a], order[b]
        dR += 0.5 * (S[a, b] + S[b, a]) * C[pa, pb] * h[pa, pb]
    end
    return log(total / M), dR / R^2
end

# The log-emissions `LL` (N × K) of a spatial HMM by `FixedQMC` with the site orders `orders` (D × N × K), with
# ∂LL/∂c (`cbar`, D × N × K) and ∂LL/∂R (`Rbar`, N × K).
function _fixed_qmc_gradients!(LL, cbar, Rbar, hmm, Y, lag_cat, n2t, est::FixedQMC, QMC_m, orders)
    N, K, D = size(Y, 2), size(hmm, 1), size(hmm, 2)
    Cs = _spatial_correlations(hmm, n2t)
    M = something(est.points, D * QMC_m)
    rich = _richtmyer(D)
    chunks = collect(Iterators.partition(1:N, max(1, cld(N, 8 * Threads.nthreads()))))
    tasks = map(chunks) do ns
        Threads.@spawn begin
            g = _QMCGradWork(D)
            c = zeros(D)
            for n in ns
                t = n2t[n]
                y = view(Y, :, n)
                for k in 1:K
                    for i in 1:D
                        c[i] = quantile(Normal(), hmm.B[k, t, i, lag_cat[i, n]])
                    end
                    _qmc_shift!(g.shift, est.seed, n, k)
                    LL[n, k], Rbar[n, k] = _fixed_qmc_gradient!(view(cbar, :, n, k), g, Cs[(k, t)], hmm.h, hmm.R[k, t],
                        y, c, view(orders, :, n, k), M, g.shift, rich)
                end
            end
        end
    end
    foreach(wait, tasks)
    return LL
end

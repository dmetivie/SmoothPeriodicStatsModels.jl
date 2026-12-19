# # The orthant probability of the spatial emission
#
# In state k at period index t, site i is wet iff X_i < c_i, with X ~ N(0, C), C = exp(-h / R[k, t]) and
# c_i = Φ⁻¹(B[k, t, i, lag]). The emission probability of an observation y is then the orthant probability
# P(sᵢ (cᵢ - Xᵢ) > 0 for all i), sᵢ = +1 for a wet site and -1 for a dry one. Three estimators:
#
# - `RandomQMC`, MvNormalCDF's quasi-Monte-Carlo with new random shifts at each call: unbiased, noisy;
# - `FixedQMC`, the same separation of variables (Genz 1992) with the site order of Genz & Bretz chosen from the
#   current parameters, a Richtmyer lattice with the tent transform, and one fixed shift per (observation, state):
#   unbiased, and a smooth deterministic function of the parameters as long as the order is kept;
# - `EPOrthant`, expectation propagation with indicator sites (Cunningham, Hennig & Lacoste-Julien 2011), corrected by
#   the pairs of sites (Opper, Paquet & Winther 2013): deterministic, with a bias of a few 1e-4 nats per observation
#   on 37 sites.

"""
    OrthantEstimator

How the emission probability of the spatial HMM, a Gaussian orthant probability, is computed.
"""
abstract type OrthantEstimator end

"""
    RandomQMC()

The emission probability of the spatial HMM by MvNormalCDF's quasi-Monte-Carlo, with new random shifts at each call.
"""
struct RandomQMC <: OrthantEstimator end

"""
    FixedQMC(; points = nothing, seed = 0)

The emission probability of the spatial HMM by quasi-Monte-Carlo with a fixed site order and fixed points.

`points` is the number of lattice points, `D * QMC_m` by default; `seed` fixes the shift of each observation and state.
"""
struct FixedQMC <: OrthantEstimator
    points::Union{Nothing,Int}
    seed::UInt64
end
function FixedQMC(; points=nothing, seed=0)
    points === nothing || points >= 1 || throw(ArgumentError("`points` must be positive, got $points"))
    return FixedQMC(points, UInt64(seed))
end

"""
    EPOrthant(; correction = :opw, tol = 1e-5, maxsweeps = 50)

The emission probability of the spatial HMM by expectation propagation, corrected by the pairs of sites.

`correction` is `:opw` (Opper, Paquet & Winther's second order), `:pairs` (the sum of the logs of the pair terms) or
`:none`.
"""
struct EPOrthant <: OrthantEstimator
    correction::Symbol
    tol::Float64
    maxsweeps::Int
end
function EPOrthant(; correction=:opw, tol=1e-5, maxsweeps=50)
    correction in (:opw, :pairs, :none) ||
        throw(ArgumentError("`correction` is `:opw`, `:pairs` or `:none`, not $(repr(correction))"))
    tol > 0 || throw(ArgumentError("`tol` must be positive, got $tol"))
    maxsweeps >= 1 || throw(ArgumentError("`maxsweeps` must be positive, got $maxsweeps"))
    return EPOrthant(correction, Float64(tol), Int(maxsweeps))
end

# ## The normal pieces, stable in the tails

@inline _Phi(x) = 0.5 * erfc(-x / sqrt(2))
@inline _Phiinv(p) = -sqrt(2) * erfcinv(2p)
@inline _lnphi(z) = -0.5 * (z * z + log(2π))
@inline _lnPhi(z) = z >= -30 ? log(erfc(-z / sqrt(2))) - log(2.0) : -0.5 * (z * z + log(2π)) - log(-z)
@inline _mills(z) = exp(_lnphi(z) - _lnPhi(z))   # φ(z) / Φ(z)

# The fractional parts of the square roots of the first `D` primes: the generator of the Richtmyer lattice.
function _richtmyer(D)
    primes = Int[]
    n = 2
    while length(primes) < D
        all(n % p != 0 for p in primes if p * p <= n) && push!(primes, n)
        n += 1
    end
    return [sqrt(p) % 1 for p in primes]
end

# The shift of the lattice of observation `n` in state `k`.
_qmc_shift!(shift, seed, n, k) = rand!(Xoshiro(hash((seed, n, k))), shift)

# ## Separation of variables with a fixed order

struct _QMCWork
    L::Matrix{Float64}
    Cw::Matrix{Float64}
    Lg::Matrix{Float64}
    z::Vector{Float64}
    sg::Vector{Float64}
    cc::Vector{Float64}
    ybar::Vector{Float64}
    order::Vector{Int}
    shift::Vector{Float64}
end
_QMCWork(D) = _QMCWork(zeros(D, D), zeros(D, D), zeros(D, D), zeros(D), zeros(D), zeros(D), zeros(D), collect(1:D),
    zeros(D))

# The site order of Genz & Bretz: the most constrained site first, given the conditional means of the sites placed.
function _site_order!(w::_QMCWork, C, y, c)
    D = length(c)
    order, Cw, L, ybar = w.order, w.Cw, w.Lg, w.ybar
    order .= 1:D
    Cw .= C
    fill!(L, 0.0)
    for i in 1:D
        best, jb = Inf, i
        for j in i:D
            s, v = 0.0, Cw[j, j]
            for l in 1:i-1
                s += L[j, l] * ybar[l]
                v -= L[j, l]^2
            end
            t = (c[order[j]] - s) / sqrt(max(v, 1e-12))
            prob = y[order[j]] ? _Phi(t) : _Phi(-t)
            prob < best && ((best, jb) = (prob, j))
        end
        if jb != i
            order[i], order[jb] = order[jb], order[i]
            for l in 1:D
                Cw[i, l], Cw[jb, l] = Cw[jb, l], Cw[i, l]
            end
            for l in 1:D
                Cw[l, i], Cw[l, jb] = Cw[l, jb], Cw[l, i]
            end
            for l in 1:i-1
                L[i, l], L[jb, l] = L[jb, l], L[i, l]
            end
        end
        s, v = 0.0, Cw[i, i]
        for l in 1:i-1
            s += L[i, l] * ybar[l]
            v -= L[i, l]^2
        end
        L[i, i] = sqrt(max(v, 1e-12))
        for j in i+1:D
            acc = Cw[j, i]
            for l in 1:i-1
                acc -= L[j, l] * L[i, l]
            end
            L[j, i] = acc / L[i, i]
        end
        t = (c[order[i]] - s) / L[i, i]
        ybar[i] = y[order[i]] ? -exp(_lnphi(t) - _lnPhi(t)) : exp(_lnphi(t) - _lnPhi(-t))
    end
    return order
end

# log P(orthant) with the sites in `order`, `M` lattice points and the shift `shift`.
function _fixed_qmc_logprob!(w::_QMCWork, C, y, c, order, M, shift, rich)
    D = length(c)
    L = w.L
    for b in 1:D, a in 1:D
        L[a, b] = C[order[a], order[b]]
    end
    cholesky!(Symmetric(L, :L))
    for i in 1:D
        w.sg[i] = y[order[i]] ? 1.0 : -1.0
        w.cc[i] = c[order[i]]
    end
    z, sg, cc = w.z, w.sg, w.cc
    total = 0.0
    @inbounds for j in 1:M
        f = 1.0
        for i in 1:D
            s = 0.0
            for l in 1:i-1
                s += L[i, l] * z[l]
            end
            pr = _Phi(sg[i] * (cc[i] - s) / L[i, i])   # the probability of the observed side
            f *= pr
            if i < D
                u = j * rich[i] + shift[i]
                u -= floor(u)
                u = 1 - abs(2u - 1)
                z[i] = sg[i] * _Phiinv(max(u * pr, floatmin(Float64)))
            end
        end
        total += f
    end
    return log(total / M)
end

# ## Expectation propagation with indicator sites (R&W Alg. 3.5; the marginal likelihood as GPML's `infEP`)

struct _EPWork
    τ::Vector{Float64}
    ν::Vector{Float64}
    τold::Vector{Float64}
    νold::Vector{Float64}
    si::Vector{Float64}
    μ::Vector{Float64}
    sW::Vector{Float64}
    B::Matrix{Float64}
    Σ::Matrix{Float64}
    V::Matrix{Float64}
end
_EPWork(D) = _EPWork((zeros(D) for _ in 1:7)..., zeros(D, D), zeros(D, D), zeros(D, D))

# The moments of N(μc, σc²) × 1{s (c - x) > 0}, and the log of its mass.
@inline function _tilted(s, c, μc, σc2)
    den = sqrt(σc2)
    z = s * (c - μc) / den
    r = _mills(z)
    return μc - s * σc2 * r / den, σc2 - σc2^2 * r * (z + r) / den^2, _lnPhi(z)
end

# Σ and μ of the current sites, from scratch; returns the Cholesky factor of I + S̃^½ C S̃^½.
function _ep_recompute!(w::_EPWork, C)
    w.sW .= sqrt.(w.τ)
    D = length(w.τ)
    @inbounds for j in 1:D, i in 1:D
        w.B[i, j] = w.sW[i] * C[i, j] * w.sW[j] + (i == j)
    end
    L = cholesky!(Symmetric(w.B, :U))
    w.V .= w.sW .* C
    ldiv!(L.L, w.V)
    w.Σ .= C
    mul!(w.Σ, w.V', w.V, -1.0, 1.0)
    mul!(w.μ, w.Σ, w.ν)
    return L
end

function _ep!(w::_EPWork, C, y, c; damping, tol, maxsweeps)
    D = length(c)
    τ, ν, Σ, μ = w.τ, w.ν, w.Σ, w.μ
    fill!(τ, 0.0)
    fill!(ν, 0.0)
    Σ .= C
    fill!(μ, 0.0)
    converged = false
    L = nothing
    for _ in 1:maxsweeps
        w.τold .= τ
        w.νold .= ν
        for i in 1:D
            Σii = Σ[i, i]
            τc = 1 / Σii - τ[i]
            νc = μ[i] / Σii - ν[i]
            σc2 = 1 / τc
            μh, σh2, _ = _tilted(y[i] ? 1.0 : -1.0, c[i], νc * σc2, σc2)
            τnew = max(damping * (1 / σh2 - τc) + (1 - damping) * τ[i], 0.0)
            Δτ = τnew - τ[i]
            ν[i] = damping * (μh / σh2 - νc) + (1 - damping) * ν[i]
            τ[i] = τnew
            w.si .= view(Σ, :, i)
            BLAS.ger!(-Δτ / (1 + Δτ * w.si[i]), w.si, w.si, Σ)
            mul!(μ, Σ, ν)
        end
        L = _ep_recompute!(w, C)
        if maximum(abs, τ .- w.τold) < tol && maximum(abs, ν .- w.νold) < tol
            converged = true
            break
        end
    end
    lZ, t1, t2, t3, t4 = 0.0, 0.0, 0.0, 0.0, 0.0
    for i in eachindex(c)
        τn = 1 / Σ[i, i] - τ[i]
        νn = μ[i] / Σ[i, i] - ν[i]
        _, _, l = _tilted(y[i] ? 1.0 : -1.0, c[i], νn / τn, 1 / τn)
        lZ += l
        t2 += νn * ((τ[i] / τn * νn - 2ν[i]) / (τ[i] + τn))
        t3 += ν[i]^2 / (τn + τ[i])
        t4 += log1p(τ[i] / τn)
    end
    t1 = dot(ν, Σ, ν)
    logdetB = 2 * sum(i -> log(L.factors[i, i]), 1:D)
    return -0.5 * logdetB + lZ + t1 / 2 + t2 / 2 - t3 / 2 + t4 / 2, converged
end

# P(X > h, Y > k) for a standard bivariate normal with correlation r (Genz's BVND, after Drezner & Wesolowsky 1990).
function _bvnu(h, k, r)
    (h == Inf || k == Inf) && return 0.0
    h == -Inf && return _Phi(-k)
    k == -Inf && return _Phi(-h)
    x, w = abs(r) < 0.3 ? _GL6 : abs(r) < 0.75 ? _GL12 : _GL20
    hk = h * k
    bvn = 0.0
    if abs(r) < 0.925
        hs = (h^2 + k^2) / 2
        asr = asin(r)
        for i in eachindex(x), sg in (-1, 1)
            sn = sin(asr * (sg * x[i] + 1) / 2)
            bvn += w[i] * exp((sn * hk - hs) / (1 - sn^2))
        end
        return clamp(bvn * asr / (4π) + _Phi(-h) * _Phi(-k), 0.0, 1.0)
    end
    if r < 0
        k = -k
        hk = -hk
    end
    if abs(r) < 1
        as = (1 - r) * (1 + r)
        a = sqrt(as)
        bs = (h - k)^2
        c = (4 - hk) / 8
        d = (12 - hk) / 16
        asr = -(bs / as + hk) / 2
        asr > -100 && (bvn = a * exp(asr) * (1 - c * (bs - as) * (1 - d * bs / 5) / 3 + c * d * as^2 / 5))
        if -hk < 100
            b = sqrt(bs)
            bvn -= exp(-hk / 2) * sqrt(2π) * _Phi(-b / a) * b * (1 - c * bs * (1 - d * bs / 5) / 3)
        end
        a /= 2
        for i in eachindex(x), sg in (-1, 1)
            xs = (a * (sg * x[i] + 1))^2
            rs = sqrt(1 - xs)
            asr = -(bs / xs + hk) / 2
            asr > -100 || continue
            bvn += a * w[i] * exp(asr) * (exp(-hk * (1 - rs) / (2 * (1 + rs))) / rs - (1 + c * xs * (1 + d * xs)))
        end
        bvn = -bvn / (2π)
    end
    r > 0 && return clamp(bvn + _Phi(-max(h, k)), 0.0, 1.0)
    return clamp(-bvn + max(0.0, _Phi(-h) - _Phi(-k)), 0.0, 1.0)
end

# The positive nodes and weights of the Gauss–Legendre rule with n points (Golub–Welsch).
function _gauss_legendre_half(n)
    β = [k / sqrt(4k^2 - 1) for k in 1:n-1]
    E = eigen(SymTridiagonal(zeros(n), β))
    keep = E.values .> 0
    return E.values[keep], (2 .* E.vectors[1, :] .^ 2)[keep]
end
const _GL6, _GL12, _GL20 = _gauss_legendre_half(6), _gauss_legendre_half(12), _gauss_legendre_half(20)

# The pair correction of a converged EP: log Z = log Z_EP + log E_q[∏ rᵢ], rᵢ the ratio of the tilted to the EP
# marginal of site i, normalized so that E_q[rᵢ] = 1. E_q[rᵢ rⱼ] is an exact bivariate orthant probability.
# Returns NaN where a pair cavity is not a proper Gaussian.
function _ep_pair_correction(w::_EPWork, y, c, variant)
    D = length(c)
    τ, ν, Σ, μ = w.τ, w.ν, w.Σ, w.μ
    le1 = w.si
    for i in 1:D
        τc = 1 / Σ[i, i] - τ[i]
        νc = μ[i] / Σ[i, i] - ν[i]
        s = y[i] ? 1.0 : -1.0
        logG = 0.5 * log(2π) - 0.5 * log(τc) + 0.5 * νc^2 / τc + _lnPhi(s * (c[i] - νc / τc) * sqrt(τc))
        le1[i] = logG - 0.5 * μ[i]^2 / Σ[i, i] - 0.5 * log(2π * Σ[i, i])
    end
    acc_log, acc_lin = 0.0, 0.0
    for i in 1:D-1, j in i+1:D
        a, b, d = Σ[i, i], Σ[i, j], Σ[j, j]
        det = a * d - b^2
        P11, P12, P22 = d / det, -b / det, a / det
        η1 = P11 * μ[i] + P12 * μ[j] - ν[i]
        η2 = P12 * μ[i] + P22 * μ[j] - ν[j]
        Λ11, Λ12, Λ22 = P11 - τ[i], P12, P22 - τ[j]
        detΛ = Λ11 * Λ22 - Λ12^2
        (Λ11 > 0 && detΛ > 0) || return NaN
        S11, S12, S22 = Λ22 / detΛ, -Λ12 / detΛ, Λ11 / detΛ
        m1 = S11 * η1 + S12 * η2
        m2 = S12 * η1 + S22 * η2
        si, sj = y[i] ? 1.0 : -1.0, y[j] ? 1.0 : -1.0
        P = _bvnu(-si * (c[i] - m1) / sqrt(S11), -sj * (c[j] - m2) / sqrt(S22), si * sj * S12 / sqrt(S11 * S22))
        P > 0 || return NaN
        logG = log(2π) - 0.5 * log(detΛ) + 0.5 * (η1 * m1 + η2 * m2) + log(P)
        quad = μ[i] * (P11 * μ[i] + P12 * μ[j]) + μ[j] * (P12 * μ[i] + P22 * μ[j])
        lpair = logG - 0.5 * quad - log(2π) - 0.5 * log(det) - le1[i] - le1[j]
        acc_log += lpair
        acc_lin += expm1(lpair)
    end
    return variant === :pairs ? acc_log : acc_lin > -1 ? log1p(acc_lin) : NaN
end

# log P(orthant) by EP: undamped first, damped by half if that does not converge; the correction is dropped where it is
# not defined.
function _ep_logprob!(w::_EPWork, C, y, c, est::EPOrthant)
    l, converged = _ep!(w, C, y, c; damping=1.0, est.tol, est.maxsweeps)
    converged || ((l, _) = _ep!(w, C, y, c; damping=0.5, est.tol, est.maxsweeps))
    est.correction === :none && return l
    corr = _ep_pair_correction(w, y, c, est.correction)
    return isfinite(corr) ? l + corr : l
end

# ## The log-emissions of every observation and state

# The correlation matrix of every (state, period index) the observations use.
function _spatial_correlations(hmm, n2t)
    K = size(hmm, 1)
    ts = sort!(unique(n2t))
    C = Dict{Tuple{Int,Int},Matrix{Float64}}()
    for t in ts, k in 1:K
        C[(k, t)] = expkernel.(hmm.h; range=hmm.R[k, t])
    end
    return C
end

# `orders`, if given, is the `D × N × K` site order of every observation and state (`FixedQMC` only); otherwise the
# order is chosen from the current parameters.
function _orthant_loglikelihoods!(LL, hmm, Y, lag_cat, n2t, est::OrthantEstimator, QMC_m; orders=nothing)
    N, K, D = size(Y, 2), size(hmm, 1), size(hmm, 2)
    Cs = _spatial_correlations(hmm, n2t)
    M = est isa FixedQMC ? something(est.points, D * QMC_m) : 0
    rich = est isa FixedQMC ? _richtmyer(D) : Float64[]
    chunks = collect(Iterators.partition(1:N, max(1, cld(N, 8 * Threads.nthreads()))))
    tasks = map(chunks) do ns
        Threads.@spawn begin
            wq, we = _QMCWork(D), _EPWork(D)
            c = zeros(D)
            for n in ns
                t = n2t[n]
                y = view(Y, :, n)
                for k in 1:K
                    for i in 1:D
                        c[i] = quantile(Normal(), hmm.B[k, t, i, lag_cat[i, n]])
                    end
                    C = Cs[(k, t)]
                    LL[n, k] = if est isa FixedQMC
                        order = orders === nothing ? _site_order!(wq, C, y, c) : view(orders, :, n, k)
                        _qmc_shift!(wq.shift, est.seed, n, k)
                        _fixed_qmc_logprob!(wq, C, y, c, order, M, wq.shift, rich)
                    else
                        _ep_logprob!(we, C, y, c, est)
                    end
                end
            end
        end
    end
    foreach(wait, tasks)
    return LL
end

# The `D × N × K` site orders of `FixedQMC` at the current parameters.
function _site_orders(hmm, Y, lag_cat, n2t)
    N, K, D = size(Y, 2), size(hmm, 1), size(hmm, 2)
    Cs = _spatial_correlations(hmm, n2t)
    orders = zeros(Int32, D, N, K)
    chunks = collect(Iterators.partition(1:N, max(1, cld(N, 8 * Threads.nthreads()))))
    tasks = map(chunks) do ns
        Threads.@spawn begin
            w = _QMCWork(D)
            c = zeros(D)
            for n in ns
                t = n2t[n]
                for k in 1:K
                    for i in 1:D
                        c[i] = quantile(Normal(), hmm.B[k, t, i, lag_cat[i, n]])
                    end
                    orders[:, n, k] .= _site_order!(w, Cs[(k, t)], view(Y, :, n), c)
                end
            end
        end
    end
    foreach(wait, tasks)
    return orders
end

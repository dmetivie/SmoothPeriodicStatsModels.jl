# # The direct maximization of the loglikelihood of a smooth HMM
#
# After the EM, or instead of it (`maxiter = 0`), the loglikelihood ℓ less the additional loss is maximized in all the
# coefficients at once and in the initial law, by the fit's own solver. ℓ is one forward pass. Its gradient is the
# Fisher identity: ∇ℓ(θ) is the gradient in θ' of the expected complete loglikelihood Q(θ' | θ) at θ' = θ, that is the
# sum of the gradients of the M-step objectives at the current coefficients, with the posteriors of one
# forward-backward. The penalties enter as they do in the M-step objectives. The spatial HMM's emission has no exact
# M-step objective (its EM fits surrogates): its gradient is that of the fixed-order QMC estimate of the emission,
# `orthant_gradient.jl`, whose site order is chosen at the start of each round and kept during it.

# ## The coefficients and the initial law as one vector: the coefficients, then log(a[k] / a[K]) for k < K

_nstates(m) = size(m.stored.A, 1)

_sar_blocks(m::SmoothsARPeriodicHMM) =
    [(k, s, h) for k in axes(m.θᴮ, 1) for s in axes(m.θᴮ, 2) for h in eachindex(m.θᴮ[k, s])]

_coef_vector(m) = collect(m.ps)
_coef_vector(m::SmoothsARPeriodicHMM) =
    [vec(m.θᴬ); reduce(vcat, [m.θᴮ[k, s][h] for (k, s, h) in _sar_blocks(m)]; init=Float64[])]

_set_coefs!(m, x) = copyto!(m.ps, x)
function _set_coefs!(m::SmoothsARPeriodicHMM, x)
    nA = length(m.θᴬ)
    m.θᴬ .= reshape(view(x, 1:nA), size(m.θᴬ))
    i = nA
    for (k, s, h) in _sar_blocks(m)
        v = m.θᴮ[k, s][h]
        v .= view(x, i+1:i+length(v))
        i += length(v)
    end
    return m
end

function _direct_x(m)
    K = _nstates(m)
    a = max.(m.stored.a, floatmin(Float64))
    return [_coef_vector(m); log.(a[1:K-1] ./ a[K])]
end

function _direct_set!(m, x)
    K = _nstates(m)
    nc = length(x) - (K - 1)
    _set_coefs!(m, view(x, 1:nc))
    η = [x[nc+1:end]; 0.0]
    a = exp.(η .- maximum(η))
    m.stored.a .= a ./ sum(a)
    _refresh!(m)
    return m
end

# The gradient, laid out as the coefficients.
_zero_coefs(m) = zero(m.ps)
_zero_coefs(m::SmoothsARPeriodicHMM) = (A=zero(m.θᴬ), B=[zero.(m.θᴮ[k, s]) for k in axes(m.θᴮ, 1), s in axes(m.θᴮ, 2)])
_flatten(m, G) = collect(G)
_flatten(m::SmoothsARPeriodicHMM, G) =
    [vec(G.A); reduce(vcat, [G.B[k, s][h] for (k, s, h) in _sar_blocks(m)]; init=Float64[])]

# ## The gradient of -(ℓ - loss) by the Fisher identity

# The transitions: one multinomial-logit objective per state, at the transition counts of ξ.
function _transition_gradient!(GA, m, ξ, loss)
    cfg = m.cfg
    cfg.basis_A === nothing && return GA
    K, T = _nstates(m), m.nT
    s_ξ = _transition_counts(ξ, cfg.n_in_t, K, T)
    θᴬ = _theta_A(m)
    obj = _penalized(multinomial_logit_nll, loss, _SoftmaxPhi(cfg.basis_A, K), :A, size(cfg.basis_A, 1))
    for k in 1:K
        p = _penalized_data(loss, (view(s_ξ, :, k, :), cfg.basis_A, K), k)
        g = ForwardDiff.gradient(θ -> obj(θ, p), collect(vec(θᴬ[k, :, :])))
        GA[k, :, :] .= reshape(g, K - 1, :)
    end
    return GA
end

# The emissions of the dense Bernoulli HMM: one Bernoulli-logit objective per (state, site, memory).
function _emission_gradient!(G, m::SmoothARPeriodicHMM, γ, loss, _)
    cfg = m.cfg
    K, D, H = size(m.ps.B, 1), size(m.ps.B, 2), size(m.ps.B, 3)
    γₛ = zeros(K, D, H, m.nT, 2)
    γₛ!(γₛ, transpose(γ), cfg.n_all)
    obj = _penalized(bernoulli_logit_nll, loss, _BernoulliPhi(cfg.basis_B), :B, size(cfg.basis_B, 1))
    for h in 1:H, s in 1:D, k in 1:K
        p = _penalized_data(loss, (view(γₛ, k, s, h, :, :), cfg.basis_B), (k, s, h))
        G.B[k, s, h, :] .= ForwardDiff.gradient(θ -> obj(θ, p), collect(m.ps.B[k, s, h, :]))
    end
    return G
end

# The site-dependent Bernoulli HMM: the same, with each site's own memory.
function _emission_gradient!(G, m::SmoothsARPeriodicHMM, γ, loss, _)
    cfg = m.cfg
    γₛ!(cfg.γₛ, transpose(γ), cfg.n_all)
    obj = _penalized(bernoulli_logit_nll, loss, _BernoulliPhi(cfg.basis_B), :B, size(cfg.basis_B, 1))
    for (k, s, h) in _sar_blocks(m)
        p = _penalized_data(loss, (view(cfg.γₛ[s], k, h, :, :), cfg.basis_B), (k, s, h))
        G.B[k, s][h] .= ForwardDiff.gradient(θ -> obj(θ, p), collect(m.θᴮ[k, s][h]))
    end
    return G
end

# Any emission: one weighted negative loglikelihood per (state, block), summed rather than averaged, without the
# observations of negligible weight, as in the M-step.
function _emission_gradient!(G, m::SmoothPeriodicHMM, γ, loss, _)
    cfg = m.cfg
    K = _nstates(m)
    for k in 1:K
        groups = [filter(n -> γ[k, n] > _NEGLIGIBLE_WEIGHT, g) for g in cfg.n_in_t]
        for (b, fam) in enumerate(m.families)
            design = cfg.designs[b]
            nll = PeriodicNLL(fam, design, cfg.ys[b], groups, view(γ, k, :))
            obj = _penalized(nll, loss, _FamilyPhi(fam.spec, design), :B, design.nT)
            p = _penalized_data(loss, NullParameters(), (k, b), 1.0)
            G.B[emission_range(m, k, b)] .= ForwardDiff.gradient(θ -> obj(θ, p), collect(emission_coefs(m, k, b)))
        end
    end
    return G
end

# The spatial HMM: the adjoint of the fixed-order QMC (∂/∂c, ∂/∂R per observation and state), weighted by γ, through
# c = Φ⁻¹(logistic(η)) and R = exp(η); the penalties on their own.
function _emission_gradient!(G, m::SmoothARPeriodicHMMSpatial, γ, loss, aux)
    st, cfg = m.stored, m.cfg
    K, T, D, H = size(st.B)
    (; cbar, Rbar, lag_cat, n2t) = aux
    GBt = zeros(K, T, D, H)
    GRt = zeros(K, T)
    for n in axes(γ, 2)
        t = n2t[n]
        for k in 1:K
            w = γ[k, n]
            GRt[k, t] += w * Rbar[n, k]
            for i in 1:D
                GBt[k, t, i, lag_cat[i, n]] += w * cbar[i, n, k]
            end
        end
    end
    XB, XR = cfg.basis_B, cfg.basis_R
    for hh in 1:H, i in 1:D, t in 1:T, k in 1:K
        GBt[k, t, i, hh] == 0 && continue
        p = st.B[k, t, i, hh]
        c = _Phiinv(p)
        w = GBt[k, t, i, hh] * p * (1 - p) / exp(_lnphi(c))
        for b in axes(XB, 2)
            G.B[k, i, hh, b] -= w * XB[t, b]
        end
    end
    for t in 1:T, k in 1:K
        w = GRt[k, t] * st.R[k, t]
        for b in axes(XR, 2)
            G.R[k, b] -= w * XR[t, b]
        end
    end
    if loss !== nothing
        phiB, phiR = _BernoulliPhi(XB), _RangePhi(XR)
        for hh in 1:H, i in 1:D, k in 1:K
            G.B[k, i, hh, :] .+= ForwardDiff.gradient(u -> _loss_value(loss, phiB, u, :B, (k, i, hh), T),
                collect(m.ps.B[k, i, hh, :]))
        end
        for k in 1:K
            G.R[k, :] .+= ForwardDiff.gradient(u -> _loss_value(loss, phiR, u, :R, k, T), collect(m.ps.R[k, :]))
        end
    end
    return G
end

_grad_A(G) = G.A

function _direct_gradient(m, storage, seq_ends, loss, aux)
    (; γ, ξ) = storage
    K = _nstates(m)
    G = _zero_coefs(m)
    _transition_gradient!(_grad_A(G), m, ξ, loss)
    _emission_gradient!(G, m, γ, loss, aux)
    ga = zeros(K - 1)
    a = m.stored.a
    for s in eachindex(seq_ends)
        t1, _ = HMMs.seq_limits(seq_ends, s)
        for k in 1:K-1
            ga[k] -= γ[k, t1] - a[k]
        end
    end
    return [_flatten(m, G); ga]
end

# ## ℓ, with or without the posteriors

_penalty(::Nothing, m) = 0.0
_penalty(loss, m) = _model_loss(loss, m)

# What the spatial HMM needs to evaluate its emissions; `nothing` for the others, whose emissions are exact.
_direct_aux(m, finish, emission, controls) = begin
    finish.emission === nothing ||
        throw(ArgumentError("`emission` of `DirectLoglikelihood` is for the spatial HMM; this model's emissions are exact"))
    nothing
end

function _direct_aux(m::SmoothARPeriodicHMMSpatial, finish, emission, controls)
    est = something(finish.emission, emission isa FixedQMC ? emission : FixedQMC())
    est isa FixedQMC || throw(ArgumentError(
        "the direct fit of the spatial HMM needs a `FixedQMC` objective; the gradient of `$(nameof(typeof(est)))` is not available yet"))
    N, K, D = size(m.cfg.Y, 2), _nstates(m), size(m.stored.B, 3)
    return (; est, Y=m.cfg.Y, lag_cat=controls.lag_cat, n2t=controls.n2t, QMC_m=m.stored.QMC_m,
        orders=Ref(zeros(Int32, D, N, K)), LL=zeros(N, K), cbar=zeros(D, N, K), Rbar=zeros(N, K))
end

_direct_model(m, aux) = m
_direct_model(m::SmoothARPeriodicHMMSpatial, aux) = CachedEmissions(m, aux.LL)

_new_round!(m, aux) = nothing
_new_round!(m::SmoothARPeriodicHMMSpatial, aux) =
    (aux.orders[] = _site_orders(m.stored, aux.Y, aux.lag_cat, aux.n2t); nothing)

_direct_emissions!(m, aux; gradient) = nothing
function _direct_emissions!(m::SmoothARPeriodicHMMSpatial, aux; gradient)
    if gradient
        _fixed_qmc_gradients!(aux.LL, aux.cbar, aux.Rbar, m.stored, aux.Y, aux.lag_cat, aux.n2t, aux.est, aux.QMC_m,
            aux.orders[])
    else
        _orthant_loglikelihoods!(aux.LL, m.stored, aux.Y, aux.lag_cat, aux.n2t, aux.est, aux.QMC_m; orders=aux.orders[])
    end
    return nothing
end

# ## The driver

# -(ℓ - loss) and its gradient as functions of the vector of `_direct_x`, which they write into `fitted`.
function _direct_problem(fitted, obs, controls, seq_ends, finish::DirectLoglikelihood, loss; emission=RandomQMC())
    aux = _direct_aux(fitted, finish, emission, controls)
    model = _direct_model(fitted, aux)
    storage = HMMs.initialize_forward_backward(model, obs, controls; seq_ends)
    function objective(x)
        _direct_set!(fitted, x)
        _direct_emissions!(fitted, aux; gradient=false)
        return -(HMMs.logdensityof(model, obs, controls; seq_ends) - _penalty(loss, fitted))
    end
    function objective_gradient!(G, x)
        _direct_set!(fitted, x)
        _direct_emissions!(fitted, aux; gradient=true)
        HMMs.forward_backward!(storage, model, obs, controls; seq_ends)
        G .= _direct_gradient(fitted, storage, seq_ends, loss, aux)
        return -(sum(storage.logL) - _penalty(loss, fitted))
    end
    return (; objective, objective_gradient!, aux)
end

# Maximize ℓ - loss from the current `fitted`, round after round, keeping a round only if it improves; returns the
# history of the whole fit, the EM's `history` followed by the loglikelihood after each round.
function _direct_finish!(fitted, obs, controls, seq_ends, finish::DirectLoglikelihood, loss, history;
    emission=RandomQMC())
    cfg = fitted.cfg
    (; objective, objective_gradient!, aux) = _direct_problem(fitted, obs, controls, seq_ends, finish, loss; emission)
    x = _direct_x(fitted)
    x, values, sol = _solve_rounds(objective, objective_gradient!, x, cfg, finish,
        x -> (_direct_set!(fitted, x); _new_round!(fitted, aux)))
    # the last value is the one of the returned model, its spatial site order chosen again at its coefficients
    _direct_set!(fitted, x)
    _new_round!(fitted, aux)
    values[end] = objective(x)
    logtots = [history.logtots; -values]
    return FitHistory(; converged=successful_retcode(sol.retcode), iterations=history.iterations, logtots,
        solution=sol, ps_iters=history.ps_iters, best_iteration=length(logtots), loglikelihood=logtots[end],
        penalized=loss !== nothing)
end

# Minimize `objective` from `x` with the fit's solver, `finish.rounds` times, `before_round(x)` first each time; a round
# is kept only if it lowers the objective. Returns the minimizer, the objective after each round and the last solution.
function _solve_rounds(objective, objective_gradient!, x, cfg, finish, before_round)
    values = Float64[]
    sol = nothing
    for _ in 1:finish.rounds
        before_round(x)
        f0 = objective(x)
        isfinite(f0) || throw(ArgumentError("the objective is not finite at the start of the direct fit"))
        scale = max(abs(f0), 1.0)
        f = OptimizationFunction((u, _) -> objective(u) / scale, NoAD();
            grad=(G, u, _) -> (objective_gradient!(G, u); G ./= scale; nothing))
        sol = solve(OptimizationProblem(f, x), cfg.solver; merge(cfg.solve_kwargs, (; maxiters=finish.maxiters))...)
        f1 = objective(sol.u)
        f1 <= f0 && (x = copy(sol.u))
        push!(values, min(f0, f1))
    end
    return x, values, sol
end

# ## The spatial HMM given state weights: B and R fitted to Σₙ Σₖ W[n, k] log P(Yₙ | k), the transitions apart

function _emission_loss(loss, m::SmoothARPeriodicHMMSpatial)
    loss === nothing && return 0.0
    phi = _RangePhi(m.cfg.basis_R)
    return _bernoulli_loss(loss, m) + sum(k -> _loss_float(loss, phi, collect(m.ps.R[k, :]), :R, k, m.nT), axes(m.ps.R, 1))
end

function _direct_weighted!(fitted::SmoothARPeriodicHMMSpatial, W, lag_cat, n2t, finish::DirectLoglikelihood)
    cfg = fitted.cfg
    loss = cfg.loss
    aux = _direct_aux(fitted, finish, FixedQMC(), (; lag_cat, n2t))
    Wt = permutedims(Matrix{Float64}(W))
    nB = length(fitted.ps.B)
    function setx!(x)
        fitted.ps.B .= reshape(view(x, 1:nB), size(fitted.ps.B))
        fitted.ps.R .= reshape(view(x, nB+1:length(x)), size(fitted.ps.R))
        _refresh!(fitted)
    end
    weighted() = sum(Wt[k, n] * aux.LL[n, k] for n in axes(Wt, 2), k in axes(Wt, 1) if Wt[k, n] > 0; init=0.0)
    function objective(x)
        setx!(x)
        _direct_emissions!(fitted, aux; gradient=false)
        return -weighted() + _emission_loss(loss, fitted)
    end
    function objective_gradient!(G, x)
        setx!(x)
        _direct_emissions!(fitted, aux; gradient=true)
        Gc = zero(fitted.ps)
        _emission_gradient!(Gc, fitted, Wt, loss, aux)
        G .= [vec(Gc.B); vec(Gc.R)]
        return -weighted() + _emission_loss(loss, fitted)
    end
    x0 = [vec(fitted.ps.B); vec(fitted.ps.R)]
    x, _, sol = _solve_rounds(objective, objective_gradient!, x0, cfg, finish,
        x -> (setx!(x); _new_round!(fitted, aux)))
    setx!(x)
    fitted.stored_from[] = deepcopy(fitted.ps)
    return sol
end

_check_finish(finish) = finish === nothing || finish isa DirectLoglikelihood ||
                        throw(ArgumentError("`finish` is `nothing` or a `DirectLoglikelihood`, not $(typeof(finish))"))

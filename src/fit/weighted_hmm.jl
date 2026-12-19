# # The complete-data M-step: a smooth HMM fitted given its hidden states
#
# One M-step of Baum-Welch with the posteriors replaced by given state weights: a known path,
# `OneHot(z, K)`, or soft weights. It is how sites are added to an HMM whose states are already
# estimated, and it reuses `update_B!`, the emission M-step of `fit_mle_RO`, so that from a model
# of zero coefficients it gives the coefficients `fit_mle_RO` gives. Its objective is that sum,
# not an average.

"""
    fit_mle(m::SmoothARPeriodicHMM, Y, W; n2t, past, fixed = (:A,), solver, adtype, ensemble, additional_loss, solve_kwargs) -> SmoothARPeriodicHMM

Fit the HMM `m` to the `D × N` observations `Y` given the state weights `W`.

`W` is `OneHot(z, K)` for a known state path, or an `N × K` matrix of floats. The emission
coefficients are fitted, and the transitions unless they are `fixed`. Starts from `parameters(m)`
and returns the fitted model alone.

- `additional_loss` is added to the negative loglikelihood of the emissions and of the transitions,
  see [`additional_loss`](@ref SmoothPeriodicStatsModels.additional_loss).
- `past = (; Y = Y_past)` holds the observations before `Y`, at least as many as the memory.
- `fixed` lists the parts kept as in `m`: `:A`, the transitions and the initial distribution,
  and `:B`, the emissions. Fitting `:A` needs `W = OneHot(z, K)`: the transitions are then fitted
  to the steps of `z`, and the initial distribution is the state `z[1]`.

From `SmoothARPeriodicHMM(K, D, T; memory, season = d)`, the emission coefficients are those of
`fit_mle_RO(Y, Y_past, z, n2t, d, K, T)`. A dense `Bool` matrix third argument is `Y_past`, the
positional form of Baum-Welch: pass weights as `OneHot` or floats.
"""
function fit_mle(m::SmoothARPeriodicHMM, Y::AbstractMatrix{<:Bool},
    W::Union{OneHot,AbstractMatrix{<:AbstractFloat}};
    n2t=n_to_t(size(Y, 2), m.nT)::AbstractVector{<:Integer}, past=nothing, fixed=(:A,),
    solver=_required_solver(), adtype=default_adtype(), ensemble=default_ensemble(),
    solve_kwargs=(;), additional_loss=nothing)
    K, D, T, size_order = size(m)
    loss = _resolve_loss(additional_loss)
    N = size(Y, 2)
    @argcheck size(Y, 1) == D "`Y` has $(size(Y, 1)) rows for $D sites"
    _check_n2t(n2t, N, T)
    W = _state_weights(W, N, K)
    fixed = _fixed_parts(fixed)
    Y_past, z0 = _hmm_past(m, past; required=true)
    z0 === nothing || _no_past_z()
    lag_cat = _lag_cat(m, Y, Y_past)

    fitted = SmoothARPeriodicHMM(copy(m.ps), copy(m.stored), m.nT, m.basis_A, m.basis_B, nothing)
    _refresh!(fitted)   # the coefficients may have been edited in place since `m` was built
    if !(:B in fixed)
        cfg = SmoothHMMContext(fitted, Y, lag_cat, n2t; solver, adtype, ensemble, solve_kwargs)
        update_B!(fitted.stored.B, fitted.ps.B, W, zeros(K, D, size_order, T, 2), Y, cfg.n_all,
            cfg.basis_B; solver, adtype, ensemble, solve_kwargs, additional_loss=loss)
    end
    !(:A in fixed) && K >= 2 && _transitions_given_states!(fitted, W, n2t; solver, adtype, ensemble, solve_kwargs, loss)
    return _refresh!(fitted)
end

# The transitions fitted to the steps of a known state path, and the initial distribution its first state.
function _transitions_given_states!(fitted, W, n2t; solver, adtype, ensemble, solve_kwargs, loss)
    K, T, N = size(fitted.stored.A, 1), fitted.nT, size(W, 1)
    W isa OneHot || throw(ArgumentError(
        "fitting the transitions needs consecutive states: pass OneHot(z, K), or fixed = (:A,)"))
    z = W.z
    counts = zeros(T, K, K)
    for n = 1:N-1
        counts[n2t[n], z[n], z[n+1]] += 1
    end
    _update_transitions!(fitted, counts,
        (; basis_A=design_matrix(fitted.basis_A, 1:T), solver, adtype, ensemble, solve_kwargs, loss))
    N >= 1 && (fill!(fitted.stored.a, 0); fitted.stored.a[z[1]] = 1)
    return fitted
end

# `fixed`, checked: some of `:A` and `:B`.
function _fixed_parts(fixed)
    parts = fixed isa Symbol ? (fixed,) : Tuple(fixed)
    for p in parts
        p in (:A, :B) || throw(ArgumentError("`fixed` lists `:A`, `:B` or both, not `$(repr(p))`"))
    end
    return parts
end

"""
    fit_mle(m::SmoothARPeriodicHMMSpatial, Y, W; n2t, past, fixed = (:A,), finish = nothing, tdist, wp, maxiters_R, solver, adtype, ensemble, solve_kwargs, additional_loss) -> SmoothARPeriodicHMMSpatial

Fit the spatial HMM `m` to the `D × N` observations `Y` given the state weights `W`.

The emissions get the M-step of the EM: the marginal probabilities site by site, then the range by the pairwise
composite likelihood of `tdist`, `wp` and `maxiters_R`. With `finish = DirectLoglikelihood()`, they are then fitted
jointly to Σₙ Σₖ W[n, k] log P(Yₙ | k), the emission estimated by [`FixedQMC`](@ref). `W`, `past`, `fixed` and the
transitions are as for the [`SmoothARPeriodicHMM`](@ref) method.
"""
function fit_mle(m::SmoothARPeriodicHMMSpatial, Y::AbstractMatrix{<:Bool},
    W::Union{OneHot,AbstractMatrix{<:AbstractFloat}};
    n2t=n_to_t(size(Y, 2), m.nT)::AbstractVector{<:Integer}, past=nothing, fixed=(:A,), finish=nothing,
    tdist=1, wp=1.0 .* (m.stored.h .< maximum(m.stored.h) * tdist), maxiters_R=10,
    solver=_required_solver(), adtype=default_adtype(), ensemble=default_ensemble(),
    solve_kwargs=(;), additional_loss=nothing)
    _check_finish(finish)
    K, D, T, size_order = size(m)
    N = size(Y, 2)
    @argcheck size(Y, 1) == D "`Y` has $(size(Y, 1)) rows for $D sites"
    _check_n2t(n2t, N, T)
    W = _state_weights(W, N, K)
    fixed = _fixed_parts(fixed)
    finish === nothing || !(:B in fixed) ||
        throw(ArgumentError("`finish` fits the emissions, which `fixed` keeps"))
    Y_past, z0 = _hmm_past(m, past; required=true)
    z0 === nothing || _no_past_z()
    lag_cat = _lag_cat(m, Y, Y_past)

    cfg = SpatialHMMContext(m, Y, lag_cat, n2t; wp, QMC_E=1, maxiters_R, solver, adtype, ensemble, solve_kwargs,
        additional_loss)
    fitted = SmoothARPeriodicHMMSpatial(copy(m.ps), deepcopy(m.stored), m.nT, m.basis_A, m.basis_B, m.basis_R, cfg)
    _refresh!(fitted)   # the coefficients may have been edited in place since `m` was built
    if !(:B in fixed)
        γₛ = zeros(K, D, size_order, T, 2)
        γₛ!(γₛ, W, cfg.n_all)
        _update_emissions!(fitted, γₛ, cfg)
        _refresh!(fitted)   # `update_R!` reads `B`
        update_R!(fitted.stored, fitted.ps.R, W, cfg.wp, cfg.Y, cfg.situation_idx; n2t, basis=cfg.basis_R, solver,
            adtype, maxiters=maxiters_R, solve_kwargs, additional_loss=cfg.loss)
        fitted.stored_from[] = deepcopy(fitted.ps)
        finish === nothing || _direct_weighted!(fitted, W, lag_cat, n2t, finish)
    end
    !(:A in fixed) && K >= 2 &&
        _transitions_given_states!(fitted, W, n2t; solver, adtype, ensemble, solve_kwargs, loss=cfg.loss)
    return _detach(_refresh!(fitted))
end

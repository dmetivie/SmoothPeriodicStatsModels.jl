# Changelog

All notable changes to this package are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow
[Semantic Versioning](https://semver.org/).

## [4.3.0] - 2026-12-19

Every call of 4.2 works as before and gives the same numbers. Some keywords are added.

### Added

- Estimators of the emission probability of the spatial HMM, chosen by the keyword `emission` of its `fit_mle`,
  `loglikelihoods` and `loglikelihood`:
  - `RandomQMC()`, the default: MvNormalCDF's quasi-Monte-Carlo, as before;
  - `FixedQMC(; points, seed)`: quasi-Monte-Carlo with a fixed site order and fixed points, which is unbiased and
    deterministic;
  - `EPOrthant(; correction, tol, maxsweeps)`: expectation propagation with the pair correction of Opper, Paquet
    and Winther, which is deterministic and nearly unbiased.
- `finish = DirectLoglikelihood(; maxiters, rounds, emission)` in the `fit_mle` of `SmoothARPeriodicHMM`,
  `SmoothsARPeriodicHMM`, `SmoothPeriodicHMM` and `SmoothARPeriodicHMMSpatial`. After the EM, or in its place with
  `maxiter = 0`, the fit's `solver` maximizes the loglikelihood, less `additional_loss`, in all the coefficients and
  the initial law at once. It uses the gradient of the Fisher identity; for the spatial HMM, the objective and its
  gradient are those of `FixedQMC`. The `FitHistory` appends the loglikelihood after each round.
- `fit_mle(m::SmoothARPeriodicHMMSpatial, Y, W; past, n2t, fixed, finish)`, the spatial fit given state weights.
  The emissions get the M-step of the EM. With `finish`, the margins and the range are then fitted jointly to the
  `FixedQMC` weighted loglikelihood. Before, this call threw an `ArgumentError`.

## [4.2.0] - 2026-12-11

Every call of 4.1 works as before and gives the same numbers. Some keywords are added.

### Added

- `OneHot(z, K)`, a state sequence as an `N × K` matrix of state weights, and typed weights:
  `fit_mle(m::SmoothAR1, y, W)` with `OneHot`, an `N × K` matrix, or for one state a vector of
  floats; `loglikelihood(m::SmoothAR1, y, OneHot(z, K))`. The mixture takes an `N × 1` matrix
  or `OneHot(z, 1)`, and refuses more columns, its components not being states.
- `past = (; Y, z)`, the observations before the first and the state of the step before: in
  the AR(1) fits, likelihoods and `rand`, and in the HMM fits, likelihoods, `viterbi` and `rand`
  (`fit_mle(m, Y; past)`, `fit_mle(m, Ys; past)`, `fit(SeasonalFit, m, Y; past)`). `rand` and
  `viterbi` read `past.z`; the fits and the marginal loglikelihood refuse it.
- `seq_ends` for the HMM fits, likelihoods and `viterbi`: several sequences end to end.
- `loglikelihoods(m, y; n2t, past)`, one column per hidden state, for `SmoothAR1`, `AR1`, the
  mixture (one column), `SmoothDistribution`, and the HMMs without `Y_past`.
- The keyword `rand`: `rand(m, n2t; z, past)` for the AR(1) and the mixture, and for the HMMs,
  where it returns `(; z, Y)`. `rand(::AR1, N)` of a model with one process per state no longer
  throws a `MethodError`.
- `SmoothDistribution(D, T; K, season, init)`: a seasonal distribution per hidden state, any law
  with a `seasonal_family` declaration, with `curve`, `m(t; state)`, `loglikelihoods`,
  `loglikelihood`, `rand`, `fit_mle` (with `additional_loss` and `adtype`) and `fit(SeasonalFit, …)`.
  Its fit returns the model alone and averages the objective of each state.
- `SmoothARPeriodicHMM(K, D, T; memory, season)`, a model of a given size with equal states.
- `initialize(m0, Y; past, n2t, method = SliceEM(window, n_random, dirichlet))`, the slice
  starting point of the Bernoulli HMM, and of `SmoothPeriodicHMM`.
- `verbose` for `solve_nlls` and the coefficient fits `fit_θ`, `fit_θ!`, `fit_θᴬ!` and `fit_θᴮ!`:
  `verbose = false` silences the warning of a least squares fit that stops unconverged, such as
  at `MaxIters`. It is `true` by default, and `false` in `initialize`.
- `fit_mle(m::SmoothARPeriodicHMM, Y, W; past, n2t, fixed = (:A,))`, the fit given state
  weights; from a model of zero coefficients its emissions are those of `fit_mle_RO`.
- `curve(m, :A)` and `curve(m, :p)` for the Bernoulli HMMs, with `times` and `state`.
- `coef(m)` for every model, the same object as `parameters(m)`.
- `rng` for the spatial HMM's likelihoods, `viterbi`, `complete_loglikelihood` and fit, which
  makes them reproducible whatever the number of threads.
- `adtype = NoAutoDiff()` in `solve_unconstrained`, for a derivative-free solver.
- `additional_loss`, a keyword of every fit with an optimizer step, after NeuralPDE.jl's: a
  function `additional_loss(phi, θ, p)` added to the negative loglikelihood of each M-step
  subproblem, for penalized likelihoods. `phi(t, θ)` gives the subproblem's parameters on their
  natural scale, `θ` its coefficients and `p = (; part, index, T)` which subproblem it is. It is
  in `fit_mle` and `fit(SeasonalFit, …)` of `SmoothAR1`, `SmoothDistribution`,
  `SmoothSeasonalMixture`, `SmoothARPeriodicHMM`, `SmoothsARPeriodicHMM`, `SmoothPeriodicHMM`
  and `SmoothARPeriodicHMMSpatial` (its range included), and in the fit of an HMM given its
  states. `RidgePenalty(λ)`, `DifferencePenalty(λ; order, cyclic)` (P-splines) and
  `CurvePenalty(λ; order)` (smooth curves for any basis) are ready-made terms. The loss counts
  on the scale of the summed loglikelihood, and the EM fits record and increase the penalized
  loglikelihood (`history.penalized`). `aic`, `aicc` and `bic` of a penalized `SeasonalFit`
  throw: compare by held-out loglikelihood. Without it, every fit gives the same numbers.

### Changed

- The fits load with `using Optimization` alone; `fit_θ`, its variants and `initialize` with
  `using SimpleNonlinearSolve`, in an extension of their own. ForwardDiff is a dependency.
- A fit called without its extension raises an error naming the package to load, and a fit
  with wrong arguments once it is loaded a `MethodError`.

## [4.1.0] - 2026-11-23

### Added

- `SmoothAR1(d, T; init)`: the starting point of the fit, in the forms the other models take,
  shared by the hidden states or one per state. `init = parameters(m)` starts from another fit.
- The AR(1) fits warn when `ρ(t)` reaches ±1. From a start far from the data, such as the zero
  start on temperatures, the fit could end there silently, at a random walk.

### Fixed

- A start given as a coefficient vector, `init[k]` in `SmoothSeasonalMixture` and
  `SmoothPeriodicHMM`, works for families with several parameters, as documented; it threw a
  `NamedTuple` error.
- A start given as a `ComponentArray` is read by name, like a `NamedTuple`, rather than by
  position.

## [4.0.0] - 2026-11-21

Version 4 gives every model the same shape: a model holds its coefficients,
`fit_mle(model, data...)` returns the fitted model and a history, and the hidden Markov models
are models of [HiddenMarkovModels.jl](https://github.com/gdalle/HiddenMarkovModels.jl). The API
of version 3 is not kept.

### Added

- Models that hold their coefficients: `SmoothAR1`, `SmoothSeasonalMixture`,
  `SmoothARPeriodicHMM`, `SmoothsARPeriodicHMM` and `SmoothARPeriodicHMMSpatial`.
  `parameters(m)` returns the coefficients by name, `curve(m, name)` one parameter over the
  cycle, and `AR1(m)`, `mixtures(m)`, `ARPeriodicHMM(m)`, `sARPeriodicHMM(m)` and
  `ARPeriodicHMMSpatial(m)` the evaluated model.
- `SmoothPeriodicHMM`, a hidden Markov model without memory whose emission is any
  Distributions.jl law, given in blocks of rows: univariate laws, multivariate laws, and laws
  built from a copula. `PeriodicHMMDists` is its evaluated form.
- `fit_mle_all_slices` for `SmoothPeriodicHMM`: a starting point estimated from the data, one
  period index at a time.
- Bases other than trigonometric polynomials, from
  [TimeVaryingParameters.jl](https://github.com/arnaud-ma/TimeVaryingParameters.jl), such as
  `BSplineBasis` and `CyclicBSplineBasis`, and one basis and one link per parameter with
  `ParamSpec`. That package is not registered yet, so a copy of it is included as the
  submodule `SmoothPeriodicStatsModels.TimeVaryingParameters`.
- Seasonal families. Mixture components and HMM emissions can be `Exponential`, `Rayleigh`,
  `Gamma`, `Weibull`, `Normal`, `LogNormal`, `Bernoulli` or `Poisson`, a mixture can hold
  components of different families, and `seasonal_family` declares more.
- `fit(SeasonalFit, model, data...)` for model selection, with `loglikelihood`, `dof`, `nobs`,
  `aic`, `aicc` and `bic`.
- Several independent sequences in the HMM fits, likelihoods and `viterbi`.
- `loglikelihood` for every model, smooth or evaluated.
- `SeasonalControls`, the control sequence that makes the functions of HiddenMarkovModels.jl
  apply to the HMMs.
- `FitHistory`, returned by every fit.
- `robust = true` in the HMM fits, likelihoods and decoding, for observations that no state can
  produce.
- Documentation: tutorials for the AR(1), the mixture, the Bernoulli HMMs, the HMM with any
  emission and a non-periodic example on genes; guides on the data layout, fitting,
  HiddenMarkovModels.jl and seasonal families.

### Changed

- `fit_mle(model, data...; n2t, solver)` starts from the coefficients of `model` and returns
  `(model, history)`, for every model. It replaces `fit_mle_AR1` and the HMM fits that took and
  returned loose coefficient arrays.
- Every fit takes its optimization algorithm explicitly as `solver`: there is no default solver
  any more, and a fit without one stops with an error saying so. The fitting extension loads with
  Optimization.jl and SimpleNonlinearSolve; load the package of your solver beside them, for
  example OptimizationOptimJL for `solver = LBFGS()`. `default_solver` is removed, and so is the
  two-argument `OptimMLE(ℓ, θ₀)`.
- The Bernoulli success probability is `logistic(P(t))`: the emission coefficients `θᴮ` have the
  opposite sign of those of version 3.
- The hidden Markov models subtype `HiddenMarkovModels.AbstractHMM`, and the forward and
  backward passes of their fits are that package's.
- `Y_past`, the initial observations of the autoregressive HMMs, is the `D × order` observations
  before `Y` in time order, for `rand`, the fits, the likelihoods and `viterbi` alike.
- The fit of the spatial HMM returns the iterate with the highest loglikelihood,
  `history.best_iteration`, and the model holds its quasi-Monte-Carlo budget `QMC_m`.
- New dependencies: HiddenMarkovModels.jl, LinkFunctions.jl, ComponentArrays.jl, StatsAPI.jl
  and ADTypes.jl. SciMLBase 3 is required.

### Removed

- `fit_mle_AR1`, its alias `model_for_loglikelihood_AR1_full`, `likelihoods`, and the `fit_mle!`
  methods.
- No longer exported, and reachable as `SmoothPeriodicStatsModels.name`: `bic_sel`, `nb_param`,
  `polynomial_trigo`, `OptimMLE`, `complete_loglikelihood`, `sort_wrt_ref!` and
  `norm_cdf_2d_vfast`.

### Fixed

- The HMM likelihoods and fits use the transition matrix of the period index a step leaves,
  also when `n2t` skips an index, such as 29 February in a non-leap year.
- `complete_loglikelihood` of the spatial HMM, which could not run.

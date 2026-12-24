# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

SmoothPeriodicStatsModels.jl (SPSM) fits statistical models whose parameters vary smoothly along a cycle, usually the
366 days of a year: an AR(1), seasonal mixtures, and hidden Markov models with autoregressive Bernoulli emissions
(optionally correlated in space) or any `Distributions.jl` emission. `AGENTS.md` is the short cross-agent version of
this file.

## Commands

The root `Project.toml` declares a workspace (`projects = ["test", "benchmark", "docs"]`), so `test/`, `docs/` and
`benchmark/` have their own `Project.toml` and share the root manifest. Julia ≥ 1.12.

- Full test suite: `julia --project=. -e "using Pkg; Pkg.test()"` (add `-t 4` to exercise the threaded code paths).
- One test file: there is no test filter. `test/runtests.jl` defines what the other files rely on (`SPSM`, `SOLVER`,
  the imported internals, `include("reference_inference.jl")`) before including them at its end. Run one file in the
  test environment, `julia --project=test`, after evaluating that preamble.
- Docs: `julia --project=docs docs/make.jl`. It renders the Literate scripts `examples/tuto_*.jl` into
  `docs/src/10-tutorials/` (regenerated at each build, do not edit there) and needs the fitting extensions loaded.
- Benchmarks: `benchmark/benchmarks.jl` (run by `.github/workflows/benchmark_action.yml`).

## Architecture

**Time-varying parameters are the base layer.** Every model parameter is θⱼ(t) = linkⱼ⁻¹(Bⱼ(t)·βⱼ): a basis
(`TrigBasis` by default; also `IndicatorBasis`, `CyclicBSplineBasis`, …) and a link per named parameter, declared with
`ParamSpec`. This lives in `src/TimeVaryingParameters/`, a vendored copy of the unregistered TimeVaryingParameters.jl
(its header says which fork commit and how to switch back to the package). The main module imports its names one by
one, because it also exports `fit`, `coef` and `params`, which clash with StatsAPI's and PeriodicHiddenMarkovModels'.

**Fitting lives in package extensions, not in the main module.**

- `ext/SmoothPeriodicStatsModelsOptimizationExt.jl` `include`s every file of `src/fit/` and loads when `Optimization`
  is loaded. The main module only declares the functions it implements (`src/fit_stubs.jl`, `src/fit_model_stubs.jl`)
  and keeps what simulation and likelihoods need.
- `ext/SmoothPeriodicStatsModelsSimpleNonlinearSolveExt.jl` provides the least-squares coefficient fits `fit_θ*`.
- A file of `src/fit/` therefore sees only what the extension imports: a missing `using` fails only when that entry
  point is first called. The first testset of `runtests.jl` calls every entry point on a tiny problem to catch this.
- Every fit takes its optimizer explicitly as `solver`. `fit_mle(m0, data...; n2t, solver)` leaves `m0` unchanged
  and, in 4.x, returns `(model, FitHistory)`.

**The period index.** Observations carry `n2t`, the period index `t ∈ 1:T` of each step `n` (`n_to_t`, shared with
PeriodicHiddenMarkovModels).

**Model families** (`src/`):

- `HHMM_Bernoulli/`: `ARPeriodicHMM`, autoregressive Bernoulli emissions.
- `sHHMM_Bernoulli/`: `sARPeriodicHMM`.
- `HHMM_Bernoulli_spatial/`: `SpatialBernoulli` and the spatial HMM, using MvNormalCDF and a fast bivariate cdf.
- `HMM_Dists/`: any emission law.
- `AR/AR1.jl`, `seasonal_mixture.jl`, `smooth_distribution.jl`.

Each HMM folder holds the arrays-per-period model (`periodichmm.jl`) and its smooth, basis-expanded counterpart
(`smooth.jl`: `SmoothARPeriodicHMM`, `SmoothPeriodicHMM`, …). `hmm_interface.jl` declares every HMM type as a
controlled HMM of HiddenMarkovModels.jl, with the period index as the control, so inference comes from that package.
The EM loop of the HMMs is this package's, not `HiddenMarkovModels.baum_welch`: it records the loglikelihood after
each M-step, and for the spatial HMM it returns the best iterate. The mixtures use ExpectationMaximization.jl's
driver. A new seasonal family needs only a `seasonal_family`
declaration.

**Cross-cutting conventions of the fits:**

- `OneHot(z, K)`: the state weights of a fit given known states.
- `past = (; Y, z)`: the observations before the first step.
- `seq_ends`: several sequences end to end.
- `additional_loss`: penalties (`RidgePenalty`, `DifferencePenalty`, `CurvePenalty` in `penalty.jl`) on every fit
  with an optimizer step.
- `SeasonalFit` (`fitted.jl`): the second tier, for `aic`/`bic`.
- `test/engine_contract.jl` checks each new keyword form against the positional form it replaces, bit for bit where
  the arithmetic is the same.

## Versions and downstream use

- Version 4.2.0 is released (tag `v4.2.0`) and additive over 4.1: old calls must give the same numbers. Work on
  `main` stays additive; new entries go under an "Unreleased" heading of `CHANGELOG.md` (Keep a Changelog).
- Version 5.0 is developed on the `v5` branch, a separate worktree at `../SmoothPeriodicStatsModels-v5`. It drops the
  version-4 call forms. The forms that 5.0 keeps, which 4.2 already accepts, are listed in
  `docs/src/20-guides/6-api-4.2-to-5.0.md`.
- StochasticWeatherGenerators.jl (`../StochasticWeatherGenerators`, a monorepo of libraries in `lib/`) uses this
  checkout through `[sources]` paths, so a change here reaches its libraries immediately. Its Blocks library wraps
  SPSM calls in `lib/StochasticWeatherGeneratorsBlocks/src/spsm.jl`. Development happens on the `evolution` branch of
  both repositories.

## Conventions

- Docstrings are short: one short opening sentence that says what the function does, with no rationale or change
  narration.
- Reuse established SciML/Julia names and call forms (e.g. `additional_loss`, `solver`, `adtype`) rather than
  inventing new ones.
- Tests should hunt edge cases, not only round trips. Do not add a regression test for each one-off fix.

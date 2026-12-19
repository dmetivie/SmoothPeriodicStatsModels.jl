# The deterministic emission estimators of the spatial HMM, and the direct maximization of the loglikelihood
# (`finish = DirectLoglikelihood()`) of every smooth HMM.

const DIRECT_EXT = Base.get_extension(SPSM, :SmoothPeriodicStatsModelsOptimizationExt)

# The worst relative error of the gradient of the direct objective against central differences, at the model's point.
function direct_gradient_error(fitted, obs, controls, seq_ends; loss=nothing, emission=RandomQMC())
    finish = DirectLoglikelihood()
    prob = DIRECT_EXT._direct_problem(fitted, obs, controls, seq_ends, finish, loss; emission)
    x0 = DIRECT_EXT._direct_x(fitted)
    DIRECT_EXT._direct_set!(fitted, x0)
    DIRECT_EXT._new_round!(fitted, prob.aux)
    G = similar(x0)
    f = prob.objective_gradient!(G, x0)
    @test f == prob.objective(x0)   # the gradient pass and the value pass agree
    worst = 0.0
    for i in eachindex(x0)
        ε = 1e-6 * max(1, abs(x0[i]))
        e = zeros(length(x0))
        e[i] = ε
        fd = (prob.objective(x0 .+ e) - prob.objective(x0 .- e)) / 2ε
        worst = max(worst, abs(fd - G[i]) / (abs(fd) + 1e-2))
    end
    return worst
end

function small_spatial(rng; K=2, D=5, T=5, order=1, deg=1, QMC_m=10, ranges=[150.0, 300.0])
    xy = rand(rng, D, 2) .* 300
    h = [sqrt(sum(abs2, xy[i, :] .- xy[j, :])) for i in 1:D, j in 1:D]
    return SmoothARPeriodicHMMSpatial(fill(1 / K, K), 0.5randn(rng, K, K - 1, 2deg + 1),
        0.5randn(rng, K, D, 2^order, 2deg + 1), hcat(log.(ranges[1:K]), 0.1randn(rng, K, 2deg)), T, h; QMC_m)
end

@testset "orthant estimators: exact cases, determinism, agreement" begin
    rng = StableRNG(1)
    T, N = 4, 60
    n2t = n_to_t(N, T)
    estimators = (FixedQMC(), FixedQMC(points=50, seed=3), EPOrthant(), EPOrthant(correction=:pairs),
        EPOrthant(correction=:none))

    # one site: P(wet) = B, exactly, for every estimator
    m1 = small_spatial(rng; K=2, D=1, T, order=0)
    hmm1 = ARPeriodicHMMSpatial(m1)
    _, Y1 = rand(StableRNG(2), hmm1, n2t; Y_past=zeros(Bool, 1, 0), seq=true)
    exact1 = [Y1[1, n] ? log(hmm1.B[k, n2t[n], 1, 1]) : log1p(-hmm1.B[k, n2t[n], 1, 1]) for n = 1:N, k = 1:2]
    for est in estimators
        @test loglikelihoods(hmm1, Y1, zeros(Bool, 1, 0); n2t, emission=est) ≈ exact1 rtol = 1e-10
    end

    # sites far apart: the field is independent and the probability is the product of the margins
    mI = small_spatial(rng; K=2, D=4, T, order=0, ranges=[1e-3, 2e-3])
    hmmI = ARPeriodicHMMSpatial(mI)
    _, YI = rand(StableRNG(3), hmmI, n2t; Y_past=zeros(Bool, 4, 0), seq=true)
    exactI = [sum(YI[i, n] ? log(hmmI.B[k, n2t[n], i, 1]) : log1p(-hmmI.B[k, n2t[n], i, 1]) for i = 1:4)
              for n = 1:N, k = 1:2]
    for est in estimators
        @test loglikelihoods(hmmI, YI, zeros(Bool, 4, 0); n2t, emission=est) ≈ exactI rtol = 1e-8
    end

    # two sites: the pair correction makes EP exact; the fixed QMC is close to a fine reference
    m2 = small_spatial(rng; K=2, D=2, T, order=0, ranges=[200.0, 400.0])
    hmm2 = ARPeriodicHMMSpatial(m2)
    _, Y2 = rand(StableRNG(4), hmm2, n2t; Y_past=zeros(Bool, 2, 0), seq=true)
    ll_opw = loglikelihoods(hmm2, Y2, zeros(Bool, 2, 0); n2t, emission=EPOrthant())
    @test ll_opw ≈ loglikelihoods(hmm2, Y2, zeros(Bool, 2, 0); n2t, emission=EPOrthant(correction=:pairs)) rtol = 1e-10
    ref2 = loglikelihoods(hmm2, Y2, zeros(Bool, 2, 0); n2t, QMC_m=20_000, rng=StableRNG(5))
    @test maximum(abs, ll_opw .- ref2) < 2e-3
    @test maximum(abs, ll_opw .- loglikelihoods(hmm2, Y2, zeros(Bool, 2, 0); n2t, emission=FixedQMC(points=4000))) < 2e-3

    # five sites with memory: deterministic, and close to a fine reference
    m5 = small_spatial(rng; K=2, D=5, T, order=1)
    hmm5 = ARPeriodicHMMSpatial(m5)
    Y5_past = rand(StableRNG(6), Bool, 5, 1)
    _, Y5 = rand(StableRNG(7), hmm5, n2t; Y_past=Y5_past, seq=true)
    ref5 = loglikelihoods(hmm5, Y5, Y5_past; n2t, QMC_m=4000, rng=StableRNG(8))
    @test maximum(abs, ref5 .- loglikelihoods(hmm5, Y5, Y5_past; n2t, emission=FixedQMC(points=200_000))) < 2e-3
    for est in (estimators..., FixedQMC(points=1000))
        ll = loglikelihoods(hmm5, Y5, Y5_past; n2t, emission=est)
        @test ll == loglikelihoods(hmm5, Y5, Y5_past; n2t, emission=est, rng=StableRNG(99))
        err = abs.(ll .- ref5)
        if est isa FixedQMC && something(est.points, 5 * m5.stored.QMC_m) < 1000
            @test sum(err) / length(err) < 0.03   # 50 points: unbiased, noisy on the unlikely days
        else
            @test maximum(err) < (est isa EPOrthant && est.correction === :none ? 0.2 : 1e-2)
        end
    end
    # the seed moves the fixed QMC within its error
    @test loglikelihoods(hmm5, Y5, Y5_past; n2t, emission=FixedQMC(seed=1)) !=
          loglikelihoods(hmm5, Y5, Y5_past; n2t, emission=FixedQMC(seed=2))

    # the default is the random QMC, bit for bit
    @test loglikelihoods(hmm5, Y5, Y5_past; n2t, rng=StableRNG(9)) ==
          loglikelihoods(hmm5, Y5, Y5_past; n2t, rng=StableRNG(9), emission=RandomQMC())
    @test loglikelihood(m5, Y5, Y5_past; n2t, emission=FixedQMC()) ==
          loglikelihood(m5, Y5, Y5_past; n2t, emission=FixedQMC())

    @test_throws ArgumentError FixedQMC(points=0)
    @test_throws ArgumentError EPOrthant(correction=:nosuch)
    @test_throws ArgumentError EPOrthant(tol=0)
    @test_throws ArgumentError EPOrthant(maxsweeps=0)
end

@testset "the adjoint of the fixed-order QMC" begin
    rng = StableRNG(11)
    D, M = 6, 300
    xy = rand(rng, D, 2) .* 300
    h = [sqrt(sum(abs2, xy[i, :] .- xy[j, :])) for i in 1:D, j in 1:D]
    R = 180.0
    C(R) = exp.(-h ./ R)
    y = [true, false, true, true, false, false]
    c = randn(rng, D)
    order = Int32.(sortperm(c))
    shift = rand(rng, D)
    rich = SPSM._richtmyer(D)
    logp(C, c) = SPSM._fixed_qmc_logprob!(SPSM._QMCWork(D), C, y, c, order, M, shift, rich)
    cbar = zeros(D)
    g = DIRECT_EXT._QMCGradWork(D)
    lp, Rbar = DIRECT_EXT._fixed_qmc_gradient!(cbar, g, C(R), h, R, y, c, order, M, shift, rich)
    @test lp ≈ logp(C(R), c) rtol = 1e-12
    for i = 1:D
        e = zeros(D)
        e[i] = 1e-6
        @test cbar[i] ≈ (logp(C(R), c .+ e) - logp(C(R), c .- e)) / 2e-6 rtol = 1e-5 atol = 1e-8
    end
    @test Rbar ≈ (logp(C(R + 1e-4), c) - logp(C(R - 1e-4), c)) / 2e-4 rtol = 1e-5
end

@testset "the gradient of the direct objective, every family" begin
    rng = StableRNG(21)
    K, D, T, order, deg, N = 2, 3, 5, 1, 1, 300
    n2t = n_to_t(N, T)
    common = (; solver=SOLVER, adtype=default_adtype(), ensemble=default_ensemble(), solve_kwargs=(;))

    truth = SmoothARPeriodicHMM(fill(1 / K, K), 0.5randn(rng, K, K - 1, 2deg + 1), 0.5randn(rng, K, D, 2^order, 2deg + 1), T)
    Y_past = rand(rng, Bool, D, order)
    _, Y = rand(StableRNG(22), truth, n2t; Y_past, seq=true)
    m0 = SmoothARPeriodicHMM([0.3, 0.7], 0.5randn(rng, K, K - 1, 2deg + 1), 0.5randn(rng, K, D, 2^order, 2deg + 1), T)
    for (Ys, pasts, n2ts) in ((Y, Y_past, n2t), ([Y[:, 1:120], Y[:, 121:end]], [Y_past, Y_past], [n2t[1:120], n2t[121:end]]))
        for loss in (nothing, RidgePenalty(0.3), DifferencePenalty(0.5))
            Yc, lag_cat, n2tc, ends = SPSM._sequences(m0, Ys, pasts, n2ts)
            cfg = DIRECT_EXT.SmoothHMMContext(m0, Yc, lag_cat, n2tc; common..., additional_loss=loss)
            fitted = SmoothARPeriodicHMM(copy(m0.ps), copy(m0.stored), m0.nT, m0.basis_A, m0.basis_B, cfg)
            SPSM._refresh!(fitted)
            @test direct_gradient_error(fitted, DIRECT_EXT._columns(Yc), SeasonalControls(n2tc, lag_cat), ends;
                loss=cfg.loss) < 1e-4
        end
    end

    orders = [0, 1, 2]
    θᴮs = [[0.5randn(rng, 2deg + 1) for h = 1:2^orders[j]] for k = 1:K, j = 1:D]
    ms = SmoothsARPeriodicHMM(fill(1 / K, K), 0.5randn(rng, K, K - 1, 2deg + 1), θᴮs, T)
    Pm = [rand(rng, Bool, orders[j]) for j in 1:D]
    Yc, lag_cat, n2tc, ends = SPSM._sequences(ms, Y, Pm, n2t)
    cfg = DIRECT_EXT.SmoothsHMMContext(ms, Yc, lag_cat, n2tc; common..., additional_loss=RidgePenalty(0.2))
    fitted = SmoothsARPeriodicHMM(copy(ms.θᴬ), deepcopy(ms.θᴮ), copy(ms.stored), ms.nT, ms.basis_A, ms.basis_B, cfg)
    SPSM._refresh!(fitted)
    @test direct_gradient_error(fitted, DIRECT_EXT._columns(Yc), SeasonalControls(n2tc, lag_cat), ends;
        loss=cfg.loss) < 1e-4

    for (fam, init, y) in ((Normal, [(μ=0.0, σ=1.0), (μ=2.0, σ=1.0)], reshape(vcat(randn(rng, N ÷ 2), 2 .+ randn(rng, N ÷ 2)), 1, N)),
        (Poisson, [(λ=1.0,), (λ=4.0,)], reshape(Float64.(vcat(rand(rng, Poisson(1), N ÷ 2), rand(rng, Poisson(4), N ÷ 2))), 1, N)))
        mh = SmoothPeriodicHMM(fam, 2, 1, T; init)
        cfg = DIRECT_EXT.DistHMMContext(mh, y, n2t; common..., additional_loss=nothing)
        fitted = SmoothPeriodicHMM(copy(mh.ps), mh.families, copy(mh.stored), mh.nT, mh.basis_A, cfg)
        SPSM._refresh!(fitted)
        @test direct_gradient_error(fitted, DIRECT_EXT._columns(y), SeasonalControls(n2t), [N]) < 1e-4
    end

    msp = small_spatial(rng; K, D=4, T, order)
    Ysp_past = rand(rng, Bool, 4, order)
    _, Ysp = rand(StableRNG(23), ARPeriodicHMMSpatial(msp), n2t; Y_past=Ysp_past, seq=true)
    for loss in (nothing, RidgePenalty(0.3))
        Yc, lag_cat, n2tc, ends = SPSM._sequences(msp, Ysp, Ysp_past, n2t)
        cfg = DIRECT_EXT.SpatialHMMContext(msp, Yc, lag_cat, n2tc; wp=ones(4, 4), QMC_E=1, maxiters_R=10, common...,
            additional_loss=loss)
        fitted = SmoothARPeriodicHMMSpatial(copy(msp.ps), deepcopy(msp.stored), msp.nT, msp.basis_A, msp.basis_B,
            msp.basis_R, cfg)
        SPSM._refresh!(fitted)
        @test direct_gradient_error(fitted, DIRECT_EXT._columns(Yc), SeasonalControls(n2tc, lag_cat), ends;
            loss=cfg.loss, emission=FixedQMC(points=200)) < 1e-4
    end
end

@testset "finish = DirectLoglikelihood(): Bernoulli HMMs and any emission" begin
    rng = StableRNG(31)
    K, D, T, order, deg, N = 2, 3, 6, 1, 1, 500
    n2t = n_to_t(N, T)
    truth = SmoothARPeriodicHMM(fill(1 / K, K), randn(rng, K, K - 1, 2deg + 1), randn(rng, K, D, 2^order, 2deg + 1), T)
    Y_past = rand(rng, Bool, D, order)
    _, Y = rand(StableRNG(32), truth, n2t; Y_past, seq=true)
    m0 = SmoothARPeriodicHMM(fill(1 / K, K), 0.3randn(rng, K, K - 1, 2deg + 1), 0.3randn(rng, K, D, 2^order, 2deg + 1), T)
    ll(m) = loglikelihood(m, Y, Y_past; n2t)
    p0 = copy(parameters(m0))

    m_em, h_em = fit_mle(m0, Y, Y_past; n2t, solver=SOLVER, maxiter=3)
    m_nothing, h_nothing = fit_mle(m0, Y, Y_past; n2t, solver=SOLVER, maxiter=3, finish=nothing)
    @test parameters(m_nothing) == parameters(m_em) && h_nothing.logtots == h_em.logtots

    m_d, h_d = fit_mle(m0, Y, Y_past; n2t, solver=SOLVER, maxiter=3, finish=DirectLoglikelihood(maxiters=200))
    @test parameters(m0) == p0
    @test h_d.logtots[1:length(h_em.logtots)] == h_em.logtots
    @test length(h_d.logtots) == length(h_em.logtots) + 1
    @test ll(m_d) ≈ loglikelihood(h_d) rtol = 1e-10
    @test ll(m_d) > ll(m_em) + 1
    @test h_d.iterations == h_em.iterations && h_d.best_iteration == length(h_d.logtots)
    # the direct fit reaches a stationary point: further EM barely moves it
    _, h_more = fit_mle(m_d, Y, Y_past; n2t, solver=SOLVER, maxiter=5)
    @test maximum(h_more.logtots) - ll(m_d) < 1e-2

    # instead of the EM, and in several rounds
    m_0, h_0 = fit_mle(m0, Y, Y_past; n2t, solver=SOLVER, maxiter=0, finish=DirectLoglikelihood(rounds=2))
    @test length(h_0.logtots) == 2 && issorted(h_0.logtots) && h_0.logtots[1] > ll(m0)
    @test h_0.iterations == 0
    @test ll(m_0) ≈ loglikelihood(h_0) rtol = 1e-10
    @test ll(m_0) ≈ ll(m_d) atol = 1e-2
    # one iteration moves a little, upward
    m_1, _ = fit_mle(m0, Y, Y_past; n2t, solver=SOLVER, maxiter=0, finish=DirectLoglikelihood(maxiters=1))
    @test ll(m0) < ll(m_1) < ll(m_0)

    # one state: no transitions, no initial law
    m1 = SmoothARPeriodicHMM([1.0], zeros(1, 0, 2deg + 1), 0.3randn(rng, 1, D, 2^order, 2deg + 1), T)
    m1_d, h1 = fit_mle(m1, Y, Y_past; n2t, solver=SOLVER, maxiter=0, finish=DirectLoglikelihood())
    m1_em, _ = fit_mle(m1, Y, Y_past; n2t, solver=SOLVER, maxiter=20, tol=1e-10)
    @test loglikelihood(m1_d, Y, Y_past; n2t) ≈ loglikelihood(m1_em, Y, Y_past; n2t) atol = 1e-4

    # several sequences, and a penalty: the penalized objective rises
    Ys, Ypasts, n2ts = [Y[:, 1:200], Y[:, 201:end]], [Y_past, Y[:, 200:200]], [n2t[1:200], n2t[201:end]]
    for loss in (nothing, RidgePenalty(1.0))
        mr, hr = fit_mle(m0, Ys, Ypasts; n2t=n2ts, solver=SOLVER, maxiter=2, additional_loss=loss)
        mf, hf = fit_mle(m0, Ys, Ypasts; n2t=n2ts, solver=SOLVER, maxiter=2, additional_loss=loss,
            finish=DirectLoglikelihood())
        @test hf.penalized == (loss !== nothing)
        @test loglikelihood(hf) > loglikelihood(hr)
        loss === nothing && @test loglikelihood(mf, Ys, Ypasts; n2t=n2ts) ≈ loglikelihood(hf) rtol = 1e-10
    end

    @test_throws ArgumentError fit_mle(m0, Y, Y_past; n2t, solver=SOLVER, finish=:direct)
    @test_throws ArgumentError fit_mle(m0, Y, Y_past; n2t, solver=SOLVER, maxiter=0,
        finish=DirectLoglikelihood(emission=FixedQMC()))
    @test_throws ArgumentError DirectLoglikelihood(maxiters=0)
    @test_throws ArgumentError DirectLoglikelihood(rounds=0)

    # site-dependent memory
    orders = [0, 1, 2]
    ms = SmoothsARPeriodicHMM(fill(1 / K, K), 0.3randn(rng, K, K - 1, 2deg + 1),
        [[0.3randn(rng, 2deg + 1) for h = 1:2^orders[j]] for k = 1:K, j = 1:D], T)
    Pm = [rand(StableRNG(33 + j), Bool, orders[j]) for j in 1:D]
    ms_em, _ = fit_mle(ms, Y, Pm; n2t, solver=SOLVER, maxiter=3)
    ms_d, hs = fit_mle(ms, Y, Pm; n2t, solver=SOLVER, maxiter=3, finish=DirectLoglikelihood())
    @test loglikelihood(ms_d, Y, Pm; n2t) ≈ loglikelihood(hs) rtol = 1e-10
    @test loglikelihood(ms_d, Y, Pm; n2t) > loglikelihood(ms_em, Y, Pm; n2t)

    # any emission
    mh = SmoothPeriodicHMM(Normal, 2, 1, T; init=[(μ=0.0, σ=1.0), (μ=1.0, σ=1.0)])
    y = vcat(randn(rng, N ÷ 2), 2.5 .+ randn(rng, N ÷ 2))
    mh_em, _ = fit_mle(mh, y; n2t, solver=SOLVER, maxiter=3)
    mh_d, hh = fit_mle(mh, y; n2t, solver=SOLVER, maxiter=3, finish=DirectLoglikelihood())
    @test loglikelihood(mh_d, y; n2t) ≈ loglikelihood(hh) rtol = 1e-10
    @test loglikelihood(mh_d, y; n2t) > loglikelihood(mh_em, y; n2t)
end

@testset "the spatial HMM: deterministic EM, direct finish, fit given states" begin
    rng = StableRNG(41)
    K, D, T, order = 2, 4, 6, 1
    N = 360
    n2t = n_to_t(N, T)
    truth = small_spatial(rng; K, D, T, order, ranges=[100.0, 400.0])
    Y_past = rand(rng, Bool, D, order)
    z, Y = rand(StableRNG(42), ARPeriodicHMMSpatial(truth), n2t; Y_past, seq=true)
    m0 = SmoothARPeriodicHMMSpatial(fill(1 / K, K), parameters(truth).A .+ 0.3randn(rng, K, K - 1, 3),
        parameters(truth).B .+ 0.3randn(rng, K, D, 2^order, 3), parameters(truth).R .+ 0.2randn(rng, K, 3), T,
        truth.stored.h; QMC_m=10)
    p0 = copy(parameters(m0))
    est = FixedQMC(points=200)
    ll(m) = loglikelihood(m, Y, Y_past; n2t, emission=est)

    # the default is today's fit, bit for bit
    run(; kw...) = fit_mle(m0, Y, Y_past; n2t, solver=SOLVER, maxiter=2, maxiters_R=5, rng=Xoshiro(1), kw...)
    m_r, h_r = run()
    m_rr, h_rr = run(; emission=RandomQMC(), finish=nothing)
    @test parameters(m_rr) == parameters(m_r) && h_rr.logtots == h_r.logtots

    # a deterministic E-step does not depend on the rng
    m_f1, h_f1 = run(; emission=est)
    m_f2, h_f2 = run(; emission=est, rng=Xoshiro(2))
    @test parameters(m_f1) == parameters(m_f2) && h_f1.logtots == h_f2.logtots
    @test isfinite(loglikelihood(h_f1)) && parameters(m0) == p0

    # the direct finish rises above the EM in the same estimate
    m_d, h_d = run(; emission=est, finish=DirectLoglikelihood(maxiters=60))
    @test ll(m_d) ≈ loglikelihood(h_d) rtol = 1e-8
    @test ll(m_d) > ll(m_f1)
    # its estimator defaults to the EM's, else to a FixedQMC; EP has no gradient yet
    @test_throws ArgumentError run(; maxiter=0, finish=DirectLoglikelihood(emission=EPOrthant()))
    m_dz, h_dz = fit_mle(m0, Y, Y_past; n2t, solver=SOLVER, maxiter=0,
        finish=DirectLoglikelihood(maxiters=30, emission=est))
    @test length(h_dz.logtots) == 1 && h_dz.logtots[1] > ll(m0)
    @test ll(m_dz) ≈ loglikelihood(h_dz) rtol = 1e-8

    # the fit given the states, from the true path
    W = OneHot(z, K)
    m_w = fit_mle(m0, Y, W; past=(; Y=Y_past), n2t, solver=SOLVER)
    @test parameters(m0) == p0
    @test parameters(m_w).A == parameters(m0).A            # `fixed = (:A,)` by default
    @test parameters(m_w).B != parameters(m0).B
    # fixed emissions with the transitions fitted
    m_wA = fit_mle(m0, Y, W; past=(; Y=Y_past), n2t, solver=SOLVER, fixed=(:B,))
    @test parameters(m_wA).B == parameters(m0).B && parameters(m_wA).R == parameters(m0).R
    @test parameters(m_wA).A != parameters(m0).A
    # the exact weighted fit beats the composite one on the weighted emission loglikelihood
    m_wd = fit_mle(m0, Y, W; past=(; Y=Y_past), n2t, solver=SOLVER, finish=DirectLoglikelihood(maxiters=100, emission=est))
    weighted(m) = sum(loglikelihoods(ARPeriodicHMMSpatial(m), Y, Y_past; n2t, emission=est)[n, z[n]] for n = 1:N)
    @test weighted(m_wd) > weighted(m_w)
    # soft weights agree with the one-hot ones when they are one-hot
    m_ws = fit_mle(m0, Y, Float64.(Matrix(W)); past=(; Y=Y_past), n2t, solver=SOLVER)
    @test parameters(m_ws) ≈ parameters(m_w) rtol = 1e-8

    @test_throws ArgumentError fit_mle(m0, Y, W; past=(; Y=Y_past), n2t, solver=SOLVER, fixed=(:B,),
        finish=DirectLoglikelihood())
    @test_throws ArgumentError fit_mle(m0, Y, Float64.(Matrix(W)); past=(; Y=Y_past), n2t, solver=SOLVER, fixed=())
    @test_throws ArgumentError fit_mle(m0, Y, W; n2t, solver=SOLVER)   # the memory needs `past.Y`
end

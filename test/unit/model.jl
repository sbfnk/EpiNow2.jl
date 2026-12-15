@testitem "Model helpers" setup = [TestSetup] begin
    # convolve
    signal = [1.0, 2.0, 3.0, 4.0, 5.0]
    kernel = [0.5, 0.3, 0.2]
    result = EpiNow2.convolve(signal, kernel)
    @test length(result) == 5
    @test result[1] ≈ 1.0 * 0.5

    # HSGP basis
    basis = EpiNow2.hsgp_basis(5, 1.5, 30)
    @test size(basis) == (30, 5)

    # HSGP coefficients
    spd = EpiNow2.hsgp_coefficients(5, 1.5, 0.1, 0.5, matern, 1.5)
    @test length(spd) == 5
    @test all(isfinite.(spd))

    # NegativeBinomial2
    nb = EpiNow2.NegativeBinomial2(10.0, 5.0)
    @test nb isa NegativeBinomial
    @test mean(nb) ≈ 10.0
end

@testitem "R_to_growth / growth_to_R" setup = [TestSetup] begin
    gt_pmf = [0.3, 0.4, 0.2, 0.1]
    # Normal case
    r = R_to_growth(1.5, gt_pmf)
    @test isfinite(r)
    @test r > 0

    # R=1 should give r≈0
    r1 = R_to_growth(1.0, gt_pmf)
    @test abs(r1) < 0.01

    # Round-trip: R → r → R
    R_back = growth_to_R(r, gt_pmf)
    @test R_back ≈ 1.5 atol = 0.05
end

@testitem "GP basis settings follow the lengthscale prior" setup = [TestSetup] begin
    # Reference values from R's gp_basis_settings() with the default
    # Matern 3/2 kernel and lengthscale prior, LogNormal(mean = 21, sd = 7,
    # max = 60).
    gp = gp_opts()
    q = EpiNow2.gp_ls_quantiles(gp.ls)
    @test q ≈ [11.68003, 33.94469] rtol = 1.0e-5
    for (n, L, M) in ((29, 10.91079, 45), (59, 5.267279, 45), (100, 3.085881, 45))
        settings = EpiNow2.gp_basis_settings(gp, n)
        @test settings[1] ≈ L rtol = 1.0e-5
        @test settings[2] == M
    end
    m52 = EpiNow2.gp_basis_settings(gp_opts(matern_order = 2.5), 59)
    @test m52[1] ≈ 4.799077 rtol = 1.0e-5
    @test m52[2] == 32
    se_settings = EpiNow2.gp_basis_settings(gp_opts(kernel = se), 59)
    @test se_settings[1] ≈ 3.745621 rtol = 1.0e-5
    @test se_settings[2] == 17
    @test EpiNow2.gp_basis_settings(gp_opts(kernel = periodic), 59) == (1.5, 10)
    # Explicit settings are used as given
    @test EpiNow2.gp_basis_settings(
        gp_opts(basis_prop = 0.2, boundary_scale = 1.5), 59
    ) == (1.5, 12)
end

@testitem "uncertain delay PMFs keep the partials of all model parameters" setup = [TestSetup] begin
    using ForwardDiff
    gamma = UncertainDistribution(
        (shape, rate) -> Gamma(shape, 1 / rate),
        [truncated(Normal(1.4, 0.48); lower = 0.01), truncated(Normal(0.38, 0.25); lower = 0.01)],
        14.0
    )
    lognormal = UncertainDistribution(
        (μ, σ) -> LogNormal(μ, σ),
        [Normal(1.6, 0.1), truncated(Normal(0.5, 0.05); lower = 0.01)],
        10.0
    )
    # The delay parameters sit among other parameters, as in the model, so
    # the PMF has partials with respect to parameters it does not depend on.
    for (ud, pars) in ((gamma, [1.4, 0.38]), (lognormal, [1.6, 0.5]))
        y = [0.3, pars..., 2.0]
        direct(y) = EpiNow2.discretise_ad(ud.constructor(y[2:3]...), Int(ud.max)) .* y[1] .+ y[4]
        chained(y) = EpiNow2._uncertain_pmf([ud], [y[2:3]], [1.0]) .* y[1] .+ y[4]
        @test chained(y) ≈ direct(y)
        @test ForwardDiff.jacobian(chained, y) ≈ ForwardDiff.jacobian(direct, y)
        @test ForwardDiff.jacobian(chained, y)[:, 2:3] != zeros(Int(ud.max) + 1, 2)
    end
end

@testitem "the fused likelihood has the gradient of its composition" setup = [TestSetup] begin
    using ForwardDiff, Random
    Random.seed!(2)
    seeding, n, n_R, n_gt, n_delay, n_gp, n_bp = 14, 60, 74, 14, 29, 8, 5
    gp_design, bp_design = randn(n_R, n_gp), randn(n_R, n_bp)
    cases = rand(0:200, n)
    cases[5] = 0
    # Every input depends on the parameters, so each gets partials.
    function inputs(x)
        offset = 0
        take(k) = (offset += k; x[(offset - k + 1):offset])
        log_R = EpiNow2.LogLinearRt(
            take(1)[1], (gp_design, take(n_gp)), (bp_design, take(n_bp) ./ 5), n_R
        )
        initial = exp.(take(seeding))
        gt = abs.(take(n_gt))
        delay = abs.(take(n_delay))
        multiplier = exp.(take(n) ./ 3)
        φ = exp(take(1)[1])
        return log_R, initial, gt ./ sum(gt), delay ./ sum(delay), multiplier, φ
    end
    composed(x) = invoke(
        EpiNow2._renewal_negbin_loglik, NTuple{8, Any}, inputs(x)..., cases, n
    )
    fused(x) = EpiNow2._renewal_negbin_loglik(inputs(x)..., cases, n)
    x = 0.3 .* randn(1 + n_gp + n_bp + seeding + n_gt + n_delay + n + 1)
    @test fused(x) ≈ composed(x)
    @test ForwardDiff.gradient(fused, x) ≈ ForwardDiff.gradient(composed, x)

    # Inputs without partials, as with a fixed delay or no truncation, and
    # no breakpoints.
    log_R, initial, gt, delay, multiplier, φ = inputs(x)
    scaled(f) = y -> f(
        EpiNow2.LogLinearRt(y[1], log_R.gp, nothing, n_R),
        initial, gt, delay, multiplier, φ, cases, n
    )
    @test ForwardDiff.gradient(scaled(EpiNow2._renewal_negbin_loglik), [1.1]) ≈
        ForwardDiff.gradient(
        scaled((a...) -> invoke(EpiNow2._renewal_negbin_loglik, NTuple{8, Any}, a...)),
        [1.1]
    )
end

@testitem "model gradients match finite differences with every observation step" setup = [TestSetup] begin
    using ForwardDiff, Random
    dynamicppl = EpiNow2.Turing.DynamicPPL
    lognormal = UncertainDistribution(
        (μ, σ) -> LogNormal(μ, σ),
        [Normal(0.5, 0.2), truncated(Normal(0.3, 0.1); lower = 0.01)], 10.0
    )
    model = EpiNow2.assemble_model(
        EpiNow2.EpiData(_test_data());
        generation_time = gt_opts(Gamma(2.0, 2.0)),
        delays = delay_opts(lognormal), truncation = trunc_opts(lognormal),
        rt = rt_opts(), backcalc = EpiNow2.backcalc_opts(), gp = gp_opts(),
        obs = obs_opts(scale = truncated(Normal(0.5, 0.1); lower = 0, upper = 1)),
        forecast = forecast_opts(horizon = 7)
    ).model
    ldf = dynamicppl.LogDensityFunction(
        model, dynamicppl.getlogjoint_internal, dynamicppl.LinkAll();
        adtype = AutoForwardDiff()
    )
    n = dynamicppl.LogDensityProblems.dimension(ldf)
    Random.seed!(1)
    θ = 0.3 .* randn(n)
    _, gradient = dynamicppl.LogDensityProblems.logdensity_and_gradient(ldf, θ)
    h = 1.0e-6
    finite = map(1:n) do i
        e = h .* (1:n .== i)
        (
            dynamicppl.LogDensityProblems.logdensity(ldf, θ .+ e) -
                dynamicppl.LogDensityProblems.logdensity(ldf, θ .- e)
        ) / 2h
    end
    @test isapprox(gradient, finite; rtol = 1.0e-5)
end

@testitem "Rt design matrices reproduce the GP and breakpoint paths" setup = [TestSetup] begin
    using Random, Statistics
    Random.seed!(4)
    total_times, n_observed, n_basis = 30, 24, 6
    bps = vcat(fill(1, 7), fill(2, 7), fill(3, 7), fill(4, 9))
    bp_n = maximum(bps) - 1
    coefficients, effects = randn(n_basis), randn(bp_n)
    hold(x) = x[min.(1:total_times, length(x))]
    centre(x) = x .- mean(x[1:n_observed])
    bp_path = vcat(0.0, cumsum(effects))[bps]
    # A non-stationary GP of daily increments, ending before the forecast.
    basis = randn(total_times - 4, n_basis)
    design = EpiNow2._rt_design(basis, false, total_times, n_observed, bp_n, bps)
    gp_path = hold(vcat(0.0, cumsum(basis * coefficients)))
    @test design.gp * coefficients ≈ centre(gp_path)
    @test design.bp * effects ≈ centre(bp_path)
    # A stationary GP is neither summed nor centred.
    basis = randn(total_times - 3, n_basis)
    design = EpiNow2._rt_design(basis, true, total_times, n_observed, 0, bps)
    @test design.gp * coefficients ≈ hold(basis * coefficients)
    @test isnothing(design.bp)
end

@testitem "the Poisson likelihood returns NaN rather than failing on a NaN mean" setup = [TestSetup] begin
    for y in (0, 1, 7, 250), μ in (1.0e-6, 0.3, 12.0, 900.0)
        @test EpiNow2._poisson_logpmf(y, μ) ≈ logpdf(Poisson(μ), y)
    end
    @test isnan(EpiNow2._poisson_logpmf(3, NaN))
end

@testitem "uncertain delay PMFs are built once for all chunks of a gradient" setup = [TestSetup] begin
    using ForwardDiff
    calls = Ref(0)
    ud = UncertainDistribution(
        (μ, σ) -> (calls[] += 1; LogNormal(μ, σ)),
        [Normal(1.6, 0.1), truncated(Normal(0.5, 0.05); lower = 0.01)],
        10.0
    )
    fixed = [1.0]
    f(y) = EpiNow2._uncertain_pmf([ud], [y[2:3]], fixed) .* y[1] .+ y[4]
    reference(y) = EpiNow2.discretise_ad(LogNormal(y[2], y[3]), 10) .* y[1] .+ y[4]
    y = [0.3, 1.6, 0.5, 2.0]
    cfg = ForwardDiff.JacobianConfig(f, y, ForwardDiff.Chunk{1}())
    f(y)
    calls[] = 0
    @test ForwardDiff.jacobian(f, y, cfg) ≈ ForwardDiff.jacobian(reference, y)
    @test calls[] == 1
    y2 = [0.3, 1.7, 0.4, 2.0]
    @test ForwardDiff.jacobian(f, y2, cfg) ≈ ForwardDiff.jacobian(reference, y2)
    @test calls[] == 2
end

@testitem "ReverseDiff and ForwardDiff gradients of the model log density agree" setup = [TestSetup] begin
    using EpiNow2: CSV
    using ADTypes
    DPPL = EpiNow2.Turing.DynamicPPL
    LDP = DPPL.LogDensityProblems

    data = CSV.read(
        joinpath(pkgdir(EpiNow2), "test", "reference", "example_confirmed_full.csv"), DataFrame
    )
    data.date = Date.(data.date)
    model = EpiNow2.assemble_model(
        EpiNow2.EpiData(first(data, 60));
        generation_time = gt_opts(discretise(Gamma(3.6, 1.0); max = 14)),
        delays = delay_opts(discretise(LogNormal(1.62, 0.418); max = 14)),
        truncation = trunc_opts(), rt = rt_opts(), backcalc = backcalc_opts(),
        gp = gp_opts(), obs = obs_opts(), forecast = forecast_opts(horizon = 7)
    ).model
    ldf(ad) = DPPL.LogDensityFunction(
        model, DPPL.getlogjoint_internal, DPPL.LinkAll(); adtype = ad
    )
    forward, reverse_ = ldf(AutoForwardDiff()), ldf(AutoReverseDiff())
    D = LDP.dimension(forward)

    rng = Xoshiro(1)
    compared = Ref(0)
    for _ in 1:20
        θ = 0.3 .* randn(rng, D)
        lp, g_forward = LDP.logdensity_and_gradient(forward, θ)
        isfinite(lp) && all(isfinite, g_forward) || continue
        g_reverse = LDP.logdensity_and_gradient(reverse_, θ)[2]
        @test maximum(abs.(g_forward .- g_reverse) ./ (1 .+ abs.(g_forward))) < 1.0e-6
        compared[] += 1
    end
    @test compared[] >= 10
end

@testitem "negative binomial log-PMF has the analytic gradient under ReverseDiff at very large means" setup = [TestSetup] begin
    using EpiNow2: ReverseDiff
    using ForwardDiff
    for μ in (1.0e3, 1.0e100, 1.0e170), (y, φ) in ((0, 5.0), (7, 0.3), (50, 20.0))
        f(x) = EpiNow2._negbin2_logpmf(y, x[1], x[2])
        g_reverse = ReverseDiff.gradient(f, [μ, φ])
        g_forward = ForwardDiff.gradient(f, [μ, φ])
        # d/dμ = y/μ - (y + φ)/(μ + φ)
        # The gradient is tiny at large μ. Use a relative tolerance, because an
        # absolute one would pass a zero gradient.
        @test g_reverse[1] ≈ y / μ - (y + φ) / (μ + φ) rtol = 1.0e-6 atol = 0
        @test g_reverse ≈ g_forward rtol = 1.0e-6 atol = 0
    end
end

@testitem "the negative binomial likelihood keeps its gradient at very large means" setup = [TestSetup] begin
    using ForwardDiff
    cases = [0, 3, 250, 4000]
    φ = 4.0
    for log_mean in (-10.0, 3.0, 60.0, 200.0, 400.0, 650.0)
        f(x) = EpiNow2._negbin2_loglik(cases, exp.(x), φ, 4)
        x = fill(log_mean, 4)
        μ = exp(log_mean)
        # d/dlog(μ) of the log PMF is y - (y + φ) μ / (μ + φ).
        exact = cases .- (cases .+ φ) ./ (1 + φ / μ)
        @test ForwardDiff.gradient(f, x) ≈ exact
        @test EpiNow2.ReverseDiff.gradient(f, x) ≈ exact
        @test f(x) ≈ sum(logpdf(EpiNow2.NegativeBinomial2(μ, φ), y) for y in cases) rtol = 1.0e-8
    end
end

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
        chained(y) = EpiNow2._uncertain_component_pmf(ud, y[2:3]) .* y[1] .+ y[4]
        @test chained(y) ≈ direct(y)
        @test ForwardDiff.jacobian(chained, y) ≈ ForwardDiff.jacobian(direct, y)
        @test ForwardDiff.jacobian(chained, y)[:, 2:3] != zeros(Int(ud.max) + 1, 2)
    end
end

@testitem "the fused likelihood has the gradient of its composition" setup = [TestSetup] begin
    using ForwardDiff, Random
    Random.seed!(2)
    seeding, n, n_R, n_gt, n_delay = 14, 60, 74, 14, 29
    cases = rand(0:200, n)
    cases[5] = 0
    # Every input depends on the parameters, so each gets partials.
    function inputs(x)
        offset = 0
        take(k) = (offset += k; x[(offset - k + 1):offset])
        R = exp.(take(n_R) ./ 5)
        initial = exp.(take(seeding))
        gt = abs.(take(n_gt))
        delay = abs.(take(n_delay))
        multiplier = exp.(take(n) ./ 3)
        φ = exp(take(1)[1])
        return R, initial, gt ./ sum(gt), delay ./ sum(delay), multiplier, φ
    end
    composed(x) = invoke(
        EpiNow2._renewal_negbin_loglik, NTuple{8, Any}, inputs(x)..., cases, n
    )
    fused(x) = EpiNow2._renewal_negbin_loglik(inputs(x)..., cases, n)
    x = randn(n_R + seeding + n_gt + n_delay + n + 1)
    @test fused(x) ≈ composed(x)
    @test ForwardDiff.gradient(fused, x) ≈ ForwardDiff.gradient(composed, x)

    # Inputs without partials, as with a fixed delay or no truncation.
    R, initial, gt, delay, multiplier, φ = inputs(x)
    scaled(f) = y -> f(R .* y[1], initial, gt, delay, multiplier, φ, cases, n)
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
        (dynamicppl.LogDensityProblems.logdensity(ldf, θ .+ e) -
            dynamicppl.LogDensityProblems.logdensity(ldf, θ .- e)) / 2h
    end
    @test isapprox(gradient, finite; rtol = 1.0e-5)
end

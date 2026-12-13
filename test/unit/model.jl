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

@testitem "uncertain delay PMFs are built once for all chunks of a gradient" setup = [TestSetup] begin
    using ForwardDiff
    calls = Ref(0)
    ud = UncertainDistribution(
        (μ, σ) -> (calls[] += 1; LogNormal(μ, σ)),
        [Normal(1.6, 0.1), truncated(Normal(0.5, 0.05); lower = 0.01)],
        10.0
    )
    f(y) = EpiNow2._uncertain_component_pmf(ud, y[2:3]) .* y[1] .+ y[4]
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
        # The gradient is tiny at large μ, so compare relatively, not with an
        # absolute tolerance that a zero gradient would satisfy.
        @test g_reverse[1] ≈ y / μ - (y + φ) / (μ + φ) rtol = 1.0e-6 atol = 0
        @test g_reverse ≈ g_forward rtol = 1.0e-6 atol = 0
    end
end

# ── Turing model implementations ─────────────────────────────────────────
#
# Direct Turing.jl implementations of EpiNow2's epidemiological models.
# Helper functions are AD-compatible with ForwardDiff.

# ══════════════════════════════════════════════════════════════════════════
# Core mathematical components (AD-safe)
# ══════════════════════════════════════════════════════════════════════════

# ── Susceptible depletion ────────────────────────────────────────────────

# The infections drawn from the susceptible pool `s` by a step asking for
# `v` are `S (1 - exp(-v / S))` with `S = max(floor, s)`. The floor avoids
# `0 / 0` once the pool is spent. The pool is `pop` less the cumulative
# infections.
struct SusceptibleDraw{T}
    floor::T
end
function ComposableRecurrences.step(::SusceptibleDraw, θ, v, s)
    S = max(θ.floor, s)
    infections = -S * expm1(-v / S)
    return infections, s - infections
end

# Renewal infections after `seed` with `pop` susceptibles, undepleted for the
# first `free_days` days. Returns the infections and infectiousness of the
# days after the seed.
function _depleted_renewal(gt_pmf, R, seed, pop, pop_floor, free_days = 0)
    free = Recurrence(gt_pmf)(R[1:free_days]; history = seed, record = Pressure())
    seen = vcat(seed, free.y)
    pool = Depletion(
        pop, SusceptibleDraw(pop_floor); pools = (; S = max(pop - sum(seen), 0))
    )
    depleted = Recurrence(gt_pmf; modifiers = (pool,))(
        R[(free_days + 1):end]; history = seen, record = Pressure()
    )
    return (;
        y = vcat(free.y, depleted.y), pressure = vcat(free.pressure, depleted.pressure),
    )
end

# ── HSGP: Hilbert space Gaussian process approximation ───────────────────

# ── HSGP approximation settings ──────────────────────────────────────────

# Half the range of the time points the GP is defined on.
gp_half_range(n::Int) = max(n - 1, 1) / 2

# Constants (m_factor, c_factor) from Riutort-Mayol et al. (2023) relating
# the lengthscale to the number of basis functions and the boundary that
# approximate it well; c_factor is unused for the periodic kernel.
function gp_approx_constants(kernel::GPKernel, matern_order::Float64)
    kernel == periodic && return (m_factor = 3.72, c_factor = NaN)
    (kernel == se || isinf(matern_order)) &&
        return (m_factor = 1.75, c_factor = 3.2)
    matern_order == 2.5 && return (m_factor = 2.65, c_factor = 4.1)
    matern_order == 0.5 && return (m_factor = 8.6, c_factor = 4.5)
    return (m_factor = 3.42, c_factor = 4.5)
end

# Quantiles of the lengthscale prior restricted to positive values.
function gp_ls_quantiles(ls::Distribution, probs = (0.05, 0.95))
    p_lower = cdf(ls, 0.0)
    return [quantile(ls, p_lower + p * (1 - p_lower)) for p in probs]
end

"""
    gp_basis_settings(gp::GPOpts, n::Int) -> (L, M)

Boundary factor `L` and number of basis functions `M` of the Hilbert space
approximation to a GP over `n` time points. Values left as `nothing` in `gp`
are chosen from the lengthscale prior so that lengthscales between its 5% and
95% quantiles are approximated well, as in R's `gp_basis_settings()`.
"""
function gp_basis_settings(gp::GPOpts, n::Int)
    S = gp_half_range(n)
    is_periodic = gp.kernel == periodic
    constants = gp_approx_constants(gp.kernel, gp.matern_order)
    q = gp_ls_quantiles(gp.ls)
    L = if is_periodic
        something(gp.boundary_scale, 1.5)
    else
        something(gp.boundary_scale, max(1.2, constants.c_factor * q[2] / S))
    end
    M = if isnothing(gp.basis_prop)
        ceil(Int, constants.m_factor * (is_periodic ? 1.0 : L) * S / q[1])
    else
        ceil(Int, n * gp.basis_prop)
    end
    return (Float64(L), max(1, M))
end

"""
    gp_ls_range(gp::GPOpts, n, L, M) -> (lower, upper)

Range of lengthscales (in days) that a Hilbert space GP approximation with
boundary factor `L` and `M` basis functions over `n` time points represents
accurately.
"""
function gp_ls_range(gp::GPOpts, n::Int, L::Float64, M::Int)
    constants = gp_approx_constants(gp.kernel, gp.matern_order)
    S = gp_half_range(n)
    is_periodic = gp.kernel == periodic
    return (
        constants.m_factor * (is_periodic ? 1.0 : L) * S / M,
        is_periodic ? Inf : L * S / constants.c_factor,
    )
end

"""
    hsgp_basis(n_basis, boundary, n_times)

Compute HSGP basis functions matching Stan's implementation.
Returns matrix of shape (n_times, n_basis).

Stan normalisation: x = 2*(x - mean(x)) / (max(x) - 1), giving x ∈ [-1, 1].
L = boundary * (max(x) - min(x)) / 2 (half-range scaled by boundary).
"""
function hsgp_basis(n_basis::Int, boundary::Float64, n_times::Int)
    # Normalise x to [-1, 1] matching Stan
    x_raw = collect(1.0:n_times)
    x_mean = mean(x_raw)
    x_range = n_times > 1 ? (x_raw[end] - x_raw[1]) : 1.0
    x = 2.0 .* (x_raw .- x_mean) ./ x_range

    L = boundary  # boundary * half-range of normalised x (which is 1)

    basis = Matrix{Float64}(undef, n_times, n_basis)
    for j in 1:n_basis
        λ = j * π / (2.0 * L)
        @. basis[:, j] = sin(λ * (x + L)) / sqrt(L)
    end
    return basis
end

"""
    diagSPD_Matern32(alpha, rho, L, n_basis)

Diagonal spectral density for Matérn 3/2 kernel.
Matches Stan: `2 * alpha * (sqrt(3)/rho)^1.5 / ((sqrt(3)/rho)^2 + ω²)`.
"""
function diagSPD_Matern32(alpha, rho, L, n_basis)
    factor = 2.0 * alpha * (sqrt(3.0) / rho)^1.5
    return [
        factor / ((sqrt(3.0) / rho)^2 + (j * π / (2.0 * L))^2)
            for j in 1:n_basis
    ]
end

"""
    diagSPD_Matern12(alpha, rho, L, n_basis)

Diagonal spectral density for Matérn 1/2 kernel (Ornstein-Uhlenbeck).
Matches Stan: `alpha * sqrt(2 / (rho * (1/rho² + ω²)))`.
"""
function diagSPD_Matern12(alpha, rho, L, n_basis)
    return [
        alpha * sqrt(2.0 / (rho * (1.0 / rho^2 + (j * π / (2.0 * L))^2)))
            for j in 1:n_basis
    ]
end

"""
    diagSPD_Matern52(alpha, rho, L, n_basis)

Diagonal spectral density for Matérn 5/2 kernel.
Matches Stan: `alpha * sqrt(16 * (sqrt(5)/rho)^5 / (3 * ((sqrt(5)/rho)² + ω²)³))`.
"""
function diagSPD_Matern52(alpha, rho, L, n_basis)
    factor = 16.0 * (sqrt(5.0) / rho)^5
    return [
        alpha * sqrt(factor / (3.0 * ((sqrt(5.0) / rho)^2 + (j * π / (2.0 * L))^2)^3))
            for j in 1:n_basis
    ]
end

"""
    diagSPD_EQ(alpha, rho, L, n_basis)

Diagonal spectral density for squared exponential (exponentiated quadratic) kernel.
"""
function diagSPD_EQ(alpha, rho, L, n_basis)
    return [
        alpha * sqrt(sqrt(2.0 * π) * rho) *
            exp(-0.25 * (rho * j * π / (2.0 * L))^2)
            for j in 1:n_basis
    ]
end

"""
    diagSPD_Periodic(alpha, rho, n_basis)

Diagonal spectral density for periodic kernel.
Uses modified Bessel function of the first kind.
Matches Stan: `q[j] = exp(log(alpha) + 0.5*(log(2) - a + log_besselI(j, a)))`.
Returns vector of length 2*n_basis (cos + sin components).
"""
function diagSPD_Periodic(alpha, rho, n_basis)
    a = 1.0 / rho^2
    q = [
        exp(
            log(alpha) + 0.5 * (
                log(2.0) - a +
                    log(besseli(j, a))
            )
        ) for j in 1:n_basis
    ]
    return vcat(q, q)
end

"""
    hsgp_periodic_basis(n_basis, w0, n_times)

Compute periodic HSGP basis functions: [cos(m*w0*x), sin(m*w0*x)]
for m = 1..n_basis. Returns matrix of shape (n_times, 2*n_basis).
"""
function hsgp_periodic_basis(n_basis::Int, w0::Float64, n_times::Int)
    x_raw = collect(1.0:n_times)
    x_mean = mean(x_raw)
    x_range = n_times > 1 ? (x_raw[end] - x_raw[1]) : 1.0
    x = 2.0 .* (x_raw .- x_mean) ./ x_range

    basis = Matrix{Float64}(undef, n_times, 2 * n_basis)
    for m in 1:n_basis
        mw0x = w0 .* x .* m
        basis[:, m] = cos.(mw0x)
        basis[:, n_basis + m] = sin.(mw0x)
    end
    return basis
end

"""
    hsgp_coefficients(n_basis, boundary, alpha, rho, kernel, matern_order)

Compute spectral density weights for HSGP basis functions using
kernel-specific closed forms matching Stan.
"""
function hsgp_coefficients(
        n_basis::Int, boundary::Float64,
        alpha, rho, kernel::GPKernel, matern_order::Float64
    )
    return if kernel == se
        diagSPD_EQ(alpha, rho, boundary, n_basis)
    elseif kernel == matern
        if matern_order ≈ 0.5
            diagSPD_Matern12(alpha, rho, boundary, n_basis)
        elseif matern_order ≈ 1.5
            diagSPD_Matern32(alpha, rho, boundary, n_basis)
        elseif matern_order ≈ 2.5
            diagSPD_Matern52(alpha, rho, boundary, n_basis)
        else
            error("Unsupported Matérn order: $matern_order. Use 0.5, 1.5, or 2.5")
        end
    elseif kernel == periodic
        diagSPD_Periodic(alpha, rho, n_basis)
    else
        error("Unsupported GP kernel: $kernel")
    end
end

# ── Day-of-week effect ───────────────────────────────────────────────────

"""
    apply_day_of_week(expected, effect, start_day, n)

Scale expected values by day-of-week effects. AD-safe (no mutation).
"""
function apply_day_of_week(
        expected::AbstractVector,
        effect::AbstractVector,
        start_day::Int,
        n::Int
    )
    return expected .* effect[mod1.(start_day .+ (0:(n - 1)), 7)]
end

# ══════════════════════════════════════════════════════════════════════════
# Turing models
# ══════════════════════════════════════════════════════════════════════════

"""
    infections_model(data, gt_pmf, delay_pmf, ...)

The core Turing model for EpiNow2's `estimate_infections`.

Generative process:
1. Sample Rt trajectory (GP / random walk / fixed)
2. Generate infections via renewal equation
3. Convolve with reporting delay
4. Apply day-of-week effects
5. Observe with NegBin/Poisson likelihood
"""
@model function infections_model(
        cases::AbstractVector{Int},
        gt_pmf::AbstractVector{Float64},
        delay_pmf::AbstractVector{Float64},
        n_times::Int,
        n_forecast::Int,
        seeding_time::Int,
        initial_infections_guess::Float64,
        # HSGP basis (precomputed)
        hsgp_basis_matrix::Union{Matrix{Float64}, Nothing},
        # Model structure flags
        use_rt::Bool,
        use_gp::Bool,
        gp_n_basis::Int,
        gp_boundary::Float64,
        gp_kernel::GPKernel,
        gp_matern_order::Float64,
        gp_on::GPTarget,
        n_noise_terms::Int,
        use_week_effect::Bool,
        week_length::Int,
        start_day::Int,
        obs_family::ObsFamily,
        use_obs_scale::Bool,
        # Accumulation
        accumulate::AbstractVector{Bool},
        # Population adjustment
        pop::Float64,
        pop_prior::Union{Distribution, Nothing},
        pop_period::PopPeriod,
        pop_floor::Float64,
        pop_start::Int,
        # Priors (passed from options)
        rt_prior::Distribution,
        gp_alpha_prior::Distribution,
        gp_ls_prior::Distribution,
        obs_dispersion_prior::Distribution,
        obs_scale_prior::Union{Distribution, Nothing},
        # Uncertain delay distributions (empty = use fixed gt_pmf/delay_pmf)
        gt_uncertain::Tuple,
        delay_uncertain::Tuple,
        # Truncation adjustment
        trunc_rev_cmf::Union{AbstractVector{Float64}, Nothing},
        trunc_uncertain::Union{UncertainDistribution, Nothing},
        # Likelihood weight (power-likelihood tempering)
        obs_weight::Float64,
        # Breakpoints (0 = no breakpoints, otherwise index array)
        bp_n::Int,
        bps::AbstractVector{Int},
        # Back-calculation
        shifted_cases::Union{AbstractVector{Float64}, Nothing},
        backcalc_prior::BackcalcPrior,
        backcalc_rt_half_window::Int,
        # Fixed components convolved with the sampled uncertain ones
        gt_fixed_pmf::AbstractVector{Float64},
        delay_fixed_pmf::AbstractVector{Float64},
        trunc_fixed_pmf::AbstractVector{Float64},
        # Prior weights: the number of observed time points when
        # `weight_prior` is set, as in R, otherwise 1
        gt_prior_weight::Float64,
        delay_prior_weight::Float64,
        trunc_prior_weight::Float64,
        # Maps from the GP coefficients and breakpoint effects to log Rt
        rt_design::NamedTuple
    )
    total_times = n_times + n_forecast

    # ── Uncertain delay parameters ────────────────────────────────────
    # When delay distributions have uncertain parameters, sample them and
    # recompute the PMF, convolved with any fixed components. Each delay's
    # prior is weighted by `*_prior_weight`, as R's `weight_prior` does.
    if !isempty(gt_uncertain)
        gt_params ~ _joint_prior(gt_uncertain)
        if gt_prior_weight != 1
            Turing.@addlogprob! (gt_prior_weight - 1) *
                logpdf(_joint_prior(gt_uncertain), gt_params)
        end
        gt_pmf = _uncertain_pmf(
            gt_uncertain, gt_params, gt_fixed_pmf, _drop_zero_delay
        )
    end

    if !isempty(delay_uncertain)
        delay_params ~ _joint_prior(delay_uncertain)
        if delay_prior_weight != 1
            Turing.@addlogprob! (delay_prior_weight - 1) *
                logpdf(_joint_prior(delay_uncertain), delay_params)
        end
        delay_pmf = _uncertain_pmf(
            delay_uncertain, delay_params, delay_fixed_pmf
        )
    end

    if use_rt
        # ── Rt ───────────────────────────────────────────────────────
        # The sampled intercept is the mean of log Rt over the observed
        # window, which keeps it from trading off against the GP and
        # breakpoint paths. The user's Rt prior applies to the derived
        # initial Rt, R[1], below.
        R_mean ~ Turing.FlatPos(0.0)

        gp_term = nothing
        if use_gp
            gp_alpha ~ truncated(gp_alpha_prior; lower = 0.0)
            gp_rho ~ truncated(gp_ls_prior; lower = 0.0)
            rescaled_rho = 2.0 * gp_rho / max(n_noise_terms - 1, 1)
            # Periodic kernel uses 2*n_basis terms (cos + sin components)
            n_gp_terms = gp_kernel == periodic ? 2 * gp_n_basis : gp_n_basis
            gp_z ~ filldist(Normal(0.0, 1.0), n_gp_terms)
            spd_weights = hsgp_coefficients(
                gp_n_basis, gp_boundary,
                gp_alpha, rescaled_rho, gp_kernel, gp_matern_order
            )
            gp_term = (rt_design.gp, spd_weights .* gp_z)
        end

        bp_term = nothing
        if bp_n > 0
            bp_sd ~ truncated(Normal(0.0, 0.1); lower = 0.0)
            bp_effects ~ filldist(Normal(0.0, bp_sd), bp_n)
            bp_term = (rt_design.bp, bp_effects)
        end

        # log Rt is linear in the GP coefficients and breakpoint effects;
        # the design matrices centre the paths so that the mean of log Rt
        # over the observed window is log(R_mean).
        log_R = fill(log(R_mean), total_times) .+ _term_values(gp_term) .+
            _term_values(bp_term)

        # Prior on R[1]. The sampler moves on R_mean, whose positivity
        # transform already contributes log(R_mean), so the Jacobian of the
        # map to R[1] is log(R[1]) - log(R_mean).
        Turing.@addlogprob! logpdf(rt_prior, exp(log_R[1])) +
            log_R[1] - log(R_mean)

        # ── Initial conditions (seeding) ─────────────────────────────
        log_initial_infections ~ Normal(initial_infections_guess, 2.0)
        r = R_to_growth(exp(log_R[1]), gt_pmf)
        if use_obs_scale
            frac_observed ~ obs_scale_prior
        end
        log_seed_scale = use_obs_scale ?
            log_initial_infections - log(frac_observed) :
            log_initial_infections
        initial_infections = [
            exp(log_seed_scale + r * (s - 1 - seeding_time))
                for s in 1:seeding_time
        ]

        R = exp.(log_R)

        # ── Generate infections (renewal equation) ───────────────────
        # Sample population if uncertain
        if !isnothing(pop_prior)
            pop ~ pop_prior
        end

        if pop > 0
            # Depletion starts after `pop_start` days for `pop_forecast`.
            free_days = pop_period == pop_all ? 0 : clamp(pop_start, 0, total_times)
            run = _depleted_renewal(
                gt_pmf, R, initial_infections, pop, pop_floor, free_days
            )
            run_infections = run.y
            all_infections = vcat(initial_infections, run_infections)
            # The depletion-adjusted Rt is the ratio of new infections to
            # infectiousness, floored to avoid 0 / 0.
            R_adjusted = run_infections ./ (1.0e-5 .+ run.pressure)
        else
            all_infections = vcat(
                initial_infections,
                Recurrence(gt_pmf)(R; history = initial_infections)
            )
            R_adjusted = R
        end

        # Extract post-seeding infections
        infections = all_infections[(seeding_time + 1):end]
    else
        # ── Back-calculation (deconvolution without Rt) ──────────────
        # GP noise applied to shifted cases to recover infections
        if use_gp
            gp_alpha ~ truncated(gp_alpha_prior; lower = 0.0)
            gp_rho ~ truncated(gp_ls_prior; lower = 0.0)
            rescaled_rho = 2.0 * gp_rho / max(n_noise_terms - 1, 1)
            n_gp_terms = gp_kernel == periodic ? 2 * gp_n_basis : gp_n_basis
            gp_z ~ filldist(Normal(0.0, 1.0), n_gp_terms)
            spd_weights = hsgp_coefficients(
                gp_n_basis, gp_boundary,
                gp_alpha, rescaled_rho, gp_kernel, gp_matern_order
            )
            noise = hsgp_basis_matrix * (spd_weights .* gp_z)
        else
            noise = zeros(seeding_time + total_times)
        end

        exp_noise = exp.(noise)

        all_infections = if backcalc_prior == bc_infections
            1.0e-5 .+ shifted_cases .* exp_noise
        elseif backcalc_prior == bc_none
            1.0e-5 .+ exp_noise
        elseif backcalc_prior == bc_growth_rate
            first_infections = 1.0e-5 + shifted_cases[1] * exp_noise[1]
            vcat(
                first_infections,
                first_infections .* cumprod(exp_noise[2:end])
            )
        else
            error("Unknown backcalc prior: $backcalc_prior")
        end
        infections = all_infections[(seeding_time + 1):end]

        # Infectiousness at lag 1 onwards, so a lag-0 weight of zero.
        pressure = Convolution(vcat(0.0, gt_pmf))(all_infections)
        raw_R = all_infections[(seeding_time + 1):end] ./
            (1.0e-5 .+ pressure[(seeding_time + 1):end])
        days = 1:total_times
        R = window_sums(
            raw_R,
            max.(1, days .- backcalc_rt_half_window),
            min.(total_times, days .+ backcalc_rt_half_window)
        ) ./ (
            min.(total_times, days .+ backcalc_rt_half_window) .-
                max.(1, days .- backcalc_rt_half_window) .+ 1
        )
        log_R = log.(R)
        # No depletion adjustment in the back-calculation branch.
        R_adjusted = R
    end

    # ── Map to expected reports ──────────────────────────────────────
    # Convolve all infections, seeding period included, and keep the reports
    # after it.
    expected_reports = Convolution(delay_pmf)(all_infections)[(seeding_time + 1):end]

    # ── Day-of-week effect ───────────────────────────────────────────
    if use_week_effect
        week_effect ~ Dirichlet(fill(1.0, week_length))
        scaled_effect = week_effect .* week_length
        expected_reports = apply_day_of_week(
            expected_reports, scaled_effect, start_day, total_times
        )
    end

    # ── Observation scale (fraction reported) ────────────────────────
    if use_obs_scale
        if !use_rt
            frac_observed ~ obs_scale_prior
        end
        expected_reports = expected_reports .* frac_observed
    end

    # ── Truncation adjustment ─────────────────────────────────────
    if !isnothing(trunc_uncertain)
        trunc_params ~ _param_prior(trunc_uncertain)
        if trunc_prior_weight != 1
            Turing.@addlogprob! (trunc_prior_weight - 1) *
                _prior_logpdf(trunc_uncertain, trunc_params)
        end
        trunc_rev_cmf = _uncertain_pmf(
            (trunc_uncertain,), trunc_params, trunc_fixed_pmf,
            reverse ∘ cumsum
        )
    end

    # As in R, truncation only enters the likelihood: the reports returned
    # stay untruncated, and only observed days are truncated.
    obs_reports = expected_reports
    if !isnothing(trunc_rev_cmf)
        # The last observed days are scaled by the reversed CMF, other days by one.
        n_scaled = min(n_times, length(trunc_rev_cmf))
        scale = vcat(
            ones(n_times - n_scaled),
            trunc_rev_cmf[(end - n_scaled + 1):end],
            ones(length(expected_reports) - n_times)
        )
        obs_reports = expected_reports .* scale
    end

    # ── Accumulation (e.g., weekly reporting) ────────────────────────
    if any(accumulate)
        # Extend accumulate pattern to cover the forecast period
        accum_full = if length(accumulate) < total_times
            vcat(accumulate, fill(false, total_times - length(accumulate)))
        else
            accumulate[1:total_times]
        end
        expected_reports = _apply_accumulation(
            expected_reports, accum_full, total_times
        )
        obs_reports = _apply_accumulation(obs_reports, accum_full, total_times)
    end

    # ── Likelihood ───────────────────────────────────────────────────
    if obs_family == negbin
        reporting_overdispersion ~ truncated(
            obs_dispersion_prior; lower = 0.0
        )
        φ = 1.0 / reporting_overdispersion^2
        Turing.@addlogprob! obs_weight *
            _negbin2_loglik(cases, obs_reports, φ)
    else  # poisson
        Turing.@addlogprob! obs_weight * _poisson_loglik(cases, obs_reports)
    end

    # ── Return generated quantities ──────────────────────────────────
    # `R` is the depletion-adjusted (effective) reproduction number when
    # `pop > 0`; `R_unadjusted` is the transmission Rt assuming a fully
    # susceptible population (mirrors EpiNow2 R v1.8 split). When pop is
    # off, both are identical.
    return (
        infections = infections,
        reports = expected_reports,
        R = R_adjusted,
        R_unadjusted = R,
        log_R = log_R,
    )
end

"""
    NegativeBinomial2(μ, φ)

Negative binomial parameterised by mean `μ` and precision `φ`.
Var = μ + μ²/φ. Equivalent to Stan's neg_binomial_2.
Only for use with non-AD-tracked arguments (e.g. for sampling).
"""
function NegativeBinomial2(μ, φ)
    p = φ / (μ + φ)
    r = φ
    return NegativeBinomial(r, p)
end

"""
    _negbin2_logpmf(y, μ, φ)

Log-PMF of NegativeBinomial2(μ, φ) at y. AD-compatible: avoids
constructing a NegativeBinomial distribution with tracked parameters.
Uses the standard formula: log p(y|μ,φ) = logΓ(y+φ) - logΓ(φ) - logΓ(y+1)
    + φ log(φ/(μ+φ)) + y log(μ/(μ+φ))
"""
function _negbin2_logpmf(y::Int, μ, φ)
    # log1p keeps the derivatives finite at very large means, where
    # reverse-mode AD of `log(φ / (μ + φ))` underflows to zero.
    return loggamma(y + φ) - loggamma(φ) - _log_factorial(y) -
        φ * log1p(μ / φ) - y * log1p(φ / μ)
end

# Unlike `logpdf(Poisson(μ), y)`, a NaN mean gives a NaN log density, which
# the sampler rejects, rather than an error.
_poisson_logpmf(y::Int, μ) = y * log(μ) - μ - _log_factorial(y)

const _LOG_FACTORIALS = [loggamma(k + 1.0) for k in 0:10_000]
_log_factorial(y::Int) =
    y < length(_LOG_FACTORIALS) ? _LOG_FACTORIALS[y + 1] : loggamma(y + 1.0)
# The count is data, so reverse mode need not trace the table lookup.
Mooncake.@zero_adjoint Mooncake.DefaultCtx Tuple{typeof(_log_factorial), Int}

# Mean of each observation, floored at 1e-6, for the first `length(cases)`
# reports.
_floored_means(cases, reports) = max.(reports[1:length(cases)], 1.0e-6)

"""
    _negbin2_loglik(cases, reports, φ)

Sum of `_negbin2_logpmf` over the observations, with the mean floored at 1e-6.
"""
_negbin2_loglik(cases::AbstractVector{Int}, reports::AbstractVector, φ) =
    sum(
    _negbin2_logpmf(y, μ, φ) for
        (y, μ) in zip(cases, _floored_means(cases, reports))
)

"""
    _poisson_loglik(cases, reports)

Sum of `_poisson_logpmf` over the observations, with the mean floored at 1e-6.
"""
_poisson_loglik(cases::AbstractVector{Int}, reports::AbstractVector) =
    sum(
    _poisson_logpmf(y, μ) for
        (y, μ) in zip(cases, _floored_means(cases, reports))
)

# ── Observation scaling ──────────────────────────────────────────────────

# ── Linear predictor of log Rt ──────────────────────────────────────────

# Each term of log Rt is `nothing` or a (design matrix, coefficients) pair.
_term_values(::Nothing) = 0.0
_term_values((A, c)) = A * c

# Design matrices of the GP and breakpoint terms of log Rt over
# `total_times` days. A non-stationary GP enters as the cumulative sum of
# daily increments from 0; GP paths shorter than `total_times` hold their
# last value. Both paths except the stationary GP are centred over the
# first `n_observed` days.
function _rt_design(
        basis_matrix, stationary::Bool, total_times::Int, n_observed::Int,
        bp_n::Int, bps
    )
    centre(M) = M .- mean(M[1:n_observed, :]; dims = 1)
    gp = if isnothing(basis_matrix)
        nothing
    else
        raw = stationary ? basis_matrix :
            vcat(zeros(1, size(basis_matrix, 2)), cumsum(basis_matrix; dims = 1))
        held = raw[min.(1:total_times, size(raw, 1)), :]
        stationary ? held : centre(held)
    end
    bp = if bp_n > 0
        levels = vcat(zeros(1, bp_n), [Float64(j < i) for i in 1:bp_n, j in 0:(bp_n - 1)])
        centre(levels[bps, :])
    else
        nothing
    end
    return (; gp, bp)
end

# ── Secondary observation recursion ──────────────────────────────────────

"""
    calculate_secondary(scaled_primary, conv_primary, cumulative, historic,
                        primary_hist_additive, current, primary_current_additive;
                        eps=1e-6)

Combine a scaled primary series and its delay-convolution into an expected
secondary series, following EpiNow2 R's `calculate_secondary` logic. The
boolean flags come from [`secondary_opts`](@ref):

- `cumulative`     — carry the previous value forward (stock, e.g. prevalence)
- `historic`       — add (`primary_hist_additive`) or subtract the convolved history
- `current`        — add (`primary_current_additive`) or subtract the current primary

For `incidence` (a flow) this returns `conv_primary`; for `prevalence` (a
stock) it returns the running balance `prev − outflow + inflow`, i.e.
occupancy. Both are floored at `eps` by `Transform(max, eps)`, so the stock
never goes negative.
"""
function calculate_secondary(
        scaled_primary::AbstractVector,
        conv_primary::AbstractVector,
        cumulative::Bool,
        historic::Bool,
        primary_hist_additive::Bool,
        current::Bool,
        primary_current_additive::Bool;
        eps::Real = 1.0e-6
    )
    sign(additive) = additive ? 1 : -1
    hist_delta = (historic ? sign(primary_hist_additive) : 0) .* conv_primary
    current_delta = (current ? sign(primary_current_additive) : 0) .*
        scaled_primary
    # a stock carries its previous value (kernel 1), a flow does not (kernel 0).
    # Each term is followed by its own floor, as in R.
    stock = Recurrence(
        [Float64(cumulative)];
        modifiers = (
            Transform(+, TimeVarying(hist_delta)), Transform(max, eps),
            Transform(+, TimeVarying(current_delta)), Transform(max, eps),
        )
    )
    return stock(;
        history = [0.0], add = eps, stop = length(scaled_primary)
    )
end

# ── Secondary observations model ─────────────────────────────────────────

@model function secondary_model(
        primary::AbstractVector{Int},
        secondary::AbstractVector{Int},
        delay_uncertain::Tuple,
        delay_fixed_pmf::AbstractVector{Float64},
        delay_prior_weight::Float64,
        n_obs::Int,
        burn_in::Int,
        obs_family::ObsFamily,
        # Secondary model structure flags
        cumulative::Bool,
        historic::Bool,
        primary_hist_additive::Bool,
        current::Bool,
        primary_current_additive::Bool,
        # Day-of-week
        use_week_effect::Bool,
        week_length::Int,
        start_day::Int,
        # Frac prior
        frac_prior::Distribution
    )
    frac ~ frac_prior
    n_total = length(primary)

    delay_pmf = delay_fixed_pmf
    if !isempty(delay_uncertain)
        delay_params ~ _joint_prior(delay_uncertain)
        if delay_prior_weight != 1
            Turing.@addlogprob! (delay_prior_weight - 1) *
                logpdf(_joint_prior(delay_uncertain), delay_params)
        end
        delay_pmf = _uncertain_pmf(delay_uncertain, delay_params, delay_fixed_pmf)
    end
    scaled_primary = frac .* Float64.(primary)
    conv_primary = Convolution(delay_pmf)(scaled_primary)

    # Calculate secondary using the shared calculate_secondary recursion
    expected = calculate_secondary(
        scaled_primary, conv_primary,
        cumulative, historic, primary_hist_additive,
        current, primary_current_additive
    )

    # Day-of-week effects
    if use_week_effect
        week_effect ~ Dirichlet(fill(1.0, week_length))
        scaled_effect = week_effect .* week_length
        expected = apply_day_of_week(
            expected, scaled_effect, start_day, n_total
        )
    end

    if obs_family == negbin
        overdispersion ~ truncated(Normal(0.0, 0.25); lower = 0.0)
        φ = 1.0 / overdispersion^2
        Turing.@addlogprob! _negbin2_loglik(
            secondary[1:n_obs], expected[(burn_in + 1):end], φ
        )
    else
        for t in 1:n_obs
            μ = max(expected[burn_in + t], 1.0e-6)
            secondary[t] ~ Poisson(μ)
        end
    end

    return (expected = expected,)
end

# ── Truncation estimation model ──────────────────────────────────────────

# Share of each of the last `n` days' reports made by the end of the series:
# the transposed delay convolution of ones, which is `sum(pmf)` beyond the
# PMF's length.
_reported_share(pmf, n) = Convolution(pmf)'(ones(n))

"""
    truncation_model(obs, obs_dist, trunc, trunc_fixed_pmf, family,
                     dispersion_prior, noise_prior, likelihood, prior_weight)

Turing model for `estimate_truncation()`, following R's
`estimate_truncation.stan`. The most complete (last) snapshot is
reconstructed without truncation, truncation is re-applied to map it onto
each earlier snapshot, and the earlier snapshots are observed with negative
binomial or Poisson noise around that, plus an additive `sigma`.

`trunc` is the uncertain truncation distribution, or `nothing` when the
truncation PMF `trunc_fixed_pmf` (from delay 0) is fixed.
"""
@model function truncation_model(
        obs::Matrix{Float64},
        obs_dist::Vector{Int},
        trunc::Union{UncertainDistribution, Nothing},
        trunc_fixed_pmf::AbstractVector{Float64},
        family::ObsFamily,
        dispersion_prior::Distribution,
        noise_prior::Distribution,
        likelihood::Bool,
        prior_weight::Float64
    )
    n_times, obs_sets = size(obs)

    trunc_pmf = if isnothing(trunc)
        trunc_fixed_pmf
    else
        trunc_params ~ _param_prior(trunc)
        if prior_weight != 1
            Turing.@addlogprob! (prior_weight - 1) *
                _prior_logpdf(trunc, trunc_params)
        end
        _uncertain_pmf((trunc,), trunc_params, trunc_fixed_pmf)
    end
    max_trunc = length(trunc_pmf) - 1

    if family == negbin
        reporting_overdispersion ~ truncated(dispersion_prior; lower = 0.0)
        φ = 1.0 / reporting_overdispersion^2
    end
    sigma ~ truncated(noise_prior; lower = 0.0)

    # Reconstruct the most complete (last) snapshot without truncation, then
    # re-apply truncation to map it back onto each earlier snapshot.
    last_obs = obs[:, obs_sets] ./ _reported_share(trunc_pmf, n_times)

    if likelihood
        for i in 1:(obs_sets - 1)
            end_t = n_times - obs_dist[i]
            days = max(1, end_t - max_trunc):end_t
            expected = last_obs[days] .* _reported_share(trunc_pmf, length(days)) .+ sigma
            for (j, idx) in enumerate(days)
                μ = max(expected[j], 1.0e-6)
                y = round(Int, obs[idx, i])
                Turing.@addlogprob! family == negbin ?
                    _negbin2_logpmf(y, μ, φ) : _poisson_logpmf(y, μ)
            end
        end
    end

    return (
        trunc_params = isnothing(trunc) ? Float64[] : trunc_params,
        trunc_pmf = trunc_pmf,
    )
end

# ── Model assembly (options → Turing model) ──────────────────────────────

"""
    _shifted_cases(confirm, shift, window, horizon)

Reported cases moved earlier by `shift` days, smoothed over `window` days and
extended by a log-linear fit, following R's `create_shifted_cases()`. Returns values
for the `shift` seeding days, the observations and `horizon` forecast days.
"""
function _shifted_cases(confirm, shift::Int, window::Int, horizon::Int)
    x = vcat(
        zeros(window + shift), Float64.(confirm), fill(NaN, horizon)
    )
    n = length(x)
    moved = vcat(x[(shift + 1):end], fill(NaN, shift))
    known = .!isnan.(moved)
    ahead = window ÷ 2
    stops = (1:n) .+ ahead
    starts = stops .- window .+ 1
    # Mean of the known values in each window (NaN where there are none)
    smoothed = window_sums(replace(moved, NaN => 0.0), starts, stops) ./
        window_sums(Float64.(known), starts, stops)
    present = findall(!isnan, smoothed)
    final = present[max(1, length(present) - window):end]
    t = 1:length(final)
    y = log.(smoothed[final] .+ 1)
    slope = sum((t .- Statistics.mean(t)) .* (y .- Statistics.mean(y))) /
        sum((t .- Statistics.mean(t)) .^ 2)
    intercept = Statistics.mean(y) - slope * Statistics.mean(t)
    for (k, i) in enumerate(first(final):n)
        smoothed[i] = exp(intercept + slope * k) - 1
    end
    result = ceil.(smoothed)[(window + 1):end]
    any(isnan, result) && throw(
        ArgumentError(
            "Some values are missing after prior smoothing; increase " *
                "`prior_window` in `backcalc_opts()`"
        )
    )
    return result
end

"""
    assemble_model(data, gt, delays, truncation, rt, backcalc, gp, obs,
                   forecast)

Translate EpiNow2 options into a configured Turing model with all
structural choices baked in.
"""
function assemble_model(
        data::EpiData;
        generation_time::GTOpts,
        delays::DelayOpts,
        truncation::TruncOpts,
        rt::RtOpts,
        backcalc::BackcalcOpts,
        gp::Union{GPOpts, Nothing},
        obs::ObsOpts,
        forecast::ForecastOpts
    )
    n_times = length(data)
    n_forecast = forecast.horizon
    total_times = n_times + n_forecast

    # Extract uncertain distribution components
    gt_uncertain = _extract_uncertain(generation_time.dist)
    delay_uncertain = _extract_uncertain(delays.dist)

    # Fixed components are discretised now. With uncertain components the
    # PMFs below are placeholders at the prior means; the model recomputes
    # them from the sampled parameters, convolved with the fixed part.
    # The generation time PMF drops P(GT = 0) because gt_pmf[s] weights
    # infections[t - s] in the renewal equation.
    gt_fixed_pmf = _fixed_pmf(generation_time.dist)
    delay_fixed_pmf = _fixed_pmf(delays.dist)
    gt_pmf = _drop_zero_delay(
        _uncertain_pmf(
            gt_uncertain, _prior_means.(gt_uncertain), gt_fixed_pmf
        )
    )
    delay_pmf = _uncertain_pmf(
        delay_uncertain, _prior_means.(delay_uncertain), delay_fixed_pmf
    )

    # Truncation: fixed, uncertain, or none. Uncertain parts are sampled in
    # the model and convolved with the fixed parts, as for the delays.
    trunc_uncertain_parts = _extract_uncertain(truncation.dist)
    length(trunc_uncertain_parts) <= 1 || throw(
        ArgumentError("Only one uncertain truncation distribution is supported")
    )
    trunc_uncertain = isempty(trunc_uncertain_parts) ? nothing :
        only(trunc_uncertain_parts)
    trunc_fixed_pmf = _fixed_pmf(truncation.dist)
    trunc_rev_cmf = if trunc_uncertain !== nothing
        nothing  # model will compute from sampled params
    elseif truncation.dist isa Dirac && truncation.dist.value == 0.0
        nothing  # no truncation
    else
        trunc_pmf = discretise(truncation.dist).pmf
        reverse(cumsum(trunc_pmf))
    end

    # Seeding time as R's `get_seeding_time()`: the rounded sum of the delay
    # means, but at least 1 and, when Rt is estimated, at least the maximum
    # generation time (the length of `gt_pmf`, which starts at a delay of 1).
    seeding_time = max(
        round(Int, _delay_mean(delays.dist)),
        rt.use_rt ? length(gt_pmf) : 1
    )

    # GP configuration
    # `gp = nothing` switches the Gaussian process off; a random walk on
    # its own then needs `gp = nothing` as in R.
    use_gp = gp !== nothing
    gp = something(gp, gp_opts())
    stationary = rt.gp_on == gp_R0
    future_fixed = rt.use_rt && rt.future in (latest, estimate)
    # Offset of the last estimated Rt from the end of the data, as `from` in
    # R's `create_future_rt()`: 0 for `latest`, minus the hold-back for
    # `estimate`.
    fixed_offset = rt.future == estimate ?
        -something(rt.fixed_from, seeding_time) : 0
    # Number of GP noise terms (matches Stan's setup_noise)
    noise_terms = if !use_gp
        0
    elseif !rt.use_rt
        # Back-calculation: the GP covers the seeding period as well
        seeding_time + total_times
    else
        nt = stationary ? total_times : total_times - 1
        future_fixed ? nt - n_forecast + fixed_offset : nt
    end
    gp_boundary, gp_n_basis = use_gp ? gp_basis_settings(gp, noise_terms) :
        (1.5, 0)

    # Precompute HSGP basis on noise_terms dimensions
    # Periodic kernel uses cos/sin basis (2*n_basis columns)
    basis_matrix = if !use_gp
        nothing
    elseif gp.kernel == periodic
        hsgp_periodic_basis(gp_n_basis, gp.w0, noise_terms)
    else
        hsgp_basis(gp_n_basis, gp_boundary, noise_terms)
    end

    # Day of week
    start_day = Dates.dayofweek(data.date[1])

    # Observation scale
    use_obs_scale = obs.scale isa Distribution
    obs_scale_prior = use_obs_scale ? obs.scale : nothing

    shifted_cases = if rt.use_rt
        nothing
    else
        _shifted_cases(
            data.confirm, seeding_time, backcalc.prior_window, n_forecast
        ) ./ (use_obs_scale ? Statistics.mean(obs.scale) : 1.0)
    end

    # Breakpoints: bps[t] indexes the breakpoint levels
    # [0; cumsum(bp_effects)] for t = 1:total_times. A random walk is a
    # breakpoint every `rw` days, as in R's `create_rt_data()`.
    bps = if rt.use_rt && rt.rw > 0
        steps = [div(t, rt.rw) for t in 1:total_times]
        if rt.future != project
            max_bps = total_times - n_forecast + fixed_offset
            if max_bps < total_times
                steps[(max_bps + 1):end] .= steps[max_bps]
            end
        end
        steps
    else
        bp_cumsum = cumsum(data.breakpoints)
        vcat(bp_cumsum, fill(bp_cumsum[end], n_forecast))
    end
    bp_n = maximum(bps)
    bps = bps .+ 1

    # Empirical prior on initial infections: log(mean(first 7 cases))
    # Matches Stan's initial_infections_guess
    n_early = min(7, n_times)
    initial_infections_guess = max(
        0.0,
        log(Statistics.mean(data.confirm[1:n_early]) + 1.0e-6)
    )

    model = infections_model(
        data.confirm,
        gt_pmf,
        delay_pmf,
        n_times,
        n_forecast,
        seeding_time,
        initial_infections_guess,
        basis_matrix,
        rt.use_rt,
        use_gp,
        gp_n_basis,
        gp_boundary,
        gp.kernel,
        gp.matern_order,
        rt.gp_on,
        noise_terms,
        obs.week_effect,
        obs.week_length,
        start_day,
        obs.family,
        use_obs_scale,
        data.accumulate,
        rt.pop isa Distribution ? 0.0 : Float64(rt.pop),
        rt.pop isa Distribution ? rt.pop : nothing,
        rt.pop_period,
        rt.pop_floor,
        # Depletion for `pop_forecast` starts where Rt stops being
        # estimated, as R's `ot - ht`.
        n_times + fixed_offset,  # pop_start
        # Priors
        _positive_prior(rt.prior),
        gp.alpha,
        gp.ls,
        obs.dispersion,
        obs_scale_prior,
        Tuple(gt_uncertain),
        Tuple(delay_uncertain),
        trunc_rev_cmf,
        trunc_uncertain,
        obs.likelihood ? obs.weight : 0.0,
        bp_n,
        bps,
        shifted_cases,
        backcalc.prior,
        div(backcalc.rt_window - 1, 2),
        gt_fixed_pmf,
        delay_fixed_pmf,
        trunc_fixed_pmf,
        generation_time.weight_prior ? Float64(n_times) : 1.0,
        delays.weight_prior ? Float64(n_times) : 1.0,
        truncation.weight_prior ? Float64(n_times) : 1.0,
        _rt_design(
            rt.use_rt ? basis_matrix : nothing, stationary, total_times,
            n_times, bp_n, bps
        )
    )

    metadata = ModelMetadata(
        data.date, seeding_time, n_forecast,
        gt_pmf, delay_pmf, rt, obs,
        use_gp ? gp_ls_range(gp, noise_terms, gp_boundary, gp_n_basis) :
            nothing,
        gp_half_range(noise_terms)
    )

    return (model = model, metadata = metadata)
end

"""
    check_gp_lengthscale(rho, metadata)

Warn when the posterior median GP lengthscale `rho` falls outside the range
the Hilbert space approximation represents accurately, as R's
`check_gp_lengthscale()` does.
"""
function check_gp_lengthscale(rho::AbstractVector, metadata)
    range = metadata.gp_ls_range
    isnothing(range) && return nothing
    ls_median = median(rho)
    if ls_median + 0.01 * metadata.gp_half_range < range[1]
        @warn "The posterior median GP lengthscale " *
            "($(round(ls_median; sigdigits = 3)) days) is shorter than the " *
            "$(round(range[1]; sigdigits = 3)) days the approximate GP can " *
            "represent accurately. Increase `basis_prop` in `gp_opts()`, or " *
            "use a lengthscale prior with more weight on shorter lengthscales."
    end
    if ls_median > range[2]
        @warn "The posterior median GP lengthscale " *
            "($(round(ls_median; sigdigits = 3)) days) is longer than the " *
            "$(round(range[2]; sigdigits = 3)) days the approximate GP " *
            "boundary supports. Increase `boundary_scale` in `gp_opts()`, " *
            "or use a lengthscale prior with more weight on longer " *
            "lengthscales."
    end
    return range
end

"""
    ModelMetadata

Bookkeeping for mapping posterior samples back to dated epidemiological
quantities.
"""
struct ModelMetadata
    dates::Vector{Date}
    seeding_time::Int
    horizon::Int
    gt_pmf::Vector{Float64}
    delay_pmf::Vector{Float64}
    rt_opts::RtOpts
    obs_opts::ObsOpts
    # Lengthscale range the GP approximation represents accurately, and the
    # half-range of its time points; `nothing` without a GP.
    gp_ls_range::Union{Nothing, Tuple{Float64, Float64}}
    gp_half_range::Float64
end

# ── Helpers ──────────────────────────────────────────────────────────────

# R truncates the Rt prior to positive values (`T[0, ]`); a lognormal or
# gamma prior is already positive.
_positive_prior(d::Distribution) = minimum(d) < 0 ? truncated(d; lower = 0.0) : d

"""
    _drop_zero_delay(pmf)

Drop the P(delay=0) element from a PMF and renormalise.
"""
function _drop_zero_delay(pmf::AbstractVector)
    stripped = pmf[2:end]
    return stripped ./ sum(stripped)
end

"""
    R_to_growth(R, gt_pmf)

Convert a reproduction number to an exponential growth rate by solving
`M(-r) = 1 / R`, where `M` is the moment generating function of the
generation time. The inverse of [`growth_to_R`](@ref).

# Arguments
- `R`: the reproduction number.
- `gt_pmf`: generation time probability mass function, with `gt_pmf[i]` the
  probability of a generation time of `i` days.

# Examples

```julia
using EpiNow2
R_to_growth(1.5, [0.2, 0.5, 0.3])
```
"""
R_to_growth(R, gt_pmf) = growth(Recurrence(gt_pmf), R).rate

# Joint prior of an uncertain distribution's parameters. A tuple of priors
# keeps their types concrete, so Bijectors builds the transform with a
# specialised method; a vector of mixed prior types costs about a fifth of
# the log density.
_param_prior(ud::UncertainDistribution) = _joint_prior((ud,))

# The priors of several uncertain distributions as one product, parameters
# in order. The priors stay in tuples so that their types are known to the
# compiler, which reverse-mode AD relies on.
_joint_prior(uncertain::Tuple) = Distributions.ProductDistribution(
    _all_priors(uncertain)
)
_all_priors(::Tuple{}) = ()
function _all_priors(uncertain::Tuple)
    return (first(uncertain).param_priors..., _all_priors(Base.tail(uncertain))...)
end

# Log density of an uncertain distribution's parameter priors.
_prior_logpdf(ud::UncertainDistribution, θ) =
    sum(logpdf(p, θ[i]) for (i, p) in enumerate(ud.param_priors))

_prior_means(ud::UncertainDistribution) = [mean(p) for p in ud.param_priors]

# PMF (from delay 0) of the fixed components of a delay specification.
_fixed_pmf(d::UncertainDistribution) = [1.0]
function _fixed_pmf(d::CompositeDelay)
    fixed = [c for c in d.components if !(c isa UncertainDistribution)]
    isempty(fixed) && return [1.0]
    return discretise(CompositeDelay(fixed)).pmf
end
_fixed_pmf(d) = discretise(d).pmf

# PMF (from delay 0) of uncertain components at parameters `θs`,
# convolved with the PMF of the fixed components and passed through `post`.
function _uncertain_pmf(uncertain, θs, fixed_pmf, post = identity)
    return _uncertain_pmf(Tuple(uncertain), Tuple(θs), fixed_pmf, post)
end
function _uncertain_pmf(uncertain::Tuple, θs::Tuple, fixed_pmf, post)
    θ = isempty(θs) ? Float64[] : reduce(vcat, θs)
    pmf_at(x) = post(_composite_pmf(uncertain, _split_like(x, θs), fixed_pmf))
    θ isa AbstractVector{<:ForwardDiff.Dual} || return pmf_at(θ)
    return _pmf_chain_rule(pmf_at, θ, uncertain, fixed_pmf, post)
end

# The same for the parameters of all the uncertain distributions in one
# vector, as they are sampled.
function _uncertain_pmf(
        uncertain::Tuple, θ::AbstractVector, fixed_pmf, post = identity
    )
    pmf_at(x) = post(_composite_pmf(uncertain, _split_params(x, uncertain), fixed_pmf))
    θ isa AbstractVector{<:ForwardDiff.Dual} || return pmf_at(θ)
    return _pmf_chain_rule(pmf_at, θ, uncertain, fixed_pmf, post)
end
_split_params(x, ::Tuple{}, o = 0) = ()
function _split_params(x, uncertain::Tuple{Any, Vararg}, o = 0)
    n = length(first(uncertain).param_priors)
    return (x[(o + 1):(o + n)], _split_params(x, Base.tail(uncertain), o + n)...)
end

# Recursion over the tuples keeps every type known to the compiler.
_composite_pmf(::Tuple{}, ::Tuple{}, pmf) = pmf
function _composite_pmf(uncertain::Tuple, θs::Tuple, pmf)
    ud = first(uncertain)
    θ = first(θs)
    # A tuple of known length keeps the constructor's return type known.
    args = ntuple(i -> θ[i], Val(length(ud.param_priors)))
    delay = discretise_ad(ud.constructor(args...), Int(ud.max))
    return _composite_pmf(
        Base.tail(uncertain), Base.tail(θs), _convolve_pmfs(pmf, delay)
    )
end

# `x` cut into pieces as long as those of `θs`.
_split_like(x, ::Tuple{}, o = 0) = ()
function _split_like(x, θs::Tuple{Any, Vararg}, o = 0)
    n = length(first(θs))
    return (x[(o + 1):(o + n)], _split_like(x, Base.tail(θs), o + n)...)
end

# Evaluates `f` with one dual per delay parameter, so that discretisation
# and convolution have a few partials rather than one per model parameter,
# then applies the chain rule to the partials of the model parameters. Each
# task keeps the PMF and its Jacobian for the last parameter values of each
# delay, so the chunks of one gradient build them once. A delay is looked up
# by its fixed PMF, which each delay of a model has to itself.
function _pmf_chain_rule(
        f, θ::AbstractVector{<:ForwardDiff.Dual}, uncertain, fixed_pmf, post
    )
    x = ForwardDiff.value.(θ)
    cache = get!(() -> IdDict{Any, Any}(), task_local_storage(), :_epinow2_pmf_cache)
    entry = get(cache, fixed_pmf, nothing)
    if entry === nothing || entry.x != x || entry.post !== post ||
            length(entry.uncertain) != length(uncertain) ||
            !all(entry.uncertain .=== uncertain)
        entry = _pmf_cache_entry(f, x, uncertain, post)
        cache[fixed_pmf] = entry
    end
    # The cache holds untyped entries, so the result type is asserted.
    return _with_model_partials(entry.values, entry.jacobian, θ)::Vector{eltype(θ)}
end

function _pmf_cache_entry(f, x, uncertain, post)
    N = length(x)
    pmf = _pmf_with_partials(f, x, Val(N))
    return (;
        x, uncertain, post, values = ForwardDiff.value.(pmf),
        jacobian = [ForwardDiff.partials(pmf[k], j) for k in eachindex(pmf), j in 1:N],
    )
end

# The cache holds untyped entries, so the chain rule runs behind this call.
function _with_model_partials(
        values, jacobian, θ::AbstractVector{<:ForwardDiff.Dual{T}}
    ) where {T}
    partials = ForwardDiff.partials.(θ)
    return [
        ForwardDiff.Dual{T}(
            values[k],
            sum(jacobian[k, j] * partials[j] for j in eachindex(partials))
        ) for k in eachindex(values)
    ]
end

function _pmf_with_partials(f, x, ::Val{N}) where {N}
    tag = typeof(ForwardDiff.Tag(f, eltype(x)))
    duals = [
        ForwardDiff.Dual{tag}(
            x[j], ForwardDiff.Partials(ntuple(i -> i == j ? 1.0 : 0.0, Val(N)))
        ) for j in 1:N
    ]
    return f(duals)
end

# Mean of a delay ignoring parameter uncertainty, as R's
# `mean(delays, ignore_uncertainty = TRUE)`: uncertain parts at the mean of
# each parameter prior, composites as the sum of their parts. R applies
# parameter bounds separately from the prior, so a truncated prior counts
# with the mean of the distribution it truncates.
_delay_mean(d::Distribution) = mean(d)
_delay_mean(d::NonParametricDist) = sum((0:(length(d.pmf) - 1)) .* d.pmf)
_delay_mean(d::UncertainDistribution) = mean(
    d.constructor(
        [p isa Truncated ? mean(p.untruncated) : mean(p) for p in d.param_priors]...
    )
)
_delay_mean(d::CompositeDelay) = sum(_delay_mean, d.components)

function _require_fixed(d, what::AbstractString)
    isempty(_extract_uncertain(d)) || throw(
        ArgumentError(
            "$what has uncertain parameters, which cannot be used here; " *
                "pass a delay with fixed parameters"
        )
    )
    return d
end

"""Extract UncertainDistribution components from any delay specification."""
function _extract_uncertain(d::UncertainDistribution)
    return UncertainDistribution[d]
end
function _extract_uncertain(d::CompositeDelay)
    return UncertainDistribution[c for c in d.components if c isa UncertainDistribution]
end
function _extract_uncertain(d)
    return UncertainDistribution[]
end

function _apply_accumulation(
        expected::AbstractVector, accumulate::AbstractVector{Bool}, n::Int
    )
    buf = zero(eltype(expected))
    return [
        begin
            buf = buf + expected[t]
            if !accumulate[t]
                out = buf
                buf = zero(eltype(expected))
                out
            else
                zero(eltype(expected))
            end
        end for t in 1:n
    ]
end

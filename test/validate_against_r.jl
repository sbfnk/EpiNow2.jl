# Numerical validation of EpiNow2.jl against R's EpiNow2
#
# Fits each scenario of test/generate_r_reference.R in Julia and compares the
# posterior summaries with R's. The samplers differ (Turing NUTS against Stan
# NUTS), so medians agree up to Monte Carlo error rather than exactly.
#
# Run: julia --project=test test/validate_against_r.jl
# Set EPINOW2_R_SCENARIOS (e.g. "test1,test5") to fit only some of the
# estimate_infections scenarios. The weekly "Validate against R" workflow runs
# all of them.

using Test
using EpiNow2
using DataFrames
using Dates
using Distributions
const CSV = EpiNow2.CSV
using Statistics

const REFDIR = joinpath(@__DIR__, "reference")

# ── Helpers ──────────────────────────────────────────────────────────────

"""Load R reference data and return the input DataFrame + reference summaries."""
function load_reference(test_name)
    input = CSV.read(joinpath(REFDIR, "input_data.csv"), DataFrame)
    input.date = Date.(input.date)

    rt = CSV.read(joinpath(REFDIR, "$(test_name)_rt.csv"), DataFrame)
    infections = CSV.read(joinpath(REFDIR, "$(test_name)_infections.csv"), DataFrame)

    # Include all estimate types, exclude forecast
    rt = filter(r -> r.type != "forecast", rt)
    infections = filter(r -> r.type != "forecast", infections)
    rt.date = Date.(rt.date)
    infections.date = Date.(infections.date)

    return (input = input, rt = rt, infections = infections)
end

"""
    compare_summaries(jl_df, r_df, variable)

Compare Julia and R posterior summaries, aligned on date.
Returns a NamedTuple with comparison metrics.
"""
function compare_summaries(jl_df, r_df, variable)
    # Align on date: the two sides can differ in how many days they cover.
    cols = [:date, :median, :lower_90, :upper_90]
    joined = innerjoin(
        select(jl_df, cols), select(r_df, cols);
        on = :date, renamecols = "_jl" => "_r"
    )
    sort!(joined, :date)
    n = nrow(joined)
    n > 0 || error("no dates in common between Julia and R $variable")
    jl = (median = joined.median_jl, lower_90 = joined.lower_90_jl, upper_90 = joined.upper_90_jl)
    r = (median = joined.median_r, lower_90 = joined.lower_90_r, upper_90 = joined.upper_90_r)

    jl_med = jl.median
    r_med = r.median

    # Correlation
    corr = cor(jl_med, r_med)

    # Relative error (median across time points)
    rel_errors = abs.(jl_med .- r_med) ./ max.(abs.(r_med), 1.0e-6)
    median_rel_error = median(rel_errors)
    max_rel_error = maximum(rel_errors)

    # Check CIs overlap: R's 90% CI should contain Julia's median most of the time
    r_contains_jl = sum(
        (jl_med .>= r.lower_90) .& (jl_med .<= r.upper_90)
    ) / n

    # Julia's 90% CI should contain R's median most of the time
    jl_contains_r = sum(
        (r_med .>= jl.lower_90) .& (r_med .<= jl.upper_90)
    ) / n

    return (
        variable = variable,
        n_times = n,
        correlation = corr,
        median_rel_error = median_rel_error,
        max_rel_error = max_rel_error,
        r_ci_contains_jl = r_contains_jl,
        jl_ci_contains_r = jl_contains_r,
    )
end

# ── Run Julia models matching the R reference configurations ─────────────

# Each scenario mirrors the fit of the same name in generate_r_reference.R.
# R discretises its fixed delays with an explicit maximum, so these do too.
const GT = discretise(LogNormal(1.6, 0.5); max = 14)
const DELAY = discretise(LogNormal(0.5, 0.5); max = 10)
# R's `max = 14` bounds the support, giving delays 0 to 13, where
# `discretise(max = 14)` covers 0 to 14. Back-calculated Rt follows the
# generation time pmf closely, so test6 uses R's support; the trailing zero
# keeps the seeding time at the maximum of 14.
const GT_R = EpiNow2.NonParametricDist(
    [discretise(LogNormal(1.6, 0.5); max = 13).pmf; 0.0]
)
const NO_WEEK = obs_opts(week_effect = false)

function run_infections(data; kwargs...)
    return estimate_infections(
        data;
        forecast = forecast_opts(horizon = 7),
        inference = inference_opts(
            samples = 1000, warmup = 500, chains = 1, seed = 42, progress = false
        ),
        verbose = false,
        kwargs...
    )
end

# Scenarios where the port is known to differ from R, with the issue that
# tracks it. They are recorded as broken, whether the fit throws or disagrees;
# `@test_broken` fails once a fit agrees with R, which is the cue to drop the
# scenario from here.
const KNOWN_DIVERGENCES = Dict{String, String}()

const INFECTION_SCENARIOS = [
    (
        "test1", "Simplest (Dirac GT, no delay, no week effect)",
        data -> run_infections(
            data; generation_time = gt_opts(Dirac(1.0)),
            delays = delay_opts(Dirac(0.0)), obs = NO_WEEK
        ),
    ),
    (
        "test2", "With LogNormal generation time",
        data -> run_infections(
            data; generation_time = gt_opts(GT),
            delays = delay_opts(Dirac(0.0)), obs = NO_WEEK
        ),
    ),
    (
        "test3", "With GT + reporting delay",
        data -> run_infections(
            data; generation_time = gt_opts(GT), delays = delay_opts(DELAY),
            obs = NO_WEEK
        ),
    ),
    (
        "test4", "With day-of-week effect",
        data -> run_infections(
            data; generation_time = gt_opts(GT), delays = delay_opts(DELAY),
            obs = obs_opts(week_effect = true)
        ),
    ),
    (
        "test5", "Weekly random walk instead of the GP",
        data -> run_infections(
            data; generation_time = gt_opts(GT), delays = delay_opts(DELAY),
            obs = NO_WEEK, rt = rt_opts(rw = 7), gp = nothing
        ),
    ),
    (
        "test6", "Back-calculation without Rt",
        data -> run_infections(
            data; generation_time = gt_opts(GT_R), delays = delay_opts(DELAY),
            obs = NO_WEEK, rt = rt_opts(use_rt = false)
        ),
    ),
    (
        "test7", "Poisson observations",
        data -> run_infections(
            data; generation_time = gt_opts(GT), delays = delay_opts(DELAY),
            obs = obs_opts(family = poisson, week_effect = false)
        ),
    ),
    (
        "test8", "Population depletion over the whole series",
        data -> run_infections(
            data; generation_time = gt_opts(GT), delays = delay_opts(DELAY),
            obs = NO_WEEK, rt = rt_opts(pop = 200_000.0, pop_period = pop_all)
        ),
    ),
    (
        "test9", "Right-truncation adjustment",
        data -> run_infections(
            data; generation_time = gt_opts(GT), delays = delay_opts(DELAY),
            obs = NO_WEEK, truncation = trunc_opts(DELAY)
        ),
    ),
    (
        "test10", "Uncertain generation time and delay",
        data -> run_infections(
            data;
            generation_time = gt_opts(
                UncertainDistribution(
                    (m, s) -> LogNormal(m, s),
                    [Normal(1.6, 0.1), truncated(Normal(0.5, 0.05); lower = 0.0)],
                    14.0
                )
            ),
            delays = delay_opts(
                UncertainDistribution(
                    (m, s) -> LogNormal(m, s),
                    [Normal(0.5, 0.1), truncated(Normal(0.5, 0.05); lower = 0.0)],
                    10.0
                )
            ),
            obs = NO_WEEK
        ),
    ),
]

function run_julia_secondary(data)
    return estimate_secondary(
        data;
        secondary = secondary_opts(),  # incidence (default), matches R
        delays = delay_opts(discretise(LogNormal(1.6, 0.5); max = 14)),
        obs = obs_opts(
            family = poisson,
            week_effect = false,
            scale = truncated(Normal(0.3, 0.1); lower = 0.0)
        ),
        inference = inference_opts(
            samples = 1000, warmup = 500, chains = 1, seed = 42, progress = false
        ),
        burn_in = 14,
        verbose = false
    )
end

function run_julia_truncation(snapshots)
    # max=10 and Normal(1,1) sdlog prior match the R reference configuration.
    trunc_dist = EpiNow2.UncertainDistribution(
        (m, s) -> LogNormal(m, s),
        [Normal(0.0, 1.0), truncated(Normal(1.0, 1.0); lower = 0.0)], 10.0
    )
    return estimate_truncation(
        snapshots;
        truncation = trunc_opts(trunc_dist),
        inference = inference_opts(
            samples = 1000, warmup = 500, chains = 1, seed = 42, progress = false
        ),
        verbose = false
    )
end

# ── Main validation ──────────────────────────────────────────────────────

function run_validation()
    if !isdir(REFDIR)
        @warn "Reference directory not found at $REFDIR. " *
            "Run `Rscript test/generate_r_reference.R` first."
        return
    end

    # EPINOW2_R_SCENARIOS="test1,test5" runs a subset, since each fit is a
    # full MCMC run.
    selected = split(get(ENV, "EPINOW2_R_SCENARIOS", ""), ','; keepempty = false)
    tests = filter(t -> isempty(selected) || t[1] in selected, INFECTION_SCENARIOS)

    return @testset "Numerical validation against R" begin
        for (name, description, runner) in tests
            ref_rt_path = joinpath(REFDIR, "$(name)_rt.csv")
            if !isfile(ref_rt_path)
                @warn "Skipping $name: reference file not found"
                continue
            end

            println("\n", "="^70)
            println("Validation: $description")
            println("="^70)

            ref = load_reference(name)
            println("Running Julia model...")
            result = try
                runner(ref.input)
            catch err
                # A known divergence may still be switched off with an error.
                haskey(KNOWN_DIVERGENCES, name) || rethrow()
                @info "$name is not available: $(KNOWN_DIVERGENCES[name])" err
                @testset "$description" begin
                    @test_broken false
                end
                continue
            end

            # Compare Rt
            rt_comp = compare_summaries(result.rt, ref.rt, "Rt")
            println("\nRt comparison:")
            println("  Correlation:        $(round(rt_comp.correlation, digits = 3))")
            println("  Median rel. error:  $(round(rt_comp.median_rel_error, digits = 3))")
            println("  Max rel. error:     $(round(rt_comp.max_rel_error, digits = 3))")
            println("  R CI contains Jl:   $(round(rt_comp.r_ci_contains_jl, digits = 2))")
            println("  Jl CI contains R:   $(round(rt_comp.jl_ci_contains_r, digits = 2))")

            # Compare infections
            inf_comp = compare_summaries(result.infections, ref.infections, "infections")
            println("\nInfections comparison:")
            println("  Correlation:        $(round(inf_comp.correlation, digits = 3))")
            println("  Median rel. error:  $(round(inf_comp.median_rel_error, digits = 3))")
            println("  Max rel. error:     $(round(inf_comp.max_rel_error, digits = 3))")
            println("  R CI contains Jl:   $(round(inf_comp.r_ci_contains_jl, digits = 2))")
            println("  Jl CI contains R:   $(round(inf_comp.jl_ci_contains_r, digits = 2))")

            @testset "$description" begin
                # Both sides use the same model, so beyond Monte Carlo error
                # the medians agree to within a few percent.
                checks = (
                    rt_comp.median_rel_error < 0.05,
                    inf_comp.median_rel_error < 0.05,
                    inf_comp.correlation > 0.99,
                    rt_comp.r_ci_contains_jl >= 0.9,
                    inf_comp.r_ci_contains_jl >= 0.9,
                )
                if haskey(KNOWN_DIVERGENCES, name)
                    @info "$name diverges from R: $(KNOWN_DIVERGENCES[name])"
                    @test_broken all(checks)
                else
                    for check in checks
                        @test check
                    end
                end
            end
        end

        # ── estimate_secondary ───────────────────────────────────────────
        sec_input_path = joinpath(REFDIR, "secondary_input.csv")
        sec_pred_path = joinpath(REFDIR, "secondary_predictions.csv")
        if isfile(sec_input_path) && isfile(sec_pred_path)
            println("\n", "="^70)
            println("Validation: estimate_secondary (cases → secondary)")
            println("="^70)

            sec_data = CSV.read(sec_input_path, DataFrame)
            sec_data.date = Date.(sec_data.date)
            r_pred = CSV.read(sec_pred_path, DataFrame)
            r_pred.date = Date.(r_pred.date)

            println("Running Julia estimate_secondary...")
            sec_result = run_julia_secondary(sec_data)

            # R predictions cover only the post-burn-in period; align by date
            r_dates = Set(r_pred.date)
            jl_pred = filter(row -> row.date in r_dates, sec_result.predictions)
            sort!(jl_pred, :date)
            sort!(r_pred, :date)

            sec_comp = compare_summaries(jl_pred, r_pred, "secondary")
            # Both sides are posterior predictive (R's get_predictions and Julia's
            # predictions include observation noise), so credible-interval widths
            # are directly comparable too.
            n = min(nrow(jl_pred), nrow(r_pred))
            jl_w = mean(jl_pred.upper_90[1:n] .- jl_pred.lower_90[1:n])
            r_w = mean(r_pred.upper_90[1:n] .- r_pred.lower_90[1:n])
            ci_width_ratio = jl_w / r_w
            println("\nSecondary (posterior predictive) comparison:")
            println("  Correlation:        $(round(sec_comp.correlation, digits = 3))")
            println("  Median rel. error:  $(round(sec_comp.median_rel_error, digits = 3))")
            println("  Max rel. error:     $(round(sec_comp.max_rel_error, digits = 3))")
            println("  90% CI width ratio: $(round(ci_width_ratio, digits = 3)) (Jl/R)")

            @testset "estimate_secondary" begin
                @test sec_comp.correlation > 0.99
                @test sec_comp.median_rel_error < 0.05
                @test 0.9 < ci_width_ratio < 1.1
            end
        else
            @warn "Skipping estimate_secondary: reference files not found"
        end

        # ── estimate_truncation ──────────────────────────────────────────
        trunc_input_path = joinpath(REFDIR, "truncation_input.csv")
        trunc_param_path = joinpath(REFDIR, "truncation_params.csv")
        if isfile(trunc_input_path) && isfile(trunc_param_path)
            println("\n", "="^70)
            println("Validation: estimate_truncation (reporting delay)")
            println("="^70)

            tinp = CSV.read(trunc_input_path, DataFrame)
            tinp.date = Date.(tinp.date)
            snapshots = [
                select(filter(r -> r.snapshot == i, tinp), :date, :confirm)
                    for i in sort(unique(tinp.snapshot))
            ]

            r_params = CSV.read(trunc_param_path, DataFrame)
            # truncation[1] = meanlog, truncation[2] = sdlog
            r_meanlog = only(filter(r -> r.variable == "truncation[1]", r_params).mean)
            r_sdlog = only(filter(r -> r.variable == "truncation[2]", r_params).mean)

            println("Running Julia estimate_truncation...")
            tres = run_julia_truncation(snapshots)
            gqs = tres.fit.generated_quantities
            jl_meanlog = mean(g.trunc_params[1] for g in gqs)
            jl_sdlog = mean(g.trunc_params[2] for g in gqs)

            ml_err = abs(jl_meanlog - r_meanlog) / abs(r_meanlog)
            sl_err = abs(jl_sdlog - r_sdlog) / abs(r_sdlog)
            println("\nTruncation distribution comparison:")
            println("  meanlog: Julia $(round(jl_meanlog, digits = 3)) vs R $(round(r_meanlog, digits = 3)) (rel err $(round(ml_err, digits = 3)))")
            println("  sdlog:   Julia $(round(jl_sdlog, digits = 3)) vs R $(round(r_sdlog, digits = 3)) (rel err $(round(sl_err, digits = 3)))")

            @testset "estimate_truncation" begin
                @test ml_err < 0.05
                @test sl_err < 0.05
            end
        else
            @warn "Skipping estimate_truncation: reference files not found"
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_validation()
end

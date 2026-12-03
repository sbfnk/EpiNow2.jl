# Times the Julia counterpart of compare_r.R: the same data, delays and
# sampler settings (one chain of 250 warmup and 500 post-warmup iterations),
# with the Gaussian process settings of R 1.9.0's gp_opts()
# (basis_prop = 0.2, boundary_scale = 1.5). Prints wall time, gradient
# evaluations (leapfrog steps, warmup included) and gradients per iteration,
# and the time per gradient as wall time divided by gradient evaluations.
# The compilation time of a first short fit is printed separately.
#
# Run with: julia --project=test benchmark/compare_r.jl [days] [seed]
#
# Seed 1, one thread, R 1.9.0 (rstan) and Julia fitting at the same time:
#            Julia                                    R
#   60 days:  79 s, 469 gradients/iter, 0.224 ms      81 s, 377/iter, 0.279 ms
#   120 days: 231 s, 529 gradients/iter, 0.582 ms     141 s, 533/iter, 0.342 ms
using EpiNow2, Distributions, Random

days = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 60
seed = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
warmup, samples = 250, 500

gt = UncertainDistribution(
    (shape, rate) -> Gamma(max(1.0e-6, shape), max(1.0e-6, 1 / rate)),
    [
        truncated(Normal(1.4, 0.48); lower = 0.01),
        truncated(Normal(0.38, 0.25); lower = 0.01),
    ],
    14.0
)
inc = UncertainDistribution(
    (μ, σ) -> LogNormal(μ, σ),
    [Normal(1.62, 0.064), truncated(Normal(0.418, 0.069); lower = 0.01)],
    14.0
)
data = EpiNow2.CSV.read(
    joinpath(pkgdir(EpiNow2), "test", "reference", "example_confirmed_full.csv"),
    EpiNow2.DataFrame
)
data.date = EpiNow2.Date.(data.date)
data = first(data, days)
assembled = EpiNow2.assemble_model(
    EpiNow2.EpiData(data);
    generation_time = gt_opts(gt),
    delays = delay_opts(discretise(inc + LogNormal(0.5, 0.5))),
    truncation = trunc_opts(), rt = rt_opts(), backcalc = backcalc_opts(),
    gp = gp_opts(basis_prop = 0.2, boundary_scale = 1.5), obs = obs_opts(),
    forecast = forecast_opts(horizon = 14)
)
model = assembled.model

# The first `n_warmup` iterations adapt and are kept, so the chain holds all
# `n_warmup + n_samples` iterations.
function run_fit(model, n_warmup, n_samples)
    Random.seed!(seed)
    sampler = EpiNow2._make_sampler(inference_opts(warmup = n_warmup), model)
    return EpiNow2.Turing.sample(
        model, sampler, n_warmup + n_samples; num_warmup = n_warmup,
        discard_initial = 0, discard_adapt = false,
        initial_params = EpiNow2._initial_params(model),
        chain_type = EpiNow2.VNChain, progress = false
    )
end

compile = @elapsed run_fit(model, 3, 3)
elapsed = @elapsed chain = run_fit(model, warmup, samples)
steps = sum(skipmissing(chain[:n_steps]))
println(
    "Julia ", days, " days: ", round(Int, elapsed), " s (plus ",
    round(Int, compile), " s compilation), ", steps, " gradients, ",
    round(steps / size(chain, 1); digits = 0), " per iteration, ",
    round(1000 * elapsed / steps; digits = 3), " ms per gradient"
)

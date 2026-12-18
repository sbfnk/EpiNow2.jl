# # Workflow for Rt estimation and forecasting
#
# This tutorial is for users new to EpiNow2.jl who want to estimate reproduction numbers and make short-term forecasts.
# It assumes EpiNow2.jl is installed and that you have a time series of reported cases.
# For several data streams, see the tutorial on multiple data streams instead.
#
# ## Setup

using EpiNow2
using CairoMakie
using CSV, DataFrames, Dates, Distributions, Statistics
nothing #hide

# ## Data
#
# EpiNow2 expects a `DataFrame` with columns `:date` and `:confirm` (reported counts).

pkgdir = dirname(dirname(pathof(EpiNow2)))
reported_cases = CSV.read(
    joinpath(pkgdir, "test", "reference", "example_confirmed_full.csv"),
    DataFrame
)
reported_cases.date = Date.(reported_cases.date)
reported_cases = first(reported_cases, 30)
first(reported_cases, 6)

# ## Parameters
#
# ### Delay distributions
#
# *Fixed* distributions have known parameters.
# *Uncertain* distributions have priors on their parameters, estimated jointly with Rt.
#
# A fixed Gamma distribution:

plot(Gamma(9.0, 1 / 3); max = 10)

# An uncertain Gamma (priors on shape and rate):

uncertain_gamma = UncertainDistribution(
    (shape, rate) -> Gamma(max(1.0e-6, shape), max(1.0e-6, 1 / rate)),
    [Normal(3.0, 2.0), truncated(Normal(1.0, 0.1); lower = 0.01)],
    10.0
)
plot(uncertain_gamma)

# ### Generation time

generation_time = UncertainDistribution(
    (shape, rate) -> Gamma(max(1.0e-6, shape), max(1.0e-6, 1 / rate)),
    [
        truncated(Normal(1.4, 0.48); lower = 0.01),
        truncated(Normal(0.38, 0.25); lower = 0.01),
    ],
    14.0
)
generation_time

#-

plot(generation_time)

# ### Reporting delays
#
# Multiple delays are composed with `+`.

incubation_period = UncertainDistribution(
    (μ, σ) -> LogNormal(μ, σ),
    [Normal(1.62, 0.064), truncated(Normal(0.418, 0.069); lower = 0.01)],
    14.0
)
reporting_delay = LogNormal(0.5, 0.5)

delay = incubation_period + reporting_delay
delay

#-

plot(delay)

# ### Truncation

trunc_opts(LogNormal(0.5, 0.5))

# ### Observation scaling

obs_opts(scale = truncated(Normal(0.4, 0.01); lower = 0.0, upper = 1.0))

# ### Rt prior

rt_opts()

# ## Estimation

result = estimate_infections(
    reported_cases;
    generation_time = gt_opts(generation_time),
    delays = delay_opts(delay),
    forecast = forecast_opts(horizon = 7),
    inference = inference_opts(samples = 250, warmup = 250, chains = 1),
    verbose = false
)
result

# ## Interpretation

plot(result)

# The figure shows infections, reported cases and Rt, with estimates and forecasts separated at the forecast date.

# ### Reproduction number (last 7 days)

cols = [:date, :median, :lower_50, :upper_50, :lower_90, :upper_90]
last(result.rt[!, cols], 7)

# ### Estimated infections (last 7 days)

last(result.infections[!, cols], 7)

# ### Forecasts

forecast_start = result.observations.date[end]
filter(r -> r.date > forecast_start, result.reports)[!, cols]

# ### Fitted parameters

params = get_parameters(result)
param_summary = DataFrame(
    parameter = Symbol[], median = Float64[],
    lower_90 = Float64[], upper_90 = Float64[]
)
for (k, v) in sort(collect(params), by = first)
    any(ismissing, v) && continue
    push!(
        param_summary, (
            parameter = k, median = round(median(v), digits = 4),
            lower_90 = round(quantile(v, 0.05), digits = 4),
            upper_90 = round(quantile(v, 0.95), digits = 4),
        )
    )
end
param_summary

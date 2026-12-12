# Workflow for Rt estimation and forecasting

This tutorial demonstrates the typical workflow for estimating reproduction numbers and performing short-term forecasts using EpiNow2.jl.

## Setup

```julia
using EpiNow2
using CairoMakie
using CSV, DataFrames, Dates, Distributions, Statistics
```

## Data

EpiNow2 expects a `DataFrame` with columns `:date` and `:confirm` (representing reported counts).

```julia
pkgdir = dirname(dirname(pathof(EpiNow2)))
reported_cases = CSV.read(
    joinpath(pkgdir, "test", "reference", "example_confirmed_full.csv"),
    DataFrame
)
reported_cases.date = Date.(reported_cases.date)
reported_cases = first(reported_cases, 30)
first(reported_cases, 6)
```

6×2 DataFrameRowdateconfirmDateInt6412020-02-221422020-02-236232020-02-245342020-02-259752020-02-269362020-02-2778

## Parameters

### Delay distributions

Distributions can be **fixed** (known parameters) or **uncertain** (priors on parameters, estimated jointly with Rt).

A fixed Gamma distribution:

```julia
plot(Gamma(9.0, 1 / 3); max = 10)
```

An uncertain Gamma (priors on shape and rate):

```julia
uncertain_gamma = UncertainDistribution(
    (shape, rate) -> Gamma(max(1.0e-6, shape), max(1.0e-6, 1 / rate)),
    [Normal(3.0, 2.0), truncated(Normal(1.0, 0.1); lower = 0.01)],
    10.0
)
plot(uncertain_gamma)
```

### Generation time

```julia
generation_time = UncertainDistribution(
    (shape, rate) -> Gamma(max(1.0e-6, shape), max(1.0e-6, 1 / rate)),
    [
        truncated(Normal(1.4, 0.48); lower = 0.01),
        truncated(Normal(0.38, 0.25); lower = 0.01),
    ],
    14.0
)
generation_time
```

```
- gamma distribution (max: 13):
  shape:
    - normal distribution:
      mean:
        1.4
      sd:
        0.48
  rate:
    - normal distribution:
      mean:
        0.38
      sd:
        0.25

```

```julia
plot(generation_time)
```

### Reporting delays

Multiple delays are composed with `+`.

```julia
incubation_period = UncertainDistribution(
    (μ, σ) -> LogNormal(μ, σ),
    [Normal(1.62, 0.064), truncated(Normal(0.418, 0.069); lower = 0.01)],
    14.0
)
reporting_delay = LogNormal(0.5, 0.5)

delay = incubation_period + reporting_delay
delay
```

```
Composite distribution:
- lognormal distribution (max: 13):
  meanlog:
    - normal distribution:
      mean:
        1.62
      sd:
        0.064
  sdlog:
    - normal distribution:
      mean:
        0.418
      sd:
        0.069
- lognormal distribution:
  meanlog:
    0.5
  sdlog:
    0.5

```

```julia
plot(delay)
```

### Truncation

```julia
trunc_opts(LogNormal(0.5, 0.5))
```

```
Truncation options:
  - lognormal distribution:
    meanlog:
      0.5
    sdlog:
      0.5

```

### Observation scaling

```julia
obs_opts(scale = truncated(Normal(0.4, 0.01); lower = 0.0, upper = 1.0))
```

```
Observation model options:
  family: negbin
  week_effect: true
  scale: truncated(Normal(0.4, 0.01), 0.0, 1.0)

```

### Rt prior

```julia
rt_opts()
```

```
Rt options:
  prior: lognormal(mean=1.0, sd=1.0)
  use_rt: true
  gp_on: gp_Rt
  future: latest

```

## Estimation

```julia
result = estimate_infections(
    reported_cases;
    generation_time = gt_opts(generation_time),
    delays = delay_opts(discretise(delay)),
    forecast = forecast_opts(horizon = 7),
    inference = inference_opts(samples = 250, warmup = 250, chains = 1),
    verbose = false
)
result
```

```
EpiNow2 estimate_infections result
  Data: 30 days (2020-02-22 to 2020-03-22)
  Forecast: 7 days
  Timing: 39.4s

  Latest Rt: 1.28 (90% CrI: 1.01-1.62)
  Latest infections: 17755.18 (90% CrI: 5683.98-58403.9)
  Latest reports: 11303.5 (90% CrI: 5732.1-27613.75)

```

## Interpretation

```julia
plot(result)
```

### Reproduction number (last 7 days)

```julia
cols = [:date, :median, :lower_50, :upper_50, :lower_90, :upper_90]
last(result.rt[!, cols], 7)
```

7×6 DataFrameRowdatemedianlower_50upper_50lower_90upper_90DateFloat64Float64Float64Float64Float6412020-03-231.27921.173631.402381.014811.6195922020-03-241.27921.173631.402381.014811.6195932020-03-251.27921.173631.402381.014811.6195942020-03-261.27921.173631.402381.014811.6195952020-03-271.27921.173631.402381.014811.6195962020-03-281.27921.173631.402381.014811.6195972020-03-291.27921.173631.402381.014811.61959

### Estimated infections (last 7 days)

```julia
last(result.infections[!, cols], 7)
```

7×6 DataFrameRowdatemedianlower_50upper_50lower_90upper_90DateFloat64Float64Float64Float64Float6412020-03-2311778.48873.5715914.05541.6224622.322020-03-2412541.49268.417346.05558.8328166.032020-03-2513452.49638.318937.75605.2732528.842020-03-2614428.010084.820835.45652.637978.052020-03-2715503.410551.522906.25669.3444312.862020-03-2816571.311019.025400.95658.6650873.072020-03-2917755.211514.128112.35683.9858403.9

### Forecasts

```julia
forecast_start = result.observations.date[end]
filter(r -> r.date > forecast_start, result.reports)[!, cols]
```

7×6 DataFrameRowdatemedianlower_50upper_50lower_90upper_90DateFloat64Float64Float64Float64Float6412020-03-237887.56418.259479.254399.4512830.522020-03-247783.06082.759630.754319.712962.432020-03-256309.54968.57732.53198.411071.842020-03-267644.55804.59992.253755.314346.952020-03-2710294.58173.7514468.05413.621176.762020-03-288756.56447.2511987.24273.1518231.472020-03-2911303.58945.015047.85732.127613.7

### Fitted parameters

```julia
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
```

5×4 DataFrameRowparametermedianlower_90upper_90SymbolFloat64Float64Float641R_mean1.63991.50511.79672gp_alpha0.0150.00850.02643gp_rho20.776613.142332.53574log_initial_infections5.3245.19995.44165reporting_overdispersion0.23780.1740.3344

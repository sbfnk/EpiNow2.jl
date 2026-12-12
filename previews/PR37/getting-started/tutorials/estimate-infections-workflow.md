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
- gamma distribution (max: 14):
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
- lognormal distribution (max: 14):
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
  Timing: 26.5s

  Latest Rt: 1.3 (90% CrI: 1.07-1.65)
  Latest infections: 18851.44 (90% CrI: 7301.13-59182.03)
  Latest reports: 11715.0 (90% CrI: 5964.4-23276.35)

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

7×6 DataFrameRowdatemedianlower_50upper_50lower_90upper_90DateFloat64Float64Float64Float64Float6412020-03-231.300581.205571.413251.067671.6463522020-03-241.300581.205571.413251.067671.6463532020-03-251.300581.205571.413251.067671.6463542020-03-261.300581.205571.413251.067671.6463552020-03-271.300581.205571.413251.067671.6463562020-03-281.300581.205571.413251.067671.6463572020-03-291.300581.205571.413251.067671.64635

### Estimated infections (last 7 days)

```julia
last(result.infections[!, cols], 7)
```

7×6 DataFrameRowdatemedianlower_50upper_50lower_90upper_90DateFloat64Float64Float64Float64Float6412020-03-2312030.19971.8414766.56519.6324377.722020-03-2412925.310491.116111.56713.628113.232020-03-2513859.010966.917679.86891.132650.542020-03-2614875.311419.619616.37016.2437922.052020-03-2716132.912133.521837.77110.7344046.062020-03-2817586.612845.424124.07205.6251140.772020-03-2918851.413441.526488.17301.1359182.0

### Forecasts

```julia
forecast_start = result.observations.date[end]
filter(r -> r.date > forecast_start, result.reports)[!, cols]
```

7×6 DataFrameRowdatemedianlower_50upper_50lower_90upper_90DateFloat64Float64Float64Float64Float6412020-03-237757.06257.759565.254226.6513901.322020-03-248116.56085.7510175.54704.9512950.632020-03-256274.05227.57714.03723.459983.542020-03-267877.06166.259956.254312.3513914.552020-03-2711002.08538.2513663.06113.020848.762020-03-288975.57177.511412.05295.617098.772020-03-2911715.08711.516243.85964.423276.3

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

5×4 DataFrameRowparametermedianlower_90upper_90SymbolFloat64Float64Float641R_mean1.63511.51851.83452gp_alpha0.01480.0090.02423gp_rho20.169612.660541.22614log_initial_infections5.32575.20355.44045reporting_overdispersion0.23680.17960.3303
